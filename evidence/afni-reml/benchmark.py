#!/usr/bin/env python3
"""Native AFNI and Rust timing with matched input and numerical outputs."""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time

import nibabel as nib
import numpy as np

from afni_baseline import digest, TOL
from reference import encode


def fixture(root, voxels, n, noise):
    first = 158 * n // 300
    lengths = [first, n - first]
    t = np.arange(n, dtype=float)
    keep = np.ones(n, dtype=int)
    keep[[0, 11, 12, 13, 51, 105, 106, first, first+28, first+29, first+84, n-1]] = 0
    rows = np.flatnonzero(keep)
    rng = np.random.default_rng(20261129)
    signals = np.column_stack([np.sin(t * .18), np.cos(t * .19)])
    nuisance = rng.normal(size=(n, 26))
    y = np.empty((n, voxels), dtype=np.float32)
    groups = np.repeat(np.arange(4), voxels // 4)
    a = np.array([0., .45, .6, .77])[groups]
    b = np.array([0., .25, -.19, .38])[groups]
    if noise == "dispersed":
        a = rng.uniform(0., .8, voxels)
        b = rng.uniform(-a, .8)
    scale = np.sqrt((1-a*a) / (1+2*a*b+b*b))
    signal_coefficients = rng.normal(size=(2, voxels))
    for start, stop in [(0, lengths[0]), (lengths[0], n)]:
        w = scale * rng.normal(size=voxels)
        state = rng.normal(size=voxels)
        for _ in range(80):
            old, w = w, scale * rng.normal(size=voxels)
            state = a * state + b * old + w
        for i in range(start, stop):
            old, w = w, scale * rng.normal(size=voxels)
            state = a * state + b * old + w
            y[i] = 100 + signals[i] @ signal_coefficients + state
    spatial = (10, 10, voxels // 100)
    affine = np.diag([3., 3., 3., 1.])
    image = nib.Nifti1Image(y.T.reshape((*spatial, n), order="F"), affine)
    image.header.set_xyzt_units("mm", "sec")
    image.header.set_zooms((3., 3., 3., 1.))
    nib.save(image, root / "input.nii")
    nib.save(nib.Nifti1Image(np.ones(spatial, dtype=np.uint8), affine), root / "mask.nii")
    np.savetxt(root / "censor.1D", keep, fmt="%d")
    np.savetxt(root / "runs.1D", [[0, lengths[0]]], fmt="%d")
    np.savetxt(root / "nuisance.1D", nuisance, fmt="%.9g")
    for i, c in enumerate(signals.T):
        np.savetxt(root / f"stim{i+1}.1D", c, fmt="%.9g")
    # Read the design's declared column labels before constructing weights.
    y[rows].astype("<f4").tofile(root / "selected.f32le")
    return lengths, rows


def pilot(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    afni = args.afni_bin.resolve()
    rust = args.rust.resolve()
    env = dict(os.environ, AFNI_DONT_LOGFILE="YES", AFNI_COMPRESSOR="NONE",
               OMP_NUM_THREADS=str(args.workers), OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    errors = {}
    capped_counts = {}

    def run(executable, *cmd, label=None):
        command = [str(executable), *cmd]
        if label:
            command = ["/usr/bin/time", "-l" if platform.system() == "Darwin" else "-v", *command]
        start = time.perf_counter()
        process = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
        wall = time.perf_counter() - start
        if label:
            (root / f"{label}.log").write_text(process.stderr)
        process.check_returncode()
        return process, wall

    def image(name):
        values = np.asarray(nib.load(root / name).dataobj, dtype=np.float64)
        return values.reshape((args.voxels, -1), order="F").T

    def compare(key, actual, expected):
        np.testing.assert_allclose(actual, expected, err_msg=key, **TOL)
        errors[key] = max(errors.get(key, 0.), float(np.max(np.abs(actual - expected))))

    lengths, rows = fixture(root, args.voxels, args.scans, args.noise)
    design_args = ["-input", "input.nii", "-mask", "mask.nii", "-polort", "1",
                   "-concat", "runs.1D", "-censor", "censor.1D", "-ortvec", "nuisance.1D", "N",
                   "-num_stimts", "2", "-stim_file", "1", "stim1.1D", "-stim_label", "1", "A",
                   "-stim_file", "2", "stim2.1D", "-stim_label", "2", "B",
                   "-num_glt", str(args.glts), "-gltsym", "SYM: +A -B", "-glt_label", "1", "difference",
                   "-gltsym", "SYM: +A | +B", "-glt_label", "2", "joint",
                   ]
    extra = [(f"mix_{i:02d}", .5 + .05*i) for i in range(args.glts-2)]
    for i, (label, a_weight) in enumerate(extra, start=3):
        design_args.extend(["-gltsym", f"SYM: +{a_weight:.8g}*A -B", "-glt_label", str(i), label])
    design_args.extend(["-x1D", "design.xmat.1D", "-x1D_stop"])
    run(afni / "3dDeconvolve", *design_args, label="design")
    x = np.loadtxt(root / "design.xmat.1D")
    labels_line = next(line for line in (root / "design.xmat.1D").read_text().splitlines()
                       if "ColumnLabels" in line)
    columns = [x.strip() for x in labels_line.split('"')[1].split(";")]
    ai, bi = columns.index("A#0"), columns.index("B#0")
    assert x.shape == (len(rows), 32)
    c = np.eye(32)[[ai, bi]]
    is_ols = args.mode == "ols"
    case = dict(x=x, y_f32le="selected.f32le", features=args.voxels, mode=args.mode, grid=args.grid,
                rows=rows, run_lengths=lengths, contrasts=[c[:1] - c[1:], c] +
                [a_weight * c[:1] - c[1:] for _, a_weight in extra],
                baseline=[i for i in range(32) if i not in (ai, bi)],
                block_features=args.block, workers=args.workers, cache_bytes=args.cache_bytes)
    (root / "case.json").write_text(json.dumps(case, default=encode) + "\n")
    afni_common = ["-input", "input.nii", "-mask", "mask.nii", "-matrix", "design.xmat.1D",
                   "-Grid", str(args.grid), "-tout", "-fout", "-noFDR"]
    if args.drop_diagnostics and not is_ols:
        run(afni / "3dREMLfit", *afni_common, "-Rvar", "validation_var.nii", label="validation")
        validation_var = image("validation_var.nii")
    if is_ols:
        y = np.fromfile(root / "selected.f32le", "<f4").reshape((len(rows), args.voxels))
        check_beta = np.linalg.lstsq(x, y, rcond=None)[0]
        rss = np.sum((y - x @ check_beta)**2, axis=0)
        expected_variance = rss / (len(rows) - x.shape[1])
        baseline = x[:, case["baseline"]]
        reduced_beta = np.linalg.lstsq(baseline, y, rcond=None)[0]
        reduced_rss = np.sum((y - baseline @ reduced_beta)**2, axis=0)
        uncapped_full_f = (reduced_rss - rss) / 2 / expected_variance
        del y, check_beta
    samples = []
    for rep in range(args.repeats):
        tag = f"afni_{rep}"
        if is_ols:
            executable = afni / "3dDeconvolve"
            afni_args = [*design_args[:-3], "-x1D", f"{tag}_design.xmat.1D",
                         "-jobs", str(args.workers), "-float", "-tout", "-fout", "-noFDR",
                         "-cbucket", f"{tag}_beta.nii", "-bucket", f"{tag}_stat.nii"]
        else:
            executable = afni / "3dREMLfit"
            afni_args = [*afni_common, "-Rbeta", f"{tag}_beta.nii", "-Rbuck", f"{tag}_stat.nii"]
            if not args.drop_diagnostics:
                afni_args.extend(["-Rvar", f"{tag}_var.nii"])
        if rep % 2:
            rp, rust_wall = run(rust, "case.json", label=f"rust_{rep}")
            ap, afni_wall = run(executable, *afni_args, label=tag)
        else:
            ap, afni_wall = run(executable, *afni_args, label=tag)
            rp, rust_wall = run(rust, "case.json", label=f"rust_{rep}")
        rust_fit = json.loads(rp.stdout)
        voxels = rust_fit.pop("voxels")
        if is_ols:
            compare("variance_dense", np.array([v["variance"] for v in voxels]), expected_variance)
        else:
            absvar = validation_var if args.drop_diagnostics else image(f"{tag}_var.nii")
            compare("a_b", np.array([[v["a"], v["b"]] for v in voxels]).T, absvar[:2])
            compare("variance", np.array([v["variance"] for v in voxels]), absvar[3]**2)
        compare("beta", np.array([v["beta"] for v in voxels]).T, image(f"{tag}_beta.nii"))
        stat_labels = run(afni / "3dinfo", "-label", f"{tag}_stat.nii")[0].stdout.strip().split("|")
        stats = dict(zip(stat_labels, image(f"{tag}_stat.nii")))
        full_f = np.array([v["full_f"] for v in voxels])
        joint_f = np.array([v["tests"][1]["f"] for v in voxels])
        if is_ols:
            compare("uncapped_full_f_dense", full_f, uncapped_full_f)
            compare("uncapped_joint_f_dense", joint_f, uncapped_full_f)
            capped_counts = {"full_f": int(np.count_nonzero(full_f > 1000)),
                             "joint_f": int(np.count_nonzero(joint_f > 1000))}
            full_f = np.minimum(full_f, 1000)
            joint_f = np.minimum(joint_f, 1000)
        compare("full_f", full_f, stats["Full_Fstat"])
        suffix = "_GLT" if is_ols else ""
        compare("difference_t", np.array([v["tests"][0]["t"][0] for v in voxels]),
                stats[f"difference{suffix}#0_Tstat"])
        compare("joint_f", joint_f, stats[f"joint{suffix}_Fstat"])
        for i, (label, _) in enumerate(extra, start=2):
            compare(label + "_t", np.array([v["tests"][i]["t"][0] for v in voxels]),
                    stats[f"{label}{suffix}#0_Tstat"])
            compare(label + "_effect", np.array([v["tests"][i]["effect"][0] for v in voxels]),
                    stats[f"{label}{suffix}#0_Coef"])
        if is_ols:
            def elapsed(prefix):
                return float(re.search(r"elapsed time=([0-9.]+)",
                                       next(line for line in ap.stderr.splitlines() if prefix in line)).group(1))
            matrix_setup = float(re.search(r"Matrix setup time = ([0-9.]+)", ap.stderr).group(1))
            times = dict(setup_start=elapsed("Calculations starting")-matrix_setup,
                         gls_done=elapsed("Calculations finished"))
        else:
            times = {name: float(re.search(r"Elapsed=([0-9.]+)",
                                            next(line for line in ap.stderr.splitlines() if prefix in line)).group(1))
                     for name, prefix in [("setup_start", "starting REML setup"),
                                          ("search_done", "ARMA voxel parameters estimated"),
                                          ("gls_done", "GLSQ regression done")]}
        rss = {}
        for label, proc in [("afni", ap), ("rust", rp)]:
            match = re.search(r"([0-9]+)\s+maximum resident set size", proc.stderr)
            if match:
                rss[label] = int(match[1])
            elif match := re.search(r"Maximum resident set size \(kbytes\): ([0-9]+)", proc.stderr):
                rss[label] = int(match[1]) * 1024
        samples.append(dict(afni_wall=afni_wall, rust_wall=rust_wall,
                            afni_stage_times=times, rss_bytes=rss, rust=rust_fit))
        print(f"rep {rep + 1}: AFNI {times}; Rust fit {rust_fit['fit_seconds']:.4f}s", flush=True)
    report = dict(mode=args.mode, scope=("staged OLS compute comparison; Rust emits JSON" if is_ols else
                         "staged compute comparison; Rvar validated separately; Rust emits JSON"
                         if args.drop_diagnostics else "pilot with Rvar diagnostic in AFNI timed trials"),
                  grid=None if is_ols else args.grid, timed_rvar=not is_ols and not args.drop_diagnostics,
                  shape=[args.scans, 32, args.voxels], retained=len(rows), workers=args.workers,
                  glts=args.glts, noise=args.noise,
                  block=args.block, cache_bytes=args.cache_bytes, platform=platform.platform(), tolerance=TOL,
                  afni_sha256=digest(executable), rust_sha256=digest(rust),
                  design_args=design_args, afni_args=afni_args, errors=errors, samples=samples,
                  capped_afni_ols_outputs=capped_counts,
                  source_hashes={f: digest(root / f) for f in
                                 ("input.nii", "mask.nii", "design.xmat.1D", "censor.1D",
                                  "selected.f32le", "case.json")},
                  median_afni_setup_search_fit=statistics.median(
                      s["afni_stage_times"]["gls_done"] - s["afni_stage_times"]["setup_start"] for s in samples),
                  median_rust_prepare_fit=statistics.median(
                      s["rust"]["preparation_seconds"] + s["rust"]["fit_seconds"] for s in samples))
    (root / "receipt.json").write_text(json.dumps(report, indent=2, default=encode) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--afni-bin", required=True, type=Path)
    cli.add_argument("--rust", required=True, type=Path)
    cli.add_argument("--voxels", type=int, default=1000)
    cli.add_argument("--scans", type=int, choices=(300, 1200), default=300)
    cli.add_argument("--glts", type=int, choices=(2, 30), default=2)
    cli.add_argument("--noise", choices=("clustered", "dispersed"), default="clustered")
    cli.add_argument("--mode", choices=("adaptive", "ols"), default="adaptive")
    cli.add_argument("--grid", type=int, choices=(3, 5), default=3)
    cli.add_argument("--drop-diagnostics", action="store_true",
                     help="Validate Rvar separately so its Ljung-Box diagnostic is outside timing")
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--block", type=int, default=1024)
    cli.add_argument("--cache-bytes", type=int, default=32 * 1024 * 1024)
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.voxels <= 0 or args.voxels % 100 or min(args.block, args.workers, args.repeats) <= 0 or args.cache_bytes < 0:
        cli.error("voxel count must be a positive multiple of 100; other settings must be positive")
    if args.mode == "ols" and args.workers != 1:
        cli.error("OLS stage timing currently requires one worker")
    pilot(args)
