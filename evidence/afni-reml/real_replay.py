#!/usr/bin/env python3
"""Compare voxelwise REML on a pinned public two-run BART assay."""

import argparse
import json
import os
from pathlib import Path
import subprocess

import nibabel as nib
import numpy as np

from afni_baseline import TOL, digest
from reference import encode


def replay(afni, rust, stage, out):
    manifest = stage / "fixture.json"
    spec = json.loads(manifest.read_text())
    subject = spec["subjects"][0]
    source = stage / f"{subject['id']}.nii.gz"
    upstream = Path(__file__).resolve().parents[1] / "real-multirun" / "receipt.json"
    pinned = json.loads(upstream.read_text())["staged_sha256"][subject["id"]]
    if digest(source) != subject["sha256"] or subject["sha256"] != pinned:
        raise ValueError("staged NIfTI hash mismatch")
    out.mkdir(parents=True, exist_ok=False)
    image = nib.load(source)
    support = np.asarray(spec["support"])
    mask = np.zeros(np.prod(image.shape[:3]), dtype=np.uint8)
    mask[support] = 1
    nib.save(nib.Nifti1Image(mask.reshape(image.shape[:3], order="F"), image.affine), out / "mask.nii")
    runs = subject["runs"]
    lengths = [r["scans"] for r in runs]
    offsets = np.r_[0, np.cumsum(lengths)]
    rows = np.concatenate([offset + r["retained"] for r, offset in zip(runs, offsets)])
    keep = np.zeros(offsets[-1], dtype=int)
    keep[rows] = 1
    nuisance = np.zeros((offsets[-1], 6 * len(runs)))
    for i, run in enumerate(runs):
        nuisance[offsets[i]:offsets[i+1], 6*i:6*(i+1)] = run["motion"]
    np.savetxt(out / "censor.1D", keep, fmt="%d")
    np.savetxt(out / "concat.1D", [offsets[:-1]], fmt="%d")
    np.savetxt(out / "nuisance.1D", nuisance, fmt="%.10g")

    env = dict(os.environ, AFNI_DONT_LOGFILE="YES", AFNI_COMPRESSOR="NONE",
               OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    commands = []
    def run(command, *args, label=None):
        command = [str(command), *map(str, args)]
        commands.append([Path(command[0]).name, *["<staged>/" + source.name
                         if arg == str(source) else arg for arg in command[1:]]])
        result = subprocess.run(command, cwd=out, env=env, capture_output=True, text=True)
        if label:
            (out / f"{label}.log").write_text(result.stderr)
        if result.returncode:
            raise RuntimeError(result.stderr)
        return result.stdout

    names = ("pumps", "control", "cash", "explode")
    options = ["-input", source, "-mask", "mask.nii", "-polort", "1",
               "-concat", "concat.1D", "-censor", "censor.1D",
               "-ortvec", "nuisance.1D", "N", "-num_stimts", str(len(names)),
               "-local_times"]
    for j, name in enumerate(names):
        timing = [" ".join(f"{t:.8f}" for t, k in run["events"] if k == j) or "*" for run in runs]
        (out / f"{name}.1D").write_text("\n".join(timing) + "\n")
        options += ["-stim_times", str(j+1), f"{name}.1D", "SPMG1", "-stim_label", str(j+1), name]
    options += ["-num_glt", "1", "-gltsym", "SYM: +pumps -control", "-glt_label", "1",
                "task_diff", "-x1D", "design.xmat.1D", "-x1D_stop"]
    run(afni / "3dDeconvolve", *options, label="design")
    run(afni / "3dREMLfit", "-input", source, "-matrix", "design.xmat.1D",
        "-mask", "mask.nii", "-Grid", "3", "-noFDR", "-tout", "-fout",
        "-Rbeta", "beta.nii", "-Rbuck", "stats.nii", "-Rvar", "variance.nii", label="afni")
    x = np.loadtxt(out / "design.xmat.1D")
    labels = next(line for line in (out / "design.xmat.1D").read_text().splitlines()
                  if "ColumnLabels" in line).split('"')[1].split(";")
    labels = [s.strip() for s in labels]
    columns = [labels.index(f"{name}#0") for name in names]
    c = np.eye(x.shape[1])[columns]
    y = np.asanyarray(image.dataobj).reshape((-1, offsets[-1]), order="F")[support].T
    y[rows].astype("<f4").tofile(out / "selected.f32le")
    inputs = dict(x=x, y_f32le="selected.f32le", features=len(support), mode="adaptive",
                  rows=rows, run_lengths=lengths, contrasts=[c[:1]-c[1:2]],
                  baseline=[i for i in range(x.shape[1]) if i not in columns],
                  block_features=512, workers=8, cache_bytes=32*1024*1024)
    (out / "rust.json").write_text(json.dumps(inputs, default=encode) + "\n")
    actual = json.loads(run(rust, "rust.json", label="rust"))
    voxels = actual.pop("voxels")
    assert actual["df"] == len(rows) - x.shape[1]

    def values(name):
        return nib.load(out / name).get_fdata().reshape((mask.size, -1), order="F")[support].T

    stats = dict(zip(run(afni / "3dinfo", "-label", "stats.nii").strip().split("|"), values("stats.nii")))
    var = values("variance.nii")
    errors = {}
    def compare(name, arr, expect):
        np.testing.assert_allclose(arr, expect, err_msg=name, **TOL)
        errors[name] = float(np.max(np.abs(arr - expect)))
    compare("a_b", np.array([[v["a"], v["b"]] for v in voxels]).T, var[:2])
    compare("variance", np.array([v["variance"] for v in voxels]), var[3]**2)
    compare("beta", np.array([v["beta"] for v in voxels]).T, values("beta.nii"))
    compare("effect", np.array([v["tests"][0]["effect"][0] for v in voxels]), stats["task_diff#0_Coef"])
    compare("t", np.array([v["tests"][0]["t"][0] for v in voxels]), stats["task_diff#0_Tstat"])
    compare("full_f", np.array([v["full_f"] for v in voxels]), stats["Full_Fstat"])
    report = dict(subject=subject["id"], run_lengths=lengths, retained=len(rows), voxels=len(support),
                  dataset="OpenNeuro ds000001 public BART lattice, first staged subject",
                  script_sha256=digest(Path(__file__)),
                  staged_manifest_sha256=digest(manifest), staged_nifti_sha256=subject["sha256"],
                  upstream_receipt_sha256=digest(upstream),
                  afni_sha256=digest(afni / "3dREMLfit"), rust_sha256=digest(rust),
                  hashes={p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()},
                  tolerance=TOL, max_abs_errors=errors, rust=actual, commands=commands)
    (out / "receipt.json").write_text(json.dumps(report, indent=2, default=encode) + "\n")
    print(json.dumps(errors, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--afni-bin", type=Path, required=True)
    cli.add_argument("--rust", type=Path, required=True)
    cli.add_argument("staged_bart", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    replay(args.afni_bin.resolve(), args.rust.resolve(), args.staged_bart.resolve(), args.output.resolve())
