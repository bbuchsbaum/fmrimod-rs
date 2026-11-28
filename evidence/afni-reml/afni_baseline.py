#!/usr/bin/env python3
"""Run pinned AFNI commands against dense reference calculations on a small volume."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time

import nibabel as nib
import numpy as np

from reference import correlation, dense_fit, encode


CUTOFF = 1e-4
TOL = dict(rtol=2e-4, atol=3e-5)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_fixture(out):
    lengths = [46, 38]
    n = sum(lengths)
    keep = np.ones(n, dtype=int)
    keep[[0, 10, 11, 43, 46, 53, 54, 55, 82]] = 0
    rows = np.flatnonzero(keep)
    t = np.arange(n, dtype=float)
    signals = np.column_stack([np.sin(t * .23), np.cos(t * .31)])
    rng = np.random.default_rng(20261128)
    v = 24
    y = 100 + signals @ rng.normal(size=(2, v))
    for i in range(v):
        a, b = [(0., 0.), (.5, .25), (.7, -.2), (.8, .5)][i % 4]
        y[:, i] += np.linalg.cholesky(correlation(a, b, lengths, np.arange(n))) @ rng.normal(size=n)
    y = y.astype(np.float32)
    spatial = (4, 3, 2)
    affine = np.diag([3., 3., 3., 1.])
    image = nib.Nifti1Image(y.T.reshape((*spatial, n), order="F"), affine)
    image.header.set_xyzt_units("mm", "sec")
    image.header.set_zooms((3., 3., 3., 1.))
    nib.save(image, out / "input.nii")
    nib.save(nib.Nifti1Image(np.ones(spatial, dtype=np.uint8), affine), out / "mask.nii")
    np.savetxt(out / "censor.1D", keep, fmt="%d")
    np.savetxt(out / "runs.1D", [[0, lengths[0]]], fmt="%d")
    for i, signal in enumerate(signals.T):
        np.savetxt(out / f"stim{i+1}.1D", signal, fmt="%.9g")
    c = np.eye(6)[-2:]
    np.savetxt(out / "difference.1D", [c[0] - c[1]], fmt="%d")
    np.savetxt(out / "joint.1D", c, fmt="%d")
    return lengths, rows, y, [c[:1] - c[1:], c]


def adaptive_winners(x, y, lengths, rows, contrasts, cutoff):
    """Replicate the pinned Grid 3 positive-correlation search using dense scores."""
    grid = {(0, 8): np.zeros(2)}
    for j in range(17):
        for i in range(9):
            a, b = i * .1, j * .1 - .8
            lam = (a+b) * (1+a*b) / (1+2*a*b+b*b)
            if lam >= cutoff:
                grid[(i, j)] = np.array([a, b])
    fits = {ij: dense_fit(x, y, correlation(*ab, lengths, rows, cutoff), contrasts, (0, 1, 2, 3))
            for ij, ab in grid.items()}
    results = []
    for voxel in range(y.shape[1]):
        best = (0, 8)
        bounds = (0, 8, 0, 16)
        for stride in (2, 1):
            lo_i, hi_i, lo_j, hi_j = bounds
            for j in range(lo_j, hi_j + 1, stride):
                for i in range(lo_i, hi_i + 1, stride):
                    ij = (i, j)
                    if ij in fits and fits[ij]["score"][voxel] < fits[best]["score"][voxel]:
                        best = ij
            i, j = best
            bounds = (max(0, i-stride), min(8, i+stride), max(0, j-stride), min(16, j+stride))
        results.append((grid[best], fits[best]))
    return results


def run_suite(afni_bin, out):
    out.mkdir(parents=True, exist_ok=False)
    executables = ["3dDeconvolve", "3dREMLfit", "3dinfo"]
    refs = {}
    for name in executables:
        path = afni_bin / name
        if not path.is_file():
            raise FileNotFoundError(path)
        refs[name] = {"sha256": digest(path)}
    env = dict(os.environ, AFNI_DONT_LOGFILE="YES", AFNI_COMPRESSOR="NONE",
               AFNI_NIFTI_TYPE_WARN="NO", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1")
    runs = []
    errors = {}

    def run(name, *args, log=None):
        command = [str(afni_bin / name), *args]
        start = time.perf_counter()
        result = subprocess.run(command, cwd=out, env=env, capture_output=True, text=True)
        if log:
            (out / (log + ".log")).write_text(result.stdout + result.stderr)
            runs.append(dict(command=[name, *args], seconds=time.perf_counter() - start))
        if result.returncode:
            raise RuntimeError(f"{command}\n{result.stdout}\n{result.stderr}")
        return result.stdout.strip()

    def data(name):
        arr = np.asarray(nib.load(out / name).dataobj, dtype=np.float64)
        return arr.reshape((24, -1), order="F").T

    def compare(label, actual, expected):
        np.testing.assert_allclose(actual, expected, err_msg=label, **TOL)
        errors[label] = float(np.max(np.abs(actual - expected)))

    def bucket(name, expected):
        labels = run("3dinfo", "-label", name).split("|")
        values = data(name)
        if len(labels) != len(values):
            raise ValueError((name, labels, values.shape))
        by_name = dict(zip(labels, values))
        compare(name + "_Full_Fstat", by_name["Full_Fstat"], expected["full_f"])
        compare(name + "_difference_effect", by_name["difference#0_Coef"], expected["tests"][0]["effect"][0])
        compare(name + "_difference_t", by_name["difference#0_Tstat"], expected["tests"][0]["t"][0])
        compare(name + "_joint_f", by_name["joint_Fstat"], expected["tests"][1]["f"])
        return labels

    lengths, rows, y, cs = make_fixture(out)
    for name in refs:
        refs[name]["version"] = run(name, "-ver")
    run("3dDeconvolve", "-input", "input.nii", "-mask", "mask.nii",
        "-polort", "1", "-concat", "runs.1D", "-censor", "censor.1D",
        "-num_stimts", "2", "-stim_file", "1", "stim1.1D", "-stim_label", "1", "A",
        "-stim_file", "2", "stim2.1D", "-stim_label", "2", "B",
        "-num_glt", "2", "-glt", "1", "difference.1D", "-glt_label", "1", "difference",
        "-glt", "2", "joint.1D", "-glt_label", "2", "joint",
        "-jobs", "1", "-float", "-tout", "-fout", "-nobout",
        "-x1D", "design.xmat.1D", "-bucket", "ols.nii", "-errts", "ols_resid.nii", log="ols")
    x = np.loadtxt(out / "design.xmat.1D")
    assert x.shape == (len(rows), 6)
    ys = y[rows].astype(float)
    ols = dense_fit(x, ys, np.eye(len(rows)), cs, (0, 1, 2, 3))
    compare("ols_residual_variance", np.sum(data("ols_resid.nii")[rows]**2, axis=0) / ols["df"],
            ols["variance"])
    labels = {"ols": bucket("ols.nii", ols)}

    def run_reml(mode, extra):
        run("3dREMLfit", "-input", "input.nii", "-mask", "mask.nii",
            "-matrix", "design.xmat.1D", "-CORcut", str(CUTOFF),
            "-tout", "-fout", "-Rbeta", f"{mode}_beta.nii",
            "-Rbuck", f"{mode}.nii", "-Rvar", f"{mode}_var.nii",
            "-Rwherr", f"{mode}_white_resid.nii", *extra, log=mode)

    # Dyadic values make AFNI's float parsing for fixed coefficients exact.
    a, b = .75, .25
    run_reml("fixed", ["-ABfile", f"={a},{b}"])
    fixed = dense_fit(x, ys, correlation(a, b, lengths, rows, CUTOFF), cs, (0, 1, 2, 3))
    compare("fixed_beta", data("fixed_beta.nii"), fixed["beta"])
    compare("fixed_variance", data("fixed_var.nii")[3]**2, fixed["variance"])
    compare("fixed_white_residual", data("fixed_white_resid.nii")[rows], fixed["residual"])
    labels["fixed"] = bucket("fixed.nii", fixed)

    run_reml("adaptive", ["-Grid", "3"])
    winners = adaptive_winners(x, ys, lengths, rows, cs, CUTOFF)
    v = np.arange(len(winners))
    expected_ab = np.column_stack([ab for ab, _ in winners])
    expected_beta = np.column_stack([fit["beta"][:, j] for j, (_, fit) in zip(v, winners)])
    expected_variance = np.array([fit["variance"][j] for j, (_, fit) in zip(v, winners)])
    ab_var = data("adaptive_var.nii")
    compare("adaptive_parameters", ab_var[:2], expected_ab)
    compare("adaptive_beta", data("adaptive_beta.nii"), expected_beta)
    compare("adaptive_variance", ab_var[3]**2, expected_variance)
    selected = dict(full_f=np.array([fit["full_f"][j] for j, (_, fit) in zip(v, winners)]),
                    tests=[{k: np.column_stack([fit["tests"][0][k][:, j]
                                               for j, (_, fit) in zip(v, winners)])
                            for k in ("effect", "t")},
                           {"f": np.array([fit["tests"][1]["f"][j]
                                           for j, (_, fit) in zip(v, winners)])}])
    labels["adaptive"] = bucket("adaptive.nii", selected)
    report = dict(architecture=platform.machine(), platform=platform.platform(),
                  numpy=np.__version__, nibabel=nib.__version__, executables=refs,
                  declared_source="58ecc512ae2d0fc11d70c9c4ed01b4bc38ff06cc",
                  generator_sha256=digest(Path(__file__)),
                  reference_sha256=digest(Path(__file__).with_name("reference.py")),
                  runs=runs, output_labels=labels, tolerance=TOL, maximum_abs_errors=errors,
                  hashes={p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()},
                  scope="native executable parity smoke, not a timing benchmark")
    (out / "receipt.json").write_text(json.dumps(report, indent=2, default=encode) + "\n")
    print(json.dumps(errors, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--afni-bin", type=Path, default=None)
    parser.add_argument("output", type=Path, help="New directory for outputs and receipt")
    args = parser.parse_args()
    directory = args.afni_bin or (Path(exe).parent if (exe := shutil.which("3dREMLfit")) else None)
    if directory is None:
        parser.error("Specify --afni-bin or put AFNI on PATH")
    run_suite(directory.resolve(), args.output.resolve())
