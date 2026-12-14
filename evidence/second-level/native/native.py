"""Native second-level peers. Each input row is one independent subject."""
from pathlib import Path
import os
import json
import subprocess
import hashlib
import re
import shutil
import scipy
import sys
import nibabel as nib
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
FSL = Path(os.environ["FSLDIR"]) / "bin/flameo"


def pins():
    programs = {
        "3dMEMA",
        "3dinfo",
        "3dMEMA.R",
        "AFNIio.R",
        "R_io.so",
        "@GetAfniOrient",
        "@global_parse",
        "3dnewid",
    }
    afni = Path(shutil.which("3dMEMA")).parent
    files = (
        [afni / k for k in sorted(programs)]
        + [FSL]
        + [
            Path(os.environ["SPM_DIR"]) / k
            for k in (
                "spm_spm.m",
                "spm_contrasts.m",
                "spm_SpUtil.m",
                "spm_sp.m",
                "spm_FcUtil.m",
            )
        ]
    )
    result = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    result["numpy"] = np.__version__
    result["scipy"] = scipy.__version__
    result["nibabel"] = nib.__version__
    result["octave"] = subprocess.check_output(
        ["octave-cli", "--version"], text=True
    ).splitlines()[0]
    result["R"] = subprocess.check_output(
        ["Rscript", "--vanilla", "-e", "cat(R.version.string)"], text=True
    )
    return result


def run(folder, name, args):
    with (folder / (name + ".log")).open("w") as log:
        subprocess.run(
            args, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    (folder / (name + ".args.json")).write_text(
        json.dumps(
            [
                Path(str(arg)).name if Path(str(arg)).is_absolute() else str(arg)
                for arg in args
            ]
        )
        + "\n"
    )


def vest(path, x, contrast=False):
    with path.open("w") as out:
        print(f"/NumWaves {x.shape[1]}", file=out)
        print(("/NumContrasts" if contrast else "/NumPoints"), len(x), file=out)
        print("/Matrix", file=out)
        np.savetxt(out, x, fmt="%.17g")


def image(folder, name, values):
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    im = nib.Nifti1Image(values, affine)
    im.header.set_xyzt_units("mm", "sec")
    nib.save(im, folder / (name + ".nii"))


def prepare(folder, ids, x, contrast, y, v, mask, *, design_ids):
    if list(ids) != list(design_ids):
        raise ValueError("design and image subject order disagree")
    y, v = np.asarray(y, dtype="f4"), np.asarray(v, dtype="f4")
    if (
        len(set(ids)) != len(ids)
        or len(x) != len(ids)
        or y.shape != (len(ids), mask.sum())
        or v.shape != y.shape
        or not np.isfinite(y).all()
        or not np.isfinite(v).all()
        or np.any(v <= 0)
        or not np.isfinite(x).all()
        or np.linalg.matrix_rank(x) != x.shape[1]
        or contrast.shape != (x.shape[1],)
        or not np.isfinite(contrast).all()
        or not contrast.any()
        or len(x) <= x.shape[1]
        or not mask.any()
    ):
        raise ValueError("incomplete subject inputs or invalid design")
    folder.mkdir(parents=True)
    np.savetxt(folder / "x.txt", x, fmt="%.17g")
    np.savetxt(folder / "c.txt", contrast, fmt="%.17g")
    (folder / "ids.txt").write_text("\n".join(ids) + "\n")
    vest(folder / "design.mat", x)
    vest(folder / "design.con", contrast[None, :], True)
    vest(folder / "design.grp", np.ones((len(x), 1)))
    image(folder, "mask", mask.astype("u1"))
    for key, data in (("cope", y), ("varcope", v), ("t", y / np.sqrt(v))):
        a = np.zeros((*mask.shape, len(x)), dtype="<f4", order="F")
        a[mask, :] = data.T
        image(folder, key, a)


def read(folder, path, mask):
    out = nib.load(folder / path)
    if out.shape[:3] != mask.shape or not np.allclose(
        out.affine, np.diag([-2.0, 2.0, 2.0, 1.0])
    ):
        raise ValueError(f"output geometry mismatch: {path}")
    return out.get_fdata()[mask]


def spm(folder, mask):
    run(folder, "spm", ["octave-cli", "-qf", HERE / "group_spm.m"])
    df = float((folder / "spm/df.txt").read_text())
    if (
        df
        != len((folder / "ids.txt").read_text().splitlines())
        - np.loadtxt(folder / "x.txt", ndmin=2).shape[1]
    ):
        raise ValueError("unexpected SPM df")
    b, t = [read(folder, f"spm/{s}_0001.nii", mask) for s in ("con", "spmT")]
    return b, t, 2 * stats.t.sf(abs(t), df)


def flame(folder, mask, mode, *, outliers=False):
    if mode not in {"flame1", "flame12"}:
        raise ValueError(mode)
    run(
        folder,
        mode,
        [
            FSL,
            "--cope=cope.nii",
            "--varcope=varcope.nii",
            "--mask=mask.nii",
            "--dm=design.mat",
            "--tc=design.con",
            "--cs=design.grp",
            "--ld=" + mode,
            "--runmode=" + mode,
            "--seed=16483",
            "--sdof=-1",
            *(["--inferoutliers"] if outliers else []),
        ],
    )
    b, z = [read(folder, f"{mode}/{s}1.nii", mask) for s in ("cope", "zstat")]
    return b, z, 2 * stats.norm.sf(abs(z))


def mema(folder, mask, design, ids, x, *, outliers=False, jobs=1):
    raw = read(folder, "cope.nii", mask)
    t_input = read(folder, "t.nii", mask)
    if np.any(t_input == 0) or not np.allclose(
        (raw / t_input) ** 2, read(folder, "varcope.nii", mask), rtol=5e-7, atol=0
    ):
        raise ValueError("MEMA cannot recover these sampling variances")
    if (folder / "ids.txt").read_text().splitlines() != list(ids) or not np.array_equal(
        x, np.loadtxt(folder / "x.txt", ndmin=2)
    ):
        raise ValueError("MEMA subject or design mismatch")
    if design not in {"mean", "diff", "adj"}:
        raise ValueError(design)
    if design == "diff":
        if not np.all((x == 0) | (x == 1)) or not np.all(x.sum(axis=1) == 1):
            raise ValueError("expected two disjoint indicator columns")
        expected = [-1.0, 1.0]
    else:
        expected = [1.0] if design == "mean" else [1.0, 0.0, 0.0]
        if not np.all(x[:, 0] == 1) or not np.allclose(
            x[:, 1:].mean(axis=0), 0.0, atol=1e-12
        ):
            raise ValueError("MEMA covariates must be centered")
    if not np.array_equal(np.loadtxt(folder / "c.txt", ndmin=1), expected):
        raise ValueError("unsupported MEMA contrast")
    args = [
        "3dMEMA",
        "-prefix",
        "mema.nii",
        "-mask",
        "mask.nii",
        "-HKtest",
        "-jobs",
        str(jobs),
        *(["-model_outliers"] if outliers else []),
    ]
    groups = ["A", "B"] if design == "diff" else ["A"]
    if design == "diff":
        args.extend(["-groups", "A", "B", "-equal_variance"])
    if design == "adj":
        with (folder / "cov.txt").open("w") as out:
            print("subj trend binary", file=out)
            for name, row in zip(ids, x):
                print(name, *row[1:], file=out)
        args.extend(["-covariates", "cov.txt"])
    for group in groups:
        args.extend(["-set", group])
        for i, name in enumerate(ids):
            if design == "diff" and x[i, groups.index(group)] != 1:
                continue
            args.extend([name, f"cope.nii[{i}]", f"t.nii[{i}]"])
    run(folder, "mema", args)
    a = read(folder, "mema.nii", mask).reshape(mask.sum(), -1)
    hdr = subprocess.check_output(
        ["3dinfo", "-verb", "mema.nii"], cwd=folder, text=True, stderr=subprocess.STDOUT
    )
    label = "B-A" if design == "diff" else "A"
    labels = (
        subprocess.check_output(["3dinfo", "-label", "mema.nii"], cwd=folder, text=True)
        .strip()
        .split("|")
    )
    dfs = re.findall(r"statcode = fitt;\s+statpar = ([0-9]+)", hdr)
    if not dfs or any(int(v) != len(x) - x.shape[1] for v in dfs):
        raise ValueError("MEMA df mismatch")
    j = 4 if design == "diff" else 0
    if labels[j : j + 2] != [label + ":b", label + ":t"]:
        raise ValueError("MEMA brick selection")
    b, t = a[:, j], a[:, j + 1]
    return b, t, 2 * stats.t.sf(abs(t), len(x) - x.shape[1])


def smoke(root, design, variant):
    n = 16
    i = np.arange(n)
    ids = [f"sub{j:03d}" for j in i]
    x = np.ones((n, 1))
    c = np.array([1.0])
    if design == "diff":
        x = np.column_stack([i < n // 2, i >= n // 2]).astype(float)
        c = np.array([-1.0, 1.0])
    if design == "adj":
        x = np.column_stack([x, (i - (n - 1) / 2) / (n / 2), i % 2 - 0.5])
        c = np.array([1.0, 0.0, 0.0])
    rng = np.random.default_rng(33125)
    mask = np.ones((6, 6, 6), dtype=bool)
    y = (rng.normal(size=(n, mask.sum())) + 0.3 + (i[:, None] >= 8) * 0.25).astype("f4")
    v = np.full_like(y, 0.04)
    if variant == "permuted":
        order = rng.permutation(n)
        x, y, v, ids = x[order], -y[order], v[order], [ids[k] for k in order]
    if variant == "unequal":
        v[:8] *= 6
        v[8:] *= 0.25
    folder = root / (design + "-" + variant)
    try:
        prepare(folder, ids, x, c, y, v, mask, design_ids=ids[::-1])
    except ValueError:
        pass
    else:
        raise AssertionError("subject mismatch escaped validation")
    prepare(folder, ids, x, c, y, v, mask, design_ids=ids)
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    b = c @ coef
    df = n - len(c)
    se = np.sqrt(
        np.sum((y - x @ coef) ** 2, axis=0) / df * (c @ np.linalg.solve(x.T @ x, c))
    )
    p0 = 2 * stats.t.sf(abs(b / se), df)
    report = {
        "design": design,
        "variant": variant,
        "df": df,
        "n": n,
        "voxels": len(b),
        "input": {
            name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
            for name in (
                "ids.txt",
                "design.con",
                "design.mat",
                "design.grp",
                "mask.nii",
                "cope.nii",
                "varcope.nii",
                "t.nii",
            )
        },
    }
    for key, provider in [
        ("spm", lambda: spm(folder, mask)),
        ("flame1", lambda: flame(folder, mask, "flame1")),
        ("flame12", lambda: flame(folder, mask, "flame12")),
        ("mema", lambda: mema(folder, mask, design, ids, x)),
    ]:
        e, t, p = provider()
        raw = np.column_stack([e, t, p])
        if (
            raw.shape != (len(b), 3)
            or not np.isfinite(raw).all()
            or np.any((p < 0) | (p > 1))
        ):
            raise ValueError(key)
        if key == "spm" or variant != "unequal":
            if key == "flame12":
                if np.corrcoef(e, b)[0, 1] < 0.98 or np.max(abs(e - b)) > 0.2:
                    raise ValueError("MCMC direction/scale mismatch")
            else:
                np.testing.assert_allclose(e, b, atol=2e-6, rtol=0)
                if key != "flame1":
                    np.testing.assert_allclose(t, b / se, atol=2e-5, rtol=0)
                np.testing.assert_allclose(
                    p, p0, atol=0.002 if key == "flame1" else 2e-6, rtol=0
                )
        path = root / f"{design}-{variant}-{key}.txt"
        np.savetxt(path, raw, fmt="%.12g")
        report[key] = {
            "max_effect_deviation": float(np.max(abs(e - b))),
            "max_p_deviation": float(np.max(abs(p - p0))),
            "args": json.loads((folder / (key + ".args.json")).read_text()),
        }
        if (
            variant == "unequal"
            and key in ("mema", "flame1")
            and np.max(abs(e - b)) < 0.01
        ):
            raise ValueError("precision perturbation ignored")
        print(design, variant, key, "passed", flush=True)
    return report


if __name__ == "__main__":
    actual = pins()
    if actual != json.loads((HERE / "pins.json").read_text()):
        raise ValueError("native peer identity mismatch")
    root = Path(sys.argv[1]).resolve()
    root.mkdir()
    results = [
        smoke(root, design, variant)
        for design, variant in [
            ("mean", "equal"),
            ("adj", "equal"),
            ("diff", "equal"),
            ("diff", "permuted"),
            ("mean", "unequal"),
        ]
    ]
    (root / "runs.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n"
    )
