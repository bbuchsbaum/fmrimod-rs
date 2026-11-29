#!/usr/bin/env python3
"""Preregistered Gaussian coverage screen for conditional first-level REML intervals."""

import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import scipy
from scipy.stats import t as student

from afni_baseline import digest
from reference import correlation, dense_fit, encode


SEED = 20261130
ATTEMPTS = 5000
EFFECT = 0.7


def wilson(successes, trials):
    z = 1.959963984540054
    rate = successes / trials
    scale = 1 + z*z/trials
    mid = (rate + z*z/(2*trials)) / scale
    width = z * np.sqrt((rate*(1-rate) + z*z/(4*trials)) / trials) / scale
    return [max(0., mid-width), min(1., mid+width)]


def screen(rust, root):
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(SEED)
    lengths = [90, 90]
    scans = np.arange(sum(lengths))
    rows = scans[(scans % 11 != 0) & ~np.isin(scans, [24, 25, 26, 91, 92])]
    x = np.column_stack([rows < 90, rows >= 90, np.sin(rows * .071)])
    c = np.array([[0., 0., 1.]])
    critical = student.ppf(.975, len(rows) - x.shape[1])
    truth_panels = dict(homogeneous=[(.45, .25)],
                        heterogeneous=[(0., 0.), (.45, .25), (.7, -.2), (.8, .6)])
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    receipt = {"seed": SEED, "attempted_per_panel": ATTEMPTS, "rust_sha256": digest(rust),
               "script_sha256": digest(Path(__file__)),
               "numpy": np.__version__, "scipy": scipy.__version__,
               "reference_sha256": digest(Path(__file__).with_name("reference.py")),
               "threshold": "95% Wilson interval inside [0.93,0.97] and 95% fit failure upper bound <= 0.01",
               "panels": {}}

    def generate(truth, attempts=ATTEMPTS):
        y = np.empty((len(x), attempts))
        for j, (a, b) in enumerate(truth):
            group = slice(j, None, len(truth))
            size = len(range(j, attempts, len(truth)))
            chol = np.linalg.cholesky(correlation(a, b, lengths, rows))
            y[:, group] = EFFECT * x[:, 2:3] + chol @ rng.normal(size=(len(x), size))
        return y

    def fit_rust(y, mode, name):
        signal = root / f"{name}.f32le"
        y.astype("<f4").tofile(signal)
        case = dict(x=x, y_f32le=signal.name, features=y.shape[1], mode=mode,
                    rows=rows, run_lengths=lengths, contrasts=[c], baseline=[0, 1],
                    block_features=512, workers=1, cache_bytes=32*1024*1024, target_features=ATTEMPTS)
        path = root / f"{name}.json"
        path.write_text(json.dumps(case, default=encode) + "\n")
        result = subprocess.run([str(rust), path.name], cwd=root, env=env, check=True,
                                capture_output=True, text=True)
        (root / f"{name}_result.json").write_text(result.stdout)
        return json.loads(result.stdout)["voxels"]

    def fit_given(y, parameters):
        estimates = np.full(len(parameters), np.nan)
        se = estimates.copy()
        buckets = {}
        for j, ab in enumerate(parameters):
            if ab is not None:
                buckets.setdefault(ab, []).append(j)
        for (a, b), js in buckets.items():
            fit = dense_fit(x, y[:, js], correlation(a, b, lengths, rows), [c], (0, 1))
            estimates[js] = fit["tests"][0]["effect"][0]
            se[js] = fit["tests"][0]["se"][0]
        return estimates, se

    def assess(name, effect, se, fitted=None, true=None):
        valid = np.isfinite(effect) & np.isfinite(se) & (se > 0)
        delivered = int(valid.sum())
        covered = int((np.abs(effect[valid] - EFFECT) <= critical * se[valid]).sum())
        lo, hi = wilson(covered, delivered) if delivered else (None, None)
        failure_upper = wilson(ATTEMPTS-delivered, ATTEMPTS)[1]
        result = dict(delivered=delivered, covered=covered,
                      conditional_coverage=covered/delivered if delivered else None,
                      conditional_null_rejection=(delivered-covered)/delivered if delivered else None,
                      joint_delivery_and_coverage=covered/ATTEMPTS,
                      conditional_coverage_wilson=[lo, hi],
                      failure_upper=failure_upper,
                      mean_effect_error=float(np.mean(effect[valid] - EFFECT)) if delivered else None,
                      effect_rmse=float(np.sqrt(np.mean((effect[valid] - EFFECT)**2))) if delivered else None,
                      passes=bool(delivered and lo >= .93 and hi <= .97 and failure_upper <= .01))
        if fitted is not None:
            # Compare implied lag correlations rather than parameter differences
            # along flat profiles near white noise.
            error = []
            for j, ab in enumerate(fitted):
                if ab is None:
                    continue
                a, b = ab
                at, bt = true[j]
                ac = (a+b)*(1+a*b)/(1+2*a*b+b*b)
                tc = (at+bt)*(1+at*bt)/(1+2*at*bt+bt*bt)
                error.append([ac-tc, ac*a-tc*at])
            result["acf_lag_1_2_rmse"] = np.sqrt(np.mean(np.square(error), axis=0))
        receipt["panels"][name] = result

    reference_rng = np.random.default_rng(SEED + 1)
    for panel, specifications in truth_panels.items():
        y = generate(specifications).astype(np.float32).astype(float)
        actual_params = [specifications[j % len(specifications)] for j in range(ATTEMPTS)]
        effect, se = fit_given(y, actual_params)
        assess(panel + "_known_stationary", effect, se)
        exact_params = None
        for mode in ("exact", "adaptive"):
            vx = fit_rust(y, mode, panel + "_" + mode)
            effect = np.array([v["tests"][0]["effect"][0] if "tests" in v else np.nan for v in vx])
            se = np.array([v["tests"][0]["se"][0] if "tests" in v else np.nan for v in vx])
            params = [(v["a"], v["b"]) if "a" in v else None for v in vx]
            assess(panel + "_" + mode, effect, se, params, actual_params)
            if mode == "exact":
                exact_params = params
        if panel == "homogeneous":
            heldout = generate(specifications).astype(np.float32).astype(float)
            effect, se = fit_given(heldout, exact_params)
            assess(panel + "_exact_independent_noise", effect, se)
        # Use 64 independent representative voxels once per panel. Inference
        # in this arm conditions on that shared estimate.
        representatives = np.empty((len(x), 64))
        for group, (a, b) in enumerate(specifications):
            chol = np.linalg.cholesky(correlation(a, b, lengths, rows))
            ids = np.arange(group, 64, len(specifications))
            representatives[:, ids] = EFFECT * x[:, 2:3] + chol @ reference_rng.normal(size=(len(x), len(ids)))
        pooled = fit_rust(np.column_stack([y, representatives]), "shared_ar", panel + "_shared_ar")
        pooled_effect = np.array([v["tests"][0]["effect"][0] for v in pooled])
        pooled_se = np.array([v["tests"][0]["se"][0] for v in pooled])
        pooled_params = [(v["a"], v["b"]) for v in pooled]
        assess(panel + "_shared_ar", pooled_effect, pooled_se, pooled_params, actual_params)
        receipt["panels"][panel + "_shared_ar"]["shared_coefficient"] = pooled_params[0][0]

    receipt["hashes"] = {p.name: digest(p) for p in sorted(root.iterdir())}
    (root / "receipt.json").write_text(json.dumps(receipt, indent=2, default=encode) + "\n")
    print(json.dumps(receipt["panels"], indent=2, default=encode))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rust", required=True, type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    screen(args.rust.resolve(), args.output.resolve())
