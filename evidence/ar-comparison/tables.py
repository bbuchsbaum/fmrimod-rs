"""Produce the readable tables from numerical receipts. Needs only Python."""
import argparse
from collections import Counter
from pathlib import Path
import csv
import json
import statistics

MAIN = ("block40", "block28")
TRANSFER = ("event", "slow", "homogeneous")
PRIMARY = ("adaptive", "AFNI", "FILM", "SPM-AR", "SPM-FAST", "REML")
SECONDARY = (
    "REML-wide",
    "voxel-AR6",
    "local-AR1",
    "local-AR6",
    "FAST-Rust",
    "shared-shape",
    "nonspatial",
    "library",
)
EXTRA = ("Nilearn-AR1", "Nilearn-AR6", "smoothed-YW6")
PRIOR = ("directional-base", "directional", "envelope", "fixed", "population")
ALL = PRIMARY + SECONDARY + EXTRA
POOL = ("adaptive", "local-AR6", "nonspatial")
SITES = ("ds003673", "ds003592")


def table(out, columns, rows):
    def row(values):
        assert len(columns) == len(values)
        return "| " + " | ".join(map(str, values)) + " |"

    out.extend([row(columns), row(["---"] + ["---:"] * (len(columns) - 1))])
    out.extend(row(values) for values in rows)
    out.append("")


def num(value, digits=5):
    if value is None:
        return "—"
    if abs(value) < 0.5 * 10**-digits:
        value = 0.0
    return f"{value:.{digits}f}".replace("-", "−")


def pct(p, digits=1):
    return "—" if p is None else num(p * 100, digits) + "%"


def interval(rec, level=95):
    if rec["estimate"] is None:
        return "—"
    lo, hi = rec["lo" + str(level)], rec["hi" + str(level)]
    return f'{num(rec["estimate"])} [{num(lo)}, {num(hi)}]'


def estimate(record, metric):
    return record[metric]["estimate"]


def read(root, key):
    return json.loads((root / (key + ".json")).read_text())


def overview(out, root, panels, supplement):
    pooled = read(root, "primary")["methods"]
    assert set(pooled) == set(PRIMARY + SECONDARY)
    out.extend(
        [
            "# Detailed comparison tables",
            "",
            "Read the [interpretation](README.md), [methods](METHODS.md) and "
            "[decision rules](CANDIDATE.md) first. [Regenerate these tables](tables.py) "
            "from the [numerical receipts](results/). A dash indicates no estimate.",
            "",
            "## Estimation on the two primary designs",
            "",
            "Each of the 10,000 independent maps has equal weight. Error is the mean "
            "squared autocorrelation error at lags 1–24. Excess is one-step prediction "
            "MSE above the optimal 12-lag MSE, as a percentage of the optimum. Both "
            "favor smaller values. Missing counts use 540,000 attempted locations. "
            "The penalty column assigns unit error to every missing autocorrelation. "
            "The paired differences use common sites in each map.",
            "",
            "The first five differences use 99% intervals, which control the planned "
            "family of five comparisons at 5%. The other differences use descriptive "
            "95% intervals. Negative differences favor the adaptive model.",
            "",
        ]
    )
    rows = []
    for name in ALL:
        a = [p["estimation"][name] for p in panels[:2]]
        extra = name in EXTRA
        item = supplement["combined"][name] if extra else pooled[name]
        diff = item["paired_acf" if extra else "paired"]
        rows.append(
            [
                name,
                num(estimate(item, "acf")),
                "—" if name == "adaptive" else interval(diff, 99 if name in PRIMARY else 95),
                num(estimate(item, "penalized")),
                sum(p["missing"] for p in a),
                pct(estimate(item, "prediction"), 2),
                sum(p["prediction_missing"] for p in a),
            ]
        )
    table(
        out,
        [
            "Method",
            "Error",
            "Adaptive − method",
            "Penalty",
            "Missing ACF",
            "Excess",
            "Missing predictions",
        ],
        rows,
    )

    out.extend(
        [
            "## Dependence on the design",
            "",
            "Autocorrelation error. The last three columns use 1,000 new maps "
            "each and are descriptive. The homogeneous maps give all regions "
            "one common covariance.",
            "",
        ]
    )
    table(
        out,
        ["Method", "40 s", "28 s", "Event", "Slow", "Homogeneous"],
        [[name] + [num(estimate(p["estimation"][name], "acf")) for p in panels] for name in ALL],
    )
    out.extend(
        [
            "## Dependence on location",
            "",
            "Autocorrelation error by position, including both targets at each "
            "position. An island is a voxel with noise unlike its neighbors. "
            "Each design has 90,000 attempted targets per position and method. "
            "The [40 s](results/block40-accuracy.csv), [28 s](results/block28-accuracy.csv) "
            "and [additional](results/supplement-positions.csv) tables retain missing counts.",
            "",
        ]
    )
    by_position = {}
    for file in ("block40-accuracy", "block28-accuracy", "supplement-positions"):
        with (root / (file + ".csv")).open() as f:
            for r in csv.DictReader(f):
                if r.get("noise", "all") == "all":
                    by_position[r["task"], r["method"], r["position"]] = float(r["mse"])
    table(
        out,
        ["Method", "40 s interior", "Edge", "Island", "28 s interior", "Edge", "Island"],
        [
            [name]
            + [
                num(by_position[task, name, place])
                for task in MAIN
                for place in ("interior", "edge", "island")
            ]
            for name in ALL
        ],
    )


def inference(out, panels):
    out.extend(
        [
            "## Inference on the primary designs",
            "",
            "Each design has 27 cells, from nine noise laws and three "
            "positions. A pass requires both null and active targets, both "
            "coverage checks, delivery and a valid known-shape control. "
            "The last column adds the ten percentage point power requirement. "
            "The range spans the 54 conditional coverage estimates. Mean "
            "width is relative to known-shape GLS after standardization. "
            "Null and power use all attempts, including failed fits as no "
            "rejection. A high power value with excessive null rejection "
            "does not demonstrate useful sensitivity.",
            "",
        ]
    )
    for p in panels[:2]:
        out.extend(["### " + ("40" if p["task"] == "block40" else "28") + " second period", ""])
        rows = []
        for name in ("oracle",) + ALL + PRIOR:
            a = p["inference"][name]
            assert a["attempts"] == 270000
            lo, hi = a["range"]
            rows.append(
                [
                    name,
                    a["missing"],
                    pct(a["conditional"], 2),
                    pct(a["joint"], 2),
                    pct(lo) + "–" + pct(hi),
                    pct(a["rejection"], 2),
                    pct(a["power"]),
                    num(a["width"], 2),
                    a["cell_passes"],
                    a["coverage_and_power"],
                ]
            )
        table(
            out,
            [
                "Method",
                "Missing",
                "Coverage",
                "Joint",
                "Range",
                "Null",
                "Power",
                "Width ×",
                "Pass / 27",
                "With power",
            ],
            rows,
        )
    out.extend(
        [
            "### Sensitivity at approximately matched size",
            "",
            "A separate set of 2,000 calibration maps per design supplies "
            "the threshold for each method, law and position. The columns "
            "give the resulting rejection rates on new maps. The calculation "
            "uses knowledge of the true regime unavailable to an analyst. "
            "These rates serve only to interpret the power differences.",
            "",
        ]
    )
    table(
        out,
        ["Method", "40 s null", "40 s power", "28 s null", "28 s power"],
        [
            [name]
            + [
                pct(p["inference"][name][m], 2)
                for p in panels[:2]
                for m in ("matched_null", "matched_power")
            ]
            for name in ("oracle",) + ALL + PRIOR
        ],
    )
    out.extend(
        [
            "See every noise law, position and effect in the "
            "[40 s](results/block40-intervals.csv), [28 s](results/block28-intervals.csv) and "
            "[additional](results/supplement-intervals.csv) intervals. The "
            "[task-frequency experiment](PEAK_RESULTS.md) has a separate calibration bank.",
            "",
        ]
    )


def agreement(out, root, panels):
    """Where did the same procedures qualify on the same primary cells?"""
    cells = {}
    names = ALL + PRIOR
    for file in MAIN + ("supplement",):
        with (root / (file + "-intervals.csv")).open() as f:
            for r in csv.DictReader(f):
                task, m = r["task"], r["method"]
                if task not in MAIN or m not in names or (file == "supplement" and m not in EXTRA):
                    continue
                key = task, r["noise"], r["position"]
                pair = cells.setdefault(key, {}).setdefault(m, {})
                assert r["effect"] not in pair
                pair[r["effect"]] = r
    assert len(cells) == 54
    qualified = {m: set() for m in names}
    for key, data in cells.items():
        assert set(data) == set(names)
        for m, pair in data.items():
            assert set(pair) == {"null", "active"}
            coverage = all(r["endpoint_pass"] == r["oracle_pass"] == "1" for r in pair.values())
            power = float(pair["active"]["gap_hi"]) <= 0.10
            for r in pair.values():
                assert int(r["both_effects_pass"]) == coverage
                assert int(r["power_cost_pass"]) == power
            if coverage and power:
                qualified[m].add(key)
    for m in names:
        assert len(qualified[m]) == sum(p["inference"][m]["coverage_and_power"] for p in panels[:2])

    out.extend(
        [
            "## Where the procedures disagree",
            "",
            "Each row compares the same 54 combinations of design, noise and position. "
            "A pass includes delivery, coverage and power. These descriptive counts "
            "do not give a rule for choosing between methods in a new voxel.",
            "",
        ]
    )
    a = qualified["adaptive"]
    counts = []
    for m in names:
        if m == "adaptive":
            continue
        b = qualified[m]
        counts.append([m, len(a & b), len(a - b), len(b - a), len(cells.keys() - (a | b))])
    table(out, ["Other method", "Both pass", "Only adaptive", "Only other", "Neither"], counts)
    out.extend(
        [
            "### All conditions where the adaptive interval missed the requirements",
            "",
            "The adaptive columns give null rejection, active coverage and active "
            "interval width relative to known-shape GLS. The last column lists every "
            "estimated-noise procedure meeting all the requirements in that condition. "
            "An empty set means none did. The [criteria](PROTOCOL.md) apply to the "
            "uncertainty limits as well as the observed proportions.",
            "",
        ]
    )
    details = []
    for task, noise, position in sorted(cells.keys() - a):
        key = task, noise, position
        data = cells[key]["adaptive"]
        others = [m for m in names if key in qualified[m]]
        details.append(
            [
                task,
                noise,
                position,
                pct(float(data["null"]["reject"]), 2),
                pct(float(data["active"]["coverage"]), 2),
                num(float(data["active"]["width_ratio"]), 3),
                ", ".join(others) or "None",
            ]
        )
    table(out, ["Design", "Noise", "Location", "Null", "Coverage", "Width ×", "Passed"], details)
    out.extend(
        [
            "### Null rejection near the task frequency",
            "",
            "Each value is the fraction of 5,000 attempts excluding zero for the "
            "damped oscillation close to the block frequency. The true effect "
            "is zero. These simulations use a common design and heterogeneous "
            "images. The rates apply only to these fits and settings.",
            "",
        ]
    )
    rows = []
    for task in MAIN:
        for pos in ("interior", "edge", "island"):
            g = cells[task, "near_task", pos]
            rows.append(
                [task, pos]
                + [
                    pct(float(g[m]["null"]["reject"]), 2)
                    for m in PRIMARY + ("population", "envelope")
                ]
            )
    table(out, ["Design", "Location", *PRIMARY, "Population", "Envelope"], rows)


def sensitivity(out, root):
    """All methods must forecast every location to use raw mean differences."""

    def read_csv(file):
        with (root / file).open() as f:
            return list(csv.DictReader(f))

    people = {k: {} for k in (*SITES, "BART", "Motor")}
    for filename, key in (
        ("public.csv", "mean_loss"),
        ("supplement-public.csv", "loss"),
        ("bart.csv", "loss"),
    ):
        for row in read_csv(filename):
            method = row["method"]
            if method not in ALL:
                continue
            study = row.get("study", "BART")
            if filename == "bart.csv":
                assert row["attempts"] == row["common"] == row["available"]
            else:
                common = row["common"] if filename.startswith("supplement") else row["paired"]
                assert row["targets"] == row["predictions"] == common
            person = people[study].setdefault(row["subject"], {})
            score = float(row[key])
            if method in person:
                assert method == "adaptive" and abs(score - person[method]) < 1e-13
            person[method] = score
    motor = read(root, "motor")["methods"]
    # Only the five planned peers enter this sensitivity check. Missing
    # forecasts for any of them preclude differences of unpaired means.
    for name in PRIMARY:
        rec = motor[name]["loss"]
        assert rec["attempts"] == rec["delivered"] == rec["common"] == 5120
    for row in read_csv("motor.csv"):
        people["Motor"][row["index"]] = {k: float(row["loss_" + k]) for k in PRIMARY}
    assert list(map(len, people.values())) == [27, 27, 16, 10]
    people["BART, 14"] = {k: v for k, v in people["BART"].items() if k not in ("sub-07", "sub-08")}
    assert len(people["BART, 14"]) == 14

    out.extend(
        [
            "## Participant sensitivity",
            "",
            "An additional descriptive check compares the original adaptive "
            "model with each planned peer on the same complete locations. "
            "Ahead counts people for whom the adaptive model has smaller "
            "loss. The last column gives the range of the mean difference "
            "after omitting each person in turn. The 14-person BART rows "
            "also omit the two cases with a missing first attempt. "
            "The primary analysis keeps all participants.",
            "",
        ]
    )
    rows = []
    for site, cohort in people.items():
        for method in PRIMARY[1:]:
            delta = [p["adaptive"] - p[method] for p in cohort.values()]
            loo = [(sum(delta) - v) / (len(delta) - 1) for v in delta]
            ahead = sum(v < 0 for v in delta)
            rows.append(
                [
                    site,
                    method,
                    f"{ahead}/{len(delta)}",
                    num(statistics.mean(delta)),
                    num(statistics.median(delta)),
                    f"{num(min(loo))} to {num(max(loo))}",
                ]
            )
    table(out, ["Cohort", "Peer", "Ahead", "Mean difference", "Median", "Leave one out"], rows)


def participants(out, root, supplement):
    public = read(root, "public")
    out.extend(
        [
            "## Prediction at rest",
            "",
            "Fit one run and predict residual directions in a separate run. "
            "Loss is relative to a white shape, in nats per residual dimension. "
            "Smaller is better. Within each cohort, average over 27 people. "
            "Differences are paired on common locations and then by person. "
            "The first five differences use the planned 99% intervals, the "
            "rest use descriptive 95% intervals. Sham is the average rejection "
            "rate on run one for an arbitrary block regressor. Its true "
            "coefficient is unknown.",
            "",
        ]
    )
    for site, tr in zip(SITES, (1, 3)):
        out.extend([f"### {site} at TR {tr} s", ""])
        rows = []
        for name in ALL + PRIOR:
            rec = (supplement["public"][site] if name in EXTRA else public[site]["methods"])[name]
            total = rec.get("targets", rec.get("attempts"))
            has = "loss" in rec
            rows.append(
                [
                    name,
                    num(estimate(rec, "loss")) if has else "—",
                    interval(rec["paired"], 99 if name in PRIMARY else 95)
                    if has and name != "adaptive"
                    else "—",
                    rec["paired"]["n"] if has else "—",
                    rec["common"] if has else "—",
                    total - rec["predictions"] if has else "—",
                    total - rec["delivered"],
                    pct(estimate(rec, "sham"), 2),
                ]
            )
        table(
            out,
            [
                "Method",
                "Loss",
                "Adaptive − method",
                "Pairs",
                "Common sites",
                "Missing forecasts",
                "Missing tests",
                "Sham",
            ],
            rows,
        )
    out.extend(
        [
            "Methods reported only for sham inference do not supply a forecast "
            "in this experiment. Participant rows are in the [main](results/public.csv) "
            "and [supplementary](results/supplement-public.csv) tables.",
            "",
            "## Prediction during tasks",
            "",
            "These tests are exploratory. For [BART](BART.md) the first run predicts "
            "both later runs. The two test runs have equal weight within each of 16 "
            "participants. The [motor](SELECTION.md) test has ten people with "
            "repeat sessions. Differences use common locations and descriptive "
            "95% intervals over people. The comparison method for the motor task "
            "is the within-run selector.",
            "",
        ]
    )
    bart = read(root, "bart")
    motor = read(root, "motor")["methods"]
    rows = []
    for name in ALL + ("selected",):
        a = bart.get(name)
        b = motor[name]["loss"]
        rows.append(
            [
                name,
                num(estimate(a, "loss")) if a else "—",
                interval(a["candidate_minus_method"]) if a and name != "adaptive" else "—",
                a["attempts"] - a["available"] if a else "—",
                num(estimate(b, "mean")),
                interval(b["selected_minus_method"]) if name != "selected" else "—",
                b["mean"]["n"],
                b["attempts"] - b["delivered"],
            ]
        )
    table(
        out,
        [
            "Method",
            "BART loss",
            "Adaptive − method",
            "Missing",
            "Motor loss",
            "Selected − method",
            "People",
            "Missing",
        ],
        rows,
    )
    out.extend(
        [
            "[BART run scores](results/bart.csv) and [motor session scores](results/motor.csv) "
            "retain participant-level results. One Rust FAST-style fit reached the iteration "
            "limit, so that row has nine motor participants. The [diagnostic rerun](results/motor-fast-budget.json) "
            "does not replace the missing forecasts. No scan supplies the true activation or covariance.",
            "",
        ]
    )


def extensions(out, root):
    out.extend(
        [
            "## Changing only the neighbors",
            "",
            "These 1,000 paired [continuous AR(6) fields](CONTINUOUS.md) hold "
            "the observed series at all 54 targets fixed. They change the "
            "spatial arrangement of coefficients elsewhere. Change is permuted "
            "minus smooth autocorrelation error, with a paired 95% interval "
            "over maps. AR error is coefficient MSE for the implied six-lag "
            "linear predictor. Null is rejection among delivered tests.",
            "",
        ]
    )
    study = read(root, "continuous")["scores"]
    rows = []
    for name in ALL:

        def value(key, metric):
            return estimate(study[key][name][metric], "absolute")

        rows.append(
            [
                name,
                num(value("smooth", "acf")),
                num(value("permuted", "acf")),
                interval(study["permuted_minus_smooth"][name]["acf"]["absolute"]),
                num(value("smooth", "ar6")),
                num(value("permuted", "ar6")),
                pct(value("smooth", "null")),
                pct(value("permuted", "null")),
            ]
        )
    table(
        out,
        [
            "Method",
            "Smooth",
            "Permuted",
            "Change",
            "AR error smooth",
            "AR error permuted",
            "Null smooth",
            "Null permuted",
        ],
        rows,
    )
    out.extend(
        [
            "See [all continuous-field scores](results/continuous.json) for availability, "
            "common support, paired comparisons and prediction errors at orders six and twelve.",
            "",
            "## Choosing a model from the first run",
            "",
            "Each simulated setting has 500 fresh maps. The two continuous "
            "layouts are paired. The last row uses the first visit from ten "
            "motor participants. Choices use two within-run segments and "
            "precede fitting the complete run.",
            "",
        ]
    )
    choices = read(root, "selection")["panels"]
    choices["motor"] = read(root, "motor")
    rows, losses = [], []
    for panel in MAIN + TRANSFER + ("smooth", "permuted", "motor"):
        result = choices[panel]
        tally = Counter(result["decisions"])
        assert sum(tally.values()) == (10 if panel == "motor" else 500)
        rows.append([panel] + [tally[m] for m in POOL + ("failed",)])
        if panel == "motor":
            continue
        methods = result["methods"]
        m = methods["selected"]
        losses.append(
            [panel, num(estimate(m["acf"], "mean"))]
            + [num(estimate(methods[k]["acf"], "mean")) for k in POOL]
            + [
                interval(methods["adaptive"]["acf"]["selected_minus_method"]),
                pct(estimate(m["forecast"], "mean"), 2),
                pct(estimate(m["null"], "mean"), 2),
            ]
        )
    table(out, ["Setting", "Adaptive", "Local AR(6)", "No spatial prior", "Failed"], rows)
    out.extend(
        [
            "The next table gives autocorrelation error for the selected "
            "and fixed fits, the paired difference with a descriptive 95% "
            "interval, and the selector’s excess prediction MSE and nominal "
            "null rejection. These experiments do not qualify inference.",
            "",
        ]
    )
    table(
        out,
        [
            "Setting",
            "Selected",
            "Adaptive",
            "Local AR(6)",
            "No spatial prior",
            "Selected − adaptive",
            "Excess",
            "Null",
        ],
        losses,
    )
    out.extend(
        [
            "[All results](results/selection.json) include each comparator, missing "
            "values, paired contrasts and failure penalties. [Choices](results/selection-choices.csv) "
            "retain the validation losses in both directions.",
            "",
        ]
    )


def shared(out, root):
    out.extend(
        [
            "## Allowing a single common shape",
            "",
            "The [separate four-way comparison](SHARED.md) adds the option of "
            "learning one shape for the whole field. Each simulation row uses "
            "500 maps and reports mean autocorrelation error. The motor row "
            "uses ten people and reports angular loss. A negative paired "
            "difference favors four choices over three. The intervals are "
            "descriptive 95% intervals. The failed column counts assessments "
            "with incomplete support or a selection failure. Four-choice means and "
            "paired differences use delivered decisions. Penalty assigns unit "
            "autocorrelation error on each missing target in simulation.",
            "",
        ]
    )
    result = read(root, "shared-results")["panels"]
    rows = []
    for name in MAIN + TRANSFER + ("smooth", "permuted", "motor"):
        record = result[name]
        counts = Counter(record["decisions"])
        metric = "loss" if name == "motor" else "acf"
        scores = record["scores"][metric]
        assert sum(counts.values()) == (10 if name == "motor" else 500)
        estimate4 = interval(scores["mean"]) if scores["full_support"] else "—"
        diff = scores.get("four_minus_method", {}).get("selected")
        rows.append(
            [
                name,
                counts["shared-shape"],
                counts["failed"],
                num(estimate(record["scores"]["penalized"], "mean")) if name != "motor" else "—",
                estimate4,
                interval(diff) if diff else "—",
            ]
        )
    table(
        out,
        ["Setting", "Single shape chosen", "Failed", "Penalty", "Four choices", "Four minus three"],
        rows,
    )
    out.extend(
        [
            "[Choices](results/shared-choices.csv) retain both decisions. "
            "See the [scores](results/shared-results.json) for comparison to all "
            "fixed methods, null rejection and prediction error. This option "
            "has no effect on the Rust three-way selector.",
            "",
        ]
    )

    out.extend(
        [
            "### Matched locations after replay",
            "",
            "This additional analysis recomputes the [incomplete assessments](results/shared-support.csv). "
            "It uses the exact common locations in all four models, subject to "
            "the original 95% minimum. The [scores](results/shared-support.json) include "
            "all 500 maps in each setting and all ten people. The motor values are "
            "losses on a later visit. The simulation values are autocorrelation errors.",
            "",
        ]
    )
    diagnostic = read(root, "shared-support")["panels"]
    rows = []
    for name in MAIN + TRANSFER + ("smooth", "permuted", "motor"):
        record = diagnostic[name]
        m = "loss" if name == "motor" else "acf"
        scores = record["scores"][m]
        assert scores["mean"]["n"] == (10 if name == "motor" else 500)
        rows.append(
            [
                name,
                record["counts"].get("shared-shape", 0),
                num(estimate(scores, "mean")),
                interval(scores["four_minus_method"]["selected"]),
                interval(scores["four_minus_method"]["SPM-FAST"]),
            ]
        )
    table(
        out,
        [
            "Setting",
            "Single shape chosen",
            "Four choices",
            "Four minus three",
            "Four minus SPM FAST",
        ],
        rows,
    )


def replay(out, root):
    out.extend(
        [
            "## Replaying selection on previously seen cohorts",
            "",
            "After seeing the original results, we applied the same rule to run "
            "one of the resting and BART data. This is exploratory. Differences "
            "are selected minus fixed loss on the later run or runs. The intervals "
            "are descriptive 95% intervals over people. Exact agreement with the "
            "fixed method contributes a zero difference.",
            "",
        ]
    )
    report = read(root, "pooling-replay")["cohorts"]
    rows = []
    for site in SITES + ("ds000001",):
        item = report[site]
        d = Counter(item["decisions"])
        delta = item["selected_minus_method"]
        rows.append(
            [site]
            + [d[m] for m in POOL + ("failed",)]
            + [interval(delta[m]) for m in ("adaptive", "AFNI")]
        )
    table(
        out,
        [
            "Cohort",
            "Adaptive",
            "Local AR(6)",
            "No spatial prior",
            "Failed",
            "Selected − adaptive",
            "Selected − AFNI",
        ],
        rows,
    )
    out.extend(
        [
            "The [first-run decisions](results/pooling-replay-choices.json) are "
            "separate from the [joined participant scores](results/pooling-replay.csv). "
            "See the [full comparisons](results/pooling-replay.json) for all 17 fits.",
            "",
        ]
    )


def cost(out, root):
    out.extend(
        [
            "## Matched 50,000-voxel workload",
            "",
            "One 128-frame synthetic image, eight columns, one effect, standard "
            "error, degrees of freedom and 24 correlations per voxel. Medians "
            "of three runs in randomized order. One worker, single-threaded "
            "BLAS and OpenMP. Times in seconds and maximum resident sizes in MiB. "
            "The delivery column gives the minimum complete row count and change "
            "is the maximum absolute change from the first run.",
            "",
        ]
    )
    observations = read(root, "cost")["measurements"]
    rows = []
    for name in PRIMARY + ("local-AR6", "FAST-Rust"):
        sample = [r for r in observations if r["method"] == name]
        assert len(sample) == 3
        keys = ("elapsed_s", "child_cpu_s", "driver_cpu_s", "child_rss_mib", "driver_rss_mib")
        med = [statistics.median(r[k] for r in sample) for k in keys]
        rows.append(
            [name]
            + [num(m, 2 if i < 3 else 0) for i, m in enumerate(med)]
            + [min(r["delivered"] for r in sample), f'{max(r["max_change"] for r in sample):.2g}']
        )
    table(
        out,
        [
            "Method",
            "Elapsed",
            "Child CPU",
            "Driver CPU",
            "Child RSS",
            "Driver RSS",
            "Delivered",
            "Change",
        ],
        rows,
    )
    out.extend(
        [
            "[Receipts](results/cost.json) include each repetition and machine load. "
            "Elapsed time starts after loading inputs into Python and includes "
            "provider startup and data exchange. Child CPU sums child processes. "
            "Child RSS measures the largest child high-water mark. Driver RSS "
            "includes the Python process, imports and inputs. Peaks can occur "
            "at different times. The runner prepares geometry even for methods "
            "that do not use neighborhoods. File formats, full image processing "
            "and host load differ. Use these figures for planning, with no "
            "claim of equal I/O costs or process-tree peak memory.",
            "",
        ]
    )


def build(root):
    panels = [read(root, task) for task in MAIN + TRANSFER]
    supplement = read(root, "supplement-results")
    for p in panels:
        for metric in ("inference", "estimation"):
            extra = supplement[p["task"]][metric]
            for name in EXTRA:
                p[metric][name] = extra[name]
    out = []
    overview(out, root, panels, supplement)
    inference(out, panels)
    agreement(out, root, panels)
    participants(out, root, supplement)
    sensitivity(out, root)
    extensions(out, root)
    shared(out, root)
    replay(out, root)
    cost(out, root)
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.write_text(build(args.results))
