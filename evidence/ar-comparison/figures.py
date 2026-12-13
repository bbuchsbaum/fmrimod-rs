"""Draw accessible SVG figures from the same tables as the reports."""
import argparse
import csv
from html import escape
from math import ceil, floor, log10
from pathlib import Path

from tables import MAIN, PRIMARY, SITES, read

INK = "#122b41"
SLATE = "#455c70"
SEA = "#00685e"
RUST = "#96381e"
BLUE = "#275887"
NOISE = {
    "white": "White",
    "moderate": "AR(1), 0.40",
    "arma": "ARMA(1,1)",
    "persistent": "AR(1), 0.90",
    "mixed_drift": "Mixed drift",
    "breathing": "Breathing",
    "near_task": "Near task",
    "order_six": "AR(6)",
    "pink": "Pink",
}
PLACES = ("interior", "edge", "island")


class Plot:
    def __init__(self, height, title, description):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" '
            f'viewBox="0 0 1080 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(description)}</desc>',
            f'<rect width="1080" height="{height}" fill="#ffffff"/>',
            '<g font-family="Arial,Helvetica,sans-serif">',
        ]
        self.text(30, 42, title, 28, 700)

    def text(self, x, y, content, size=17, weight=400, color=INK, anchor="start"):
        self.items.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{color}" font-weight="{weight}">{escape(str(content))}</text>'
        )

    def rect(self, x, y, w, h, color, radius=0):
        self.items.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w}" height="{h}" ' f'rx="{radius}" fill="{color}"/>'
        )

    def line(self, x, y, x2, y2, color, w=1):
        self.items.append(
            f'<line x1="{x:.2f}" y1="{y}" x2="{x2:.2f}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{w}"/>'
        )

    def save(self, target):
        target.write_text("\n".join(self.items + ["</g>", "</svg>", ""]))


def coverage(root, target):
    title = "When do the adaptive model’s 95% intervals hold up?"
    p = Plot(
        774,
        title,
        "Conditional coverage for null and active targets. See the interval tables "
        "for Wilson limits, delivery and paired power comparisons for each of 54 cells.",
    )
    p.text(
        30,
        75,
        "Each box gives coverage in percent for null / active targets. Each value uses 5,000 independent maps.",
        18,
        color=SLATE,
    )
    p.text(30, 152, "Noise", 17, 700)
    x0, dx = 190, 139
    for i, (key, heading) in enumerate(zip(MAIN, ("40 s period, TR 2 s", "28 s period, TR 1 s"))):
        with (root / f"{key}-intervals.csv").open() as f:
            cells = {
                (r["noise"], r["position"], r["effect"]): r
                for r in csv.DictReader(f)
                if r["method"] == "adaptive"
            }
        assert len(cells) == 54
        start = x0 + i * 437
        p.text(start + 205, 116, heading, 20, 700, anchor="middle")
        p.line(start, 128, start + 411, 128, "#b9c9d2")
        for j, (place, label) in enumerate(zip(PLACES, ("Interior", "Edge", "Island"))):
            x = start + j * dx
            p.text(x + 66, 152, label, 17, 700, anchor="middle")
            for row, (noise, name) in enumerate(NOISE.items()):
                y = 166 + row * 52
                if i == j == 0:
                    p.text(30, y + 28, name, 18, 700 if noise == "near_task" else 400)
                a, b = (cells[noise, place, k] for k in ("null", "active"))
                assert a["both_effects_pass"] == b["both_effects_pass"]
                assert int(a["attempts"]) == int(b["attempts"]) == 5000
                if int(b["both_effects_pass"]) == 0:
                    bg, fg, tag = "#fce1d6", RUST, "!"
                elif int(b["power_cost_pass"]) == 0:
                    bg, fg, tag = "#deebfa", BLUE, "*"
                else:
                    bg, fg, tag = "#def1eb", SEA, ""
                label = " / ".join(f'{100 * float(s["coverage"]):.1f}' for s in (a, b))
                p.rect(x, y, 133, 46, bg, 5)
                p.text(x + 66, y + 29, label + tag, 17, 700, fg, "middle")
    for x, (bg, fg, text) in zip(
        [30, 261, 638],
        [
            ("#def1eb", SEA, "Both criteria met"),
            ("#fce1d6", RUST, "!   Coverage or delivery missed"),
            ("#deebfa", BLUE, "*   Coverage met, power missed"),
        ],
    ):
        p.rect(x, 653, 20, 20, bg, 3)
        p.text(x + 29, 669, text, 17, 700, fg)
    p.text(
        30,
        709,
        "Coverage requires both 95% Wilson intervals inside 93–97% and a failure upper limit of at most 1%.",
        17,
        color=SLATE,
    )
    p.text(
        30,
        738,
        "Power requires the upper 95% limit on loss versus known covariance to be at most 10 percentage points.",
        17,
        color=SLATE,
    )
    p.save(target)


def scale(data):
    ends = [1000 * r[k] for r in data for k in ("lo99", "hi99")]
    lo, hi = min(0, *ends), max(0, *ends)
    unit = 10 ** floor(log10(hi - lo))
    step = next(f * unit for f in (0.2, 0.25, 0.5, 1, 2, 2.5, 5) if f * unit >= (hi - lo) / 4.2)
    ticks = [j * step for j in range(floor(lo / step), ceil(hi / step) + 1)]
    return ticks


def comparisons(root, target):
    title = "How well does the adaptive model estimate noise?"
    p = Plot(
        588,
        title,
        "Paired differences from each of five prespecified methods. Negative means "
        "less error with the adaptive model. Values and 99% intervals appear in the detailed tables.",
    )
    p.text(
        30,
        76,
        "Adaptive minus each comparator, with paired 99% intervals. Negative values favor the adaptive model.",
        18,
        color=SLATE,
    )
    sim, rest = read(root, "primary"), read(root, "public")
    panels = [
        ("Simulated maps", "ACF error × 1,000", sim, 10000),
        ("Rest, TR 1 s", "Log loss × 1,000", rest[SITES[0]], 27),
        ("Rest, TR 3 s", "Log loss × 1,000", rest[SITES[1]], 27),
    ]
    y0 = 213
    for j, name in enumerate(PRIMARY[1:]):
        y = y0 + 56 * j
        if j % 2 == 0:
            p.rect(20, y - 26, 1040, 52, "#f1f5f8", 4)
        p.text(32, y + 6, name, 18, 700)
    for i, (heading, subtitle, report, n) in enumerate(panels):
        x = 154 + 305 * i
        data = [report["methods"][m]["paired"] for m in PRIMARY[1:]]
        assert all(rec["n"] == n for rec in data)
        ticks = scale(data)

        def pos(t):
            return x + 14 + 242 * (t - ticks[0]) / (ticks[-1] - ticks[0])

        p.text(x + 135, 122, heading, 20, 700, anchor="middle")
        p.text(x + 135, 149, subtitle, 16, color=SLATE, anchor="middle")
        for tick in ticks:
            col = "#61788b" if tick == 0 else "#d5dfe7"
            label = f"{tick:g}".replace("-", "−")
            p.text(pos(tick), 177, label, 15, color=SLATE, anchor="middle")
            p.line(pos(tick), 187, pos(tick), 463, col, 1.6 if tick == 0 else 1)
        for j, rec in enumerate(data):
            lo, mid, hi = (pos(rec[k] * 1000) for k in ("lo99", "estimate", "hi99"))
            color = SEA if rec["hi99"] < 0 else (RUST if rec["lo99"] > 0 else BLUE)
            y = y0 + 56 * j
            p.line(lo, y, hi, y, color, 3)
            for xi in (lo, hi):
                p.line(xi, y - 7, xi, y + 7, color, 2)
            p.items.append(f'<circle cx="{mid:.2f}" cy="{y}" r="5.5" fill="{color}"/>')
    p.text(
        30,
        507,
        "Simulation measures squared autocorrelation error at lags 1–24 over 10,000 independent maps.",
        17,
        color=SLATE,
    )
    p.text(
        30,
        534,
        "Each resting cohort measures residual-direction loss in another run for 27 people. The axes differ.",
        17,
        color=SLATE,
    )
    p.text(
        30,
        561,
        "Intervals adjust for the five comparisons in each panel. A dot can cover a very narrow interval.",
        17,
        color=SLATE,
    )
    p.save(target)


def borrowing(root, target):
    study = read(root, "continuous")["scores"]
    methods = [
        ("local-AR6", "Local AR(6)"),
        ("adaptive", "Adaptive spectrum"),
        ("nonspatial", "No spatial prior"),
        ("voxel-AR6", "Voxelwise AR(6)"),
        ("REML", "Rust REML"),
        ("AFNI", "AFNI"),
        ("FILM", "FILM"),
        ("SPM-AR", "SPM AR"),
        ("SPM-FAST", "SPM FAST"),
        ("Nilearn-AR6", "Nilearn AR(6)"),
        ("smoothed-YW6", "Smoothed Yule–Walker"),
    ]
    values = []
    for m, label in methods:
        a, b, c = [
            study[s][m]["acf"]["absolute"] for s in ("smooth", "permuted", "permuted_minus_smooth")
        ]
        assert a["n"] == b["n"] == c["n"] == 1000
        values.append((label, a, b, c))

    title = "How much do neighboring voxels matter?"
    p = Plot(
        858,
        title,
        "Errors in two versions of each simulated field. The target data are identical. "
        "The other voxels have smoothly varying or randomly permuted AR coefficients. "
        "The continuous field table lists all methods and paired intervals.",
    )
    p.text(
        30,
        77,
        "Each pair keeps 54 target time series fixed and changes the arrangement of noise in the rest of the image.",
        18,
        color=SLATE,
    )
    p.text(
        30,
        106,
        "Smaller autocorrelation error is better. Each average uses 1,000 independent pairs.",
        18,
        color=SLATE,
    )
    p.text(30, 171, "Method", 17, 700)
    p.text(496, 148, "Mean squared error at lags 1–24", 17, 700, anchor="middle")
    p.text(837, 171, "Smooth", 17, 700, SEA, "end")
    p.text(942, 171, "Permuted", 17, 700, RUST, "end")
    p.text(1046, 171, "Change", 17, 700, INK, "end")
    peak = max(item["hi95"] for _, a, b, _ in values for item in (a, b))
    factor = 10 ** floor(log10(peak / 5))
    step = next(v * factor for v in (1, 2, 2.5, 4, 5, 8, 10) if 5 * v * factor >= peak)
    left = 262
    width = 471

    def coord(x):
        return left + width * x / (5 * step)

    for i in range(len(values)):
        if i % 2 == 0:
            p.rect(24, 192 + 50 * i, 1030, 49, "#f1f5f8", 4)
    for i in range(6):
        x = coord(i * step)
        p.line(x, 189, x, 743, "#cfdae2")
        p.text(x, 177, f"{i*step:.3f}", 15, 400, SLATE, "middle")
    for i, (label, smooth, perm, change) in enumerate(values):
        y = 216 + 50 * i
        a, b = smooth["estimate"], perm["estimate"]
        p.text(30, y + 6, label, 17, 700 if i < 3 else 400)
        p.line(coord(a), y - 6, coord(b), y + 6, SLATE, 2)
        for v, d, color in [(smooth, -6, SEA), (perm, 6, RUST)]:
            x = coord(v["estimate"])
            p.line(coord(v["lo95"]), y + d, coord(v["hi95"]), y + d, color, 3)
            if d < 0:
                p.items.append(f'<circle cx="{x:.2f}" cy="{y+d}" r="5.5" fill="{color}"/>')
            else:
                p.rect(x - 5, y + d - 5, 10, 10, color)
        p.text(837, y + 6, f"{a:.5f}", 17, 700, SEA, "end")
        p.text(942, y + 6, f"{b:.5f}", 17, 700, RUST, "end")
        delta = change["estimate"]
        signed = f"{delta:+.5f}".replace("-", "−") if abs(delta) >= 0.000005 else "0.00000"
        p.text(1046, y + 6, signed, 17, 400, INK, "end")
    p.items.append(f'<circle cx="36" cy="777" r="6" fill="{SEA}"/>')
    p.text(54, 783, "Smooth coefficients", 17, 700, SEA)
    p.rect(253, 771, 12, 12, RUST)
    p.text(279, 783, "Permuted coefficients", 17, 700, RUST)
    p.text(512, 783, "Change is permuted minus smooth.", 17, 400)
    p.text(
        30,
        825,
        "Lines through the symbols give 95% intervals. Some are narrower than the symbols. See the tables for all 17 fits.",
        17,
        400,
        SLATE,
    )
    p.save(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    coverage(args.results, args.output / "coverage.svg")
    comparisons(args.results, args.output / "comparisons.svg")
    borrowing(args.results, args.output / "borrowing.svg")
