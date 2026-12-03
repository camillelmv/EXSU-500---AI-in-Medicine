"""Create aggregate calibration curves from saved held-out predictions.

The input CSV contains participant-level predictions and is intentionally
ignored by Git. This script saves only binned aggregate summaries and an SVG.
"""
import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_PREDICTIONS = PROJECT_DIR / "processed" / "model_results" / "test_predictions.csv"
OUTPUT_DIR = PROJECT_DIR / "processed" / "model_results"
OUTCOMES = {
    "sunburn_binary": {
        "title": "Any sunburn",
        "maximum": 1.0,
        "scale_note": "0–100% scale",
    },
    "skin_cancer": {
        "title": "Self-reported skin-cancer history",
        "maximum": 0.15,
        "scale_note": "zoomed to 0–15% because the outcome is rare",
    },
}
MODELS = {
    "logistic_regression": {"label": "Logistic regression", "color": "#2878B5"},
    "random_forest_classifier": {
        "label": "Tuned random forest",
        "color": "#E4572E",
    },
}
N_BINS = 5
Z_95 = 1.959963984540054


def wilson_interval(successes, total):
    """Return a two-sided 95% Wilson interval for a binomial proportion."""
    if total == 0:
        return float("nan"), float("nan")
    proportion = successes / total
    z2 = Z_95**2
    denominator = 1 + z2 / total
    center = (proportion + z2 / (2 * total)) / denominator
    half_width = (
        Z_95
        * ((proportion * (1 - proportion) / total + z2 / (4 * total**2)) ** 0.5)
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def read_binary_predictions(path):
    groups = {(outcome, model): [] for outcome in OUTCOMES for model in MODELS}
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"outcome", "model", "actual", "predicted_probability"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"Prediction file is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            key = (row["outcome"], row["model"])
            if key not in groups:
                continue
            try:
                actual = int(float(row["actual"]))
                probability = float(row["predicted_probability"])
            except (TypeError, ValueError):
                continue
            if actual not in (0, 1) or not 0 <= probability <= 1:
                continue
            groups[key].append((probability, actual))

    empty = [f"{outcome}/{model}" for (outcome, model), rows in groups.items() if not rows]
    if empty:
        raise SystemExit(
            "No held-out binary predictions found for: " + ", ".join(empty)
        )
    return groups


def make_bins(groups):
    summary = []
    for (outcome, model), rows in groups.items():
        rows = sorted(rows, key=lambda item: item[0])
        for index in range(N_BINS):
            start = index * len(rows) // N_BINS
            end = (index + 1) * len(rows) // N_BINS
            selected = rows[start:end]
            n = len(selected)
            positives = sum(actual for _, actual in selected)
            low, high = wilson_interval(positives, n)
            summary.append(
                {
                    "outcome": outcome,
                    "model": model,
                    "bin": index + 1,
                    "n": n,
                    "positive_count": positives,
                    "mean_predicted_probability": sum(p for p, _ in selected) / n,
                    "observed_fraction": positives / n,
                    "observed_fraction_ci95_low": low,
                    "observed_fraction_ci95_high": high,
                }
            )
    return summary


def write_binned_csv(rows, path):
    fields = [
        "outcome", "model", "bin", "n", "positive_count",
        "mean_predicted_probability", "observed_fraction",
        "observed_fraction_ci95_low", "observed_fraction_ci95_high",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def svg_text(x, y, value, size=14, anchor="middle", weight="normal", color="#202124"):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-family="Arial, Helvetica, sans-serif" font-size="{size}" '
        f'font-weight="{weight}" fill="{color}">{escape(str(value))}</text>'
    )


def render_svg(rows, path):
    width, height = 1280, 740
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        svg_text(width / 2, 38, "Calibration of binary outcome models", 25, weight="bold"),
        svg_text(
            width / 2,
            67,
            "Held-out test split · five equal-frequency bins · vertical bars are 95% Wilson intervals",
            15,
            color="#444444",
        ),
    ]

    panel_xs = [45, 665]
    panel_width = 570
    plot_top, plot_bottom = 166, 590
    plot_height = plot_bottom - plot_top
    plot_width = 455

    for panel_index, (outcome, info) in enumerate(OUTCOMES.items()):
        panel_x = panel_xs[panel_index]
        plot_left = panel_x + 82
        plot_right = plot_left + plot_width
        maximum = info["maximum"]
        title = f"{chr(65 + panel_index)}. {info['title']}"
        parts.append(svg_text(panel_x + panel_width / 2, 112, title, 18, weight="bold"))
        parts.append(svg_text(panel_x + panel_width / 2, 136, info["scale_note"], 13, color="#555555"))

        for step in range(5):
            fraction = step / 4
            x = plot_left + fraction * plot_width
            y = plot_bottom - fraction * plot_height
            label = f"{fraction * maximum:.2f}" if maximum < 1 else f"{fraction:.2f}"
            parts.append(f'<line x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" y2="{plot_bottom}" stroke="#e6e6e6"/>')
            parts.append(f'<line x1="{plot_left}" y1="{y:.1f}" x2="{plot_right}" y2="{y:.1f}" stroke="#e6e6e6"/>')
            parts.append(svg_text(x, plot_bottom + 22, label, 12))
            parts.append(svg_text(plot_left - 12, y + 4, label, 12, anchor="end"))

        parts.append(
            f'<line x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_top}" '
            'stroke="#444444" stroke-dasharray="7 6" stroke-width="1.6"/>'
        )
        parts.append(f'<line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_bottom}" stroke="#222222" stroke-width="1.5"/>')
        parts.append(f'<line x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_bottom}" stroke="#222222" stroke-width="1.5"/>')
        parts.append(svg_text(plot_left + plot_width / 2, 636, "Mean predicted probability", 14))
        parts.append(
            f'<text transform="translate({panel_x + 22} {plot_top + plot_height / 2}) rotate(-90)" '
            'text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="14" fill="#202124">'
            'Observed fraction of positive responses</text>'
        )

        for model_index, (model, model_info) in enumerate(MODELS.items()):
            legend_x = panel_x + 150 + model_index * 205
            parts.append(f'<line x1="{legend_x}" y1="153" x2="{legend_x + 24}" y2="153" stroke="{model_info["color"]}" stroke-width="2.5"/>')
            parts.append(f'<circle cx="{legend_x + 12}" cy="153" r="4.5" fill="{model_info["color"]}"/>')
            parts.append(svg_text(legend_x + 31, 158, model_info["label"], 12, anchor="start"))

            curve = [
                row for row in rows
                if row["outcome"] == outcome and row["model"] == model
            ]
            curve.sort(key=lambda row: row["bin"])
            coordinates = []
            for point in curve:
                px = plot_left + (point["mean_predicted_probability"] / maximum) * plot_width
                clipped_observed = min(maximum, point["observed_fraction"])
                py = plot_bottom - (clipped_observed / maximum) * plot_height
                low = min(maximum, point["observed_fraction_ci95_low"])
                high = min(maximum, point["observed_fraction_ci95_high"])
                py_low = plot_bottom - (low / maximum) * plot_height
                py_high = plot_bottom - (high / maximum) * plot_height
                coordinates.append((px, py))
                color = model_info["color"]
                parts.append(f'<line x1="{px:.1f}" y1="{py_high:.1f}" x2="{px:.1f}" y2="{py_low:.1f}" stroke="{color}" stroke-width="1.8"/>')
                parts.append(f'<line x1="{px - 4:.1f}" y1="{py_high:.1f}" x2="{px + 4:.1f}" y2="{py_high:.1f}" stroke="{color}" stroke-width="1.6"/>')
                parts.append(f'<line x1="{px - 4:.1f}" y1="{py_low:.1f}" x2="{px + 4:.1f}" y2="{py_low:.1f}" stroke="{color}" stroke-width="1.6"/>')
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{color}" stroke="white" stroke-width="1.4"/>')
            polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y in coordinates)
            parts.append(f'<polyline points="{polyline}" fill="none" stroke="{model_info["color"]}" stroke-width="2.4"/>')

    parts.append(
        svg_text(
            width / 2,
            694,
            "Unweighted NHANES sample estimates; the rare cancer outcome has wide uncertainty. "
            "This plot assesses probabilities and does not recalibrate or validate clinical use.",
            13,
            color="#444444",
        )
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS,
        help="Path to the participant-level held-out predictions CSV (ignored by Git).",
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    if not args.predictions.is_file():
        raise SystemExit(
            f"Predictions file not found: {args.predictions}. Run train_models.py first."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    groups = read_binary_predictions(args.predictions)
    bins = make_bins(groups)
    bins_path = args.output_dir / "calibration_curve_bins.csv"
    figure_path = args.output_dir / "calibration_curves.svg"
    write_binned_csv(bins, bins_path)
    render_svg(bins, figure_path)
    print(f"Saved aggregate calibration bins to: {bins_path}")
    print(f"Saved calibration figure to: {figure_path}")
    print("The participant-level predictions were read but not copied or saved by this script.")


if __name__ == "__main__":
    main()
