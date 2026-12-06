from io import BytesIO
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .schemas import write_frozen


def plot_comparison(root: Path, comparison: dict) -> str:
    methods = ("direct", "exhaustive", "pairwise")
    names = ("A · Direct", "B · Exhaustive", "C · Pairwise")
    colors = ("#005F85", "#D17A00", "#7556A6")
    reports = [comparison["results"][name] for name in methods]
    scores = [report["common_completed"] for report in reports]
    n = comparison["paired_controls"]

    def percent(value):
        return 100 * value if value is not None else float("nan")

    figure = Figure(figsize=(12.8, 4.4), layout="constrained")
    FigureCanvasAgg(figure)
    agreement, cardinality, tradeoff = figure.subplots(1, 3)
    figure.suptitle(f"SL3 architecture comparison · {n} paired development controls", fontsize=15)

    width = 0.24
    for index, (name, color, score) in enumerate(zip(names, colors, scores, strict=True)):
        values = [percent(score["agreement"][key]) for key in ("precision", "recall", "micro_f1")]
        agreement.bar([x + (index - 1) * width for x in range(3)], values, width=width, label=name, color=color)
    agreement.set_xticks(range(3), ["Precision", "Recall", "Micro-F1"])
    agreement.set_ylim(0, 100)
    agreement.set_ylabel("Reference agreement (%)")
    agreement.legend(frameon=False, fontsize=8)

    for index, (name, color, score) in enumerate(zip(names, colors, scores, strict=True)):
        value = score["predicted_mean_labels"]
        if value is not None:
            cardinality.barh(index, value, color=color, height=0.58)
    cardinality.set_yticks(range(3), names)
    cardinality.invert_yaxis()
    cardinality.set_xlabel("Mean predicted labels per control")
    reference = scores[0]["reference_mean_labels"]
    if reference is not None:
        cardinality.axvline(reference, color="#313940", linestyle="--", label=f"Workbook · {reference:.1f}")
        cardinality.legend(loc="lower right", frameon=False, fontsize=8)

    for report, score, color, name in zip(reports, scores, colors, names, strict=True):
        cost = report["estimated_cost_usd"]
        f1 = score["agreement"]["micro_f1"]
        if cost is not None and f1 is not None:
            tradeoff.scatter(float(cost), percent(f1), s=85, color=color, label=name)
    tradeoff.set_xlabel("Estimated inference cost (USD)")
    tradeoff.set_ylabel("Micro-F1 (%)")
    tradeoff.set_ylim(0, 100)
    if tradeoff.collections:
        tradeoff.legend(frameon=False, fontsize=8)

    for axis in (agreement, cardinality, tradeoff):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x" if axis is cardinality else "y", color="#E0E5E9", linewidth=0.7)
        axis.set_axisbelow(True)

    out = Path(comparison["report"]).with_suffix(".png")
    buf = BytesIO()
    figure.savefig(buf, dpi=175, format="png")
    write_frozen(root / out, buf.getvalue())
    return str(out)
