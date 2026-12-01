"""Export completed epochs from native training logs, or redraw the published CSV.

Run from the repository root with Python 3.10+ and matplotlib:
    python results/export_validation.py --runs runs
    python results/export_validation.py
"""

import argparse
import csv
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent
FIELDS = [
    "checkpoint", "full_epoch", "cumulative_targets", "validation_targets",
    "val_nll", "val_ppl",
]


def extract(runs):
    def load(relative):
        return json.loads((runs / relative).read_text(encoding="utf-8"))

    reference = load("pretrained/summary.json")
    pilot = load("dynamic/summary.json")
    run = load("dynamic_full/run.json")
    pilot_targets = run["pilot_tokens"]
    if pilot["tokens"] != pilot_targets:
        raise ValueError("Inconsistent pilot length")

    def row(checkpoint, epoch, targets, observation):
        count = observation["eval_tokens"]
        loss, ppl = observation["val_nll"], observation["val_ppl"]
        if count != reference["eval_tokens"] or not math.isclose(math.exp(loss), ppl):
            raise ValueError("Inconsistent validation metrics")
        return dict(zip(FIELDS, (checkpoint, epoch, targets, count, loss, ppl)))

    rows = [row("official_pretrained", "", "", reference), row("pilot_end", 0, pilot_targets, pilot)]
    epoch_rows = []
    completed = 0
    with (runs / "dynamic_full/metrics.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break  # The running trainer may still be appending this row.
            obs = json.loads(line)
            event = obs["event"]
            if event == "pilot_eval" and not math.isclose(obs["val_nll"], pilot["val_nll"], abs_tol=1e-6):
                raise ValueError("Full run does not agree with pilot checkpoint evaluation")
            if event not in ("eval", "epoch_eval"):
                continue
            epoch = obs["epoch"]
            if epoch != completed + 1:
                raise ValueError("Nonsequential full-run epochs")
            targets = obs["tokens"]
            epoch_rows.append(row(event, epoch, pilot_targets + targets, obs))
            if event == "epoch_eval":
                if targets != epoch * run["targets_per_epoch"]:
                    raise ValueError("Unexpected epoch-end target count")
                rows.extend(epoch_rows)
                epoch_rows.clear()
                completed = epoch
    if completed == 0:
        raise ValueError("No completed full-corpus epoch in the log")
    return rows


def draw(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    reference = float(rows[0]["val_nll"])
    dynamic = rows[1:]
    x = [int(row["cumulative_targets"]) / 1e6 for row in dynamic]
    y = [float(row["val_nll"]) for row in dynamic]
    end = dynamic[-1]
    color = "#086d78"
    gray = "#535b68"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "svg.fonttype": "path", "svg.hashsalt": "tiny-stories-validation"})
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    fig.subplots_adjust(left=.104, right=.956, top=.79, bottom=.23)
    fig.text(.104, .935, "TinyStories validation loss", size=17, weight="bold", color="#202838")
    fig.text(.104, .863, f"Dynamic channel mixer  ·  {int(rows[0]['validation_targets']):,} fixed validation targets",
             size=10.5, color=gray)

    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e5e9", linewidth=.65)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#abb4bf")
    ax.tick_params(axis="both", length=0, pad=6, colors=gray)
    ax.axhline(reference, color=gray, ls=(0, (5, 4)), lw=1.4)
    ax.plot(x, y, color=color, lw=1.7, marker=".", markersize=4)
    ax.scatter([x[0], x[-1]], [y[0], y[-1]], s=30, color=color, zorder=3)
    ax.annotate(f"Pilot  {y[0]:.3f}", (x[0], y[0]), xytext=(10, -2),
                textcoords="offset points", color=color, ha="left", va="center")
    ax.annotate(f"Epoch {end['full_epoch']}  {y[-1]:.3f}", (x[-1], y[-1]), xytext=(0, 12),
                textcoords="offset points", color=color, ha="right", va="bottom")
    ax.annotate(f"Official pretrained  {reference:.3f}", xy=(.015, reference),
                xycoords=("axes fraction", "data"), xytext=(0, -4),
                textcoords="offset points", color=gray, va="top", ha="left")
    span = max(y + [reference]) - min(y + [reference])
    ax.set(xlim=(0, x[-1] * 1.035),
           ylim=(min(y + [reference]) - span * .15, max(y + [reference]) + span * .07),
           xlabel="Cumulative training targets (millions)", ylabel="NLL (nats per target)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.labelpad = 9
    ax.yaxis.labelpad = 8
    fig.text(.104, .041, f"Exposure includes the {x[0]:g}M-target pilot. The dashed line shows released TinyStories-28M weights.",
             color=gray, size=9)
    fig.savefig(OUT / "validation.svg", metadata={"Date": None, "Creator": "Drop the FFN"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Extract all completed full epochs from this runs directory")
    args = parser.parse_args()
    table = OUT / "validation.csv"
    if args.runs:
        rows = extract(args.runs)
        with table.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with table.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    draw(rows)


if __name__ == "__main__":
    main()
