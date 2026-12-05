"""Build the W&B report: the text of docs/experiment-report.md plus live panels.

Needs one extra package that training does not use:
    pip install wandb-workspaces

    python experiments/build_report.py                     # offline check, saves nothing
    python experiments/build_report.py --save              # create a new report
    python experiments/build_report.py --save --id <id>    # update an existing report
"""

import argparse
import re

import wandb
import wandb_workspaces.reports.v2 as wr

PROJECT = "multilingual-acceptability"
REPORT = "docs/experiment-report.md"
ENTITY = wandb.Api().default_entity

# Bar charts take the plain key. Scatter and parallel-coordinates charts need to
# know that the value lives in the run summary.
BEST_KEY = "best_val/f1_macro"
BEST_SUMMARY = wr.SummaryMetric(BEST_KEY)


def runset(group, groupby=()):
    return wr.Runset(entity=ENTITY, project=PROJECT, name=group, filters=f"Group = '{group}'",
                     groupby=[f"config.{key}" for key in groupby])


def at(i, w=12, h=8):
    """Two panels per row of the 24-column grid."""
    return wr.Layout(x=(i % 2) * 12, y=(i // 2) * h, w=w, h=h)


def curve(i, title, *metrics, h=8):
    return wr.LinePlot(title=title, x="epoch", y=list(metrics), groupby_aggfunc="mean",
                       groupby_rangefunc="stddev", max_runs_to_show=20, layout=at(i, h=h))


def best_bar(i, h=8):
    return wr.BarPlot(title="best validation macro F1 (mean ± std over seeds)", metrics=[BEST_KEY],
                      groupby_aggfunc="mean", groupby_rangefunc="stddev", orientation="h",
                      max_runs_to_show=20, max_bars_to_show=20, layout=at(i, h=h))


def parallel(title, *config_keys):
    columns = [wr.ParallelCoordinatesPlotColumn(metric=wr.Config(key)) for key in config_keys]
    columns.append(wr.ParallelCoordinatesPlotColumn(metric=BEST_SUMMARY, display_name="best val F1"))
    return wr.ParallelCoordinatesPlot(title=title, columns=columns, layout=at(0, w=24))


def grouped(group, groupby, *panels):
    """Seeds of one setting are averaged into one line or bar."""
    return wr.PanelGrid(runsets=[runset(group, groupby)], panels=list(panels))


def per_run(group, *panels):
    """No grouping: grouping would average the settings into points that were never run."""
    return wr.PanelGrid(runsets=[runset(group)], panels=list(panels))


MEMBERS = "Name in [{}]".format(", ".join(
    f"'{p}-s{s}'" for p in ["p2-word-4000", "p3-h128-l1-lr1e-3", "p4-full", "p5-bilstm"] for s in range(3)))
VAL_F1 = "validation macro F1 per epoch (mean ± std over seeds)"

PANELS = {
    "Experiment 0": [grouped(
        "p0-baseline", ["architecture"],
        curve(0, VAL_F1, "val/f1_macro"), best_bar(1),
        curve(2, "training loss per epoch", "train/loss"),
        curve(3, "validation loss per epoch", "val/loss"))],
    "Experiment 1": [
        per_run("p1-regularization",
                parallel("regularization grid, one line per run", "dropout", "weight_decay", "embedding_dim")),
        grouped("p1-regularization", ["dropout", "weight_decay", "embedding_dim"],
                best_bar(0, h=16), curve(1, VAL_F1, "val/f1_macro", h=16))],
    "Experiment 2": [grouped(
        "p2-tokenizer", ["tokenizer_type", "vocab_size"], best_bar(0), curve(1, VAL_F1, "val/f1_macro"))],
    "Experiment 3": [
        per_run("p3-capacity-lr",
                parallel("capacity and learning rate, one line per run", "hidden_dim", "num_layers", "lr"),
                wr.ScatterPlot(title="parameters against best validation macro F1, one point per run",
                               x=wr.Config("n_parameters"), y=BEST_SUMMARY, layout=at(2, w=24))),
        grouped("p3-capacity-lr", ["hidden_dim", "num_layers", "lr"],
                best_bar(0, h=12), curve(1, VAL_F1, "val/f1_macro", h=12))],
    "Experiment 4": [grouped(
        "p4-ablations", ["class_weights", "language_token", "architecture"], best_bar(0),
        curve(1, "share of sentences predicted acceptable (true share: 0.73)", "val/pred_positive_rate"))],
    "Experiment 5": [grouped(
        "p5-architectures", ["architecture", "lr"], best_bar(0), curve(1, VAL_F1, "val/f1_macro"))],
    "Final model": [wr.PanelGrid(
        runsets=[wr.Runset(entity=ENTITY, project=PROJECT, name="the 12 ensemble members", filters=MEMBERS)],
        panels=[wr.LinePlot(title="validation macro F1 per epoch, one line per member", x="epoch",
                            y=["val/f1_macro"], max_runs_to_show=12, layout=at(0)),
                wr.BarPlot(title="best validation macro F1 per member", metrics=[BEST_KEY],
                           max_runs_to_show=12, max_bars_to_show=12, orientation="h", layout=at(1))])],
}


def sections(markdown):
    """Split at the "## " headings: the intro and [(title, body), ...]."""
    intro, *parts = re.split(r"^## ", markdown, flags=re.M)
    intro = intro.split("\n", 1)[1].strip()  # without the "# " title line
    return intro, [tuple(text.strip() for text in part.split("\n", 1)) for part in parts]


def build():
    with open(REPORT, encoding="utf-8") as f:
        intro, parts = sections(f.read())
    blocks, used = [wr.MarkdownBlock(text=intro), wr.TableOfContents()], set()
    for title, body in parts:
        blocks += [wr.H1(text=title), wr.MarkdownBlock(text=body)]
        for key, grids in PANELS.items():
            if title.startswith(key):
                blocks += grids
                used.add(key)
    assert used == set(PANELS), f"no section for panels: {set(PANELS) - used}"
    return wr.Report(entity=ENTITY, project=PROJECT, title="Multilingual linguistic acceptability: experiments",
                     description="117 runs in six experiments: regularization, tokenizer, capacity, "
                                 "ablations and architectures for a BiLSTM acceptability classifier.",
                     blocks=blocks, width="fluid")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save", action="store_true", help="write the report to W&B")
    parser.add_argument("--id", default="", help="id of an existing report to update")
    args = parser.parse_args()

    report = build()
    report.id = args.id
    report._to_model()  # raises if a block or panel is invalid
    print(f"built: {len(report.blocks)} blocks")
    if args.save:
        report.save()
        print("id:", report.id)


if __name__ == "__main__":
    main()
