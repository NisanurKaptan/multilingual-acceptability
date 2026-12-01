"""Summarize runs from runs/results.jsonl as mean ± std over seeds.

Runs are grouped by run name without the "-s<seed>" suffix,
so "p0-bilstm-s0", "p0-bilstm-s1" and "p0-bilstm-s2" form one row.

    python experiments/summarize.py --group p0-baseline
    python experiments/summarize.py --group p0-baseline --markdown   # table for a report
"""

import argparse
import json
import re

import pandas as pd

METRICS = {
    "f1_macro": "val F1",
    "f1_macro_batch_avg": "run_test F1",
    "f1_macro_english": "EN",
    "f1_macro_french": "FR",
    "f1_macro_german": "DE",
    "epoch": "best epoch",
}


def load(path: str, group: str = None) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            config, best = record["config"], record["best"]
            if group is not None and config.get("group") != group:
                continue
            name = config.get("run_name") or record["wandb_run_id"]
            rows.append({"run_name": name, "time": record["time"], "parameters": config.get("n_parameters"),
                         **{key: best.get(key) for key in METRICS}})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # A run that was repeated under the same name counts once: the latest one.
    df = df.sort_values("time").drop_duplicates("run_name", keep="last")
    df["setting"] = df["run_name"].str.replace(r"-s\d+$", "", regex=True)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("setting")
    table = pd.DataFrame({"runs": grouped.size(), "parameters": grouped["parameters"].first()})
    for key, label in METRICS.items():
        mean, std = grouped[key].mean(), grouped[key].std().fillna(0.0)
        if key == "epoch":
            table[label] = mean.round(1)
        else:
            # "-" where the metric is missing, e.g. per-language F1 without language tokens
            table[label] = ["-" if pd.isna(m) else f"{m:.4f} ± {s:.4f}" for m, s in zip(mean, std)]
    # Sorted by validation F1 over the whole split: the metric used for every decision.
    order = grouped["f1_macro"].mean().sort_values(ascending=False).index
    return table.loc[order]


def to_markdown(table: pd.DataFrame) -> str:
    """A GitHub/W&B markdown table, without the optional tabulate dependency of DataFrame.to_markdown."""
    header = ["setting", *table.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for setting, row in table.iterrows():
        cells = [f"{v:,}" if isinstance(v, int) else str(v) for v in row]
        lines.append("| " + " | ".join([str(setting), *cells]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", default=None, help="only runs of this W&B group")
    parser.add_argument("--path", default="./runs/results.jsonl")
    parser.add_argument("--markdown", action="store_true", help="print a markdown table")
    args = parser.parse_args()

    df = load(args.path, args.group)
    if df.empty:
        print("No runs found.")
        return
    table = summarize(df)
    if args.markdown:
        print(to_markdown(table))
        return
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string())


if __name__ == "__main__":
    main()
