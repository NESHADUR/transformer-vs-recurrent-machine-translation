# -*- coding: utf-8 -*-
"""Collect all finished runs into thesis-ready tables and figures.

    python -m mtlab.aggregate --root runs --out results

Produces
--------
results/test_scores.csv          long-format table of every metric
results/summary.md               Markdown tables (one per language pair)
results/tables.tex               LaTeX booktabs tables (copy into the thesis)
results/significance.csv         paired bootstrap tests between models
results/report_data.json         everything, for the analysis notebook
figures/fig_bleu_by_pair.png     grouped bars with 95% bootstrap CIs
figures/fig_metrics_grid.png     BLEU / chrF++ / TER / METEOR / ROUGE-L / params
figures/fig_training_curves.png  dev loss and dev BLEU per epoch
figures/fig_efficiency.png       quality vs parameters and vs training time
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import config as C
from . import metrics as M
from .utils import load_json, read_jsonl, save_json

MODEL_COLORS = {
    "transformer": "#2E5EAA",
    "lstm_gru": "#D1495B",
    "rnn_gru": "#3F8F5B",
}
METRIC_COLUMNS = ["bleu", "chrf", "chrfpp", "ter", "meteor", "rouge1", "rouge2", "rougeL"]


# --------------------------------------------------------------------------- #
# Collection
# --------------------------------------------------------------------------- #
def _flatten_run(metrics_path: str) -> Optional[Dict]:
    data = load_json(metrics_path)
    run_dir = os.path.dirname(metrics_path)
    decoding = data.get("decoding", {})
    greedy = decoding.get("greedy", {})
    row = {
        "pair": data.get("pair"),
        "pair_name": data.get("pair_name"),
        "model": data.get("model"),
        "seed": data.get("seed"),
        "params": data.get("params"),
        "best_epoch": data.get("best_epoch"),
        "epochs_run": data.get("epochs_run"),
        "train_time_s": data.get("train_time_s"),
        "test_decode_time_s": data.get("test_decode_time_s"),
        "sents_per_s": data.get("test_sentences_per_s"),
        "peak_gpu_mem_mb": data.get("peak_gpu_mem_mb"),
        "n_sentences": greedy.get("n_sentences"),
        "run_dir": run_dir,
        "decode": "greedy",
    }
    for key in METRIC_COLUMNS:
        row[key] = greedy.get(key)
    row["bleu_lo"] = (greedy.get("bleu_ci") or {}).get("lo")
    row["bleu_hi"] = (greedy.get("bleu_ci") or {}).get("hi")
    row["chrfpp_lo"] = (greedy.get("chrfpp_ci") or {}).get("lo")
    row["chrfpp_hi"] = (greedy.get("chrfpp_ci") or {}).get("hi")
    for key in ("length_ratio", "unk_token_rate", "empty_hyp_rate",
                "degenerate_repetition_rate", "avg_hyp_len", "avg_ref_len"):
        row[key] = greedy.get(key)
    return row


def collect(root: str) -> pd.DataFrame:
    paths = sorted(glob.glob(os.path.join(root, "*", "*", "test_metrics.json")))
    if not paths:
        raise SystemExit(f"no test_metrics.json found under {root}. Train some runs first.")
    rows = [r for r in (_flatten_run(p) for p in paths) if r]
    df = pd.DataFrame(rows)
    df["pair"] = pd.Categorical(df["pair"], categories=C.PAIR_ORDER, ordered=True)
    df["model"] = pd.Categorical(df["model"], categories=C.MODEL_ORDER, ordered=True)
    return df.sort_values(["pair", "model", "seed"]).reset_index(drop=True)


SUMMARY_COLUMNS = ["bleu", "chrf", "chrfpp", "ter", "meteor", "rouge1", "rouge2",
                   "rougeL", "params", "train_time_s", "sents_per_s", "best_epoch",
                   "length_ratio", "unk_token_rate", "epochs_run"]


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (pair, model), averaged over seeds if several were run.

    With a single seed the row is simply that run and the interval is the
    bootstrap CI.  With several seeds the interval becomes mean ± std across
    seeds, which is the number to report for a multi-seed study.
    """
    rows = []
    for (pair, model), sub in df.groupby(["pair", "model"], observed=True):
        row = {"pair": pair, "model": model, "n_seeds": int(sub["seed"].nunique())}
        for column in SUMMARY_COLUMNS:
            if column in sub:
                row[column] = float(sub[column].mean())
        if row["n_seeds"] > 1:
            std = float(sub["bleu"].std(ddof=1))
            row["bleu_std"] = std
            row["bleu_lo"] = row["bleu"] - std
            row["bleu_hi"] = row["bleu"] + std
        else:
            row["bleu_std"] = float("nan")
            row["bleu_lo"] = float(sub["bleu_lo"].iloc[0])
            row["bleu_hi"] = float(sub["bleu_hi"].iloc[0])
        rows.append(row)
    out = pd.DataFrame(rows)
    out["pair"] = pd.Categorical(out["pair"], categories=C.PAIR_ORDER, ordered=True)
    out["model"] = pd.Categorical(out["model"], categories=C.MODEL_ORDER, ordered=True)
    return out.sort_values(["pair", "model"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def _fmt(value, nd=2, lo=None, hi=None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    text = f"{value:.{nd}f}"
    if lo is not None and hi is not None and not (
            (isinstance(lo, float) and np.isnan(lo)) or (isinstance(hi, float) and np.isnan(hi))):
        text += f" [{lo:.{nd}f}, {hi:.{nd}f}]"
    return text


def _int(value, fallback="—") -> str:
    if value is None:
        return fallback
    try:
        if isinstance(value, float) and np.isnan(value):
            return fallback
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return fallback


def write_tables(df: pd.DataFrame, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "test_scores.csv"), index=False)
    summary = summarise(df)

    md_lines: List[str] = ["# Test-set results", "",
                           "BLEU is sacrebleu corpus BLEU on detokenised, lower-cased text. "
                           "With one seed per configuration the brackets are 95% percentile "
                           "bootstrap confidence intervals; with several seeds they are "
                           "mean ± standard deviation across seeds.", ""]
    tex_lines: List[str] = [
        "% Auto-generated by mtlab.aggregate -- requires \\usepackage{booktabs}",
        "",
    ]

    for pair in C.PAIR_ORDER:
        sub = summary[summary["pair"] == pair]
        if sub.empty:
            continue
        pair_name = C.PAIRS[pair]["name"]
        md_lines += [f"## {pair_name} ({pair})", "",
                     "| Model | Params | BLEU | chrF | chrF++ | TER↓ | METEOR | ROUGE-L | best ep. |",
                     "|---|---|---|---|---|---|---|---|---|"]
        for _, row in sub.sort_values("model").iterrows():
            md_lines.append(
                f"| {C.MODEL_LABELS[row['model']]} | {_int(row['params'])} "
                f"| {_fmt(row['bleu'], 2, row['bleu_lo'], row['bleu_hi'])} "
                f"| {_fmt(row['chrf'], 2)} | {_fmt(row['chrfpp'], 2)} "
                f"| {_fmt(row['ter'], 2)} | {_fmt(row['meteor'], 2)} "
                f"| {_fmt(row['rougeL'], 2)} | {_int(row['best_epoch'])} |")
        md_lines.append("")

        tex_lines += [
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{Test-set results for {pair_name}. BLEU with 95\\% bootstrap CI.}}",
            f"\\label{{tab:{pair}}}",
            "\\begin{tabular}{lrrrrrr}",
            "\\toprule",
            "Model & Params & BLEU & chrF++ & TER$\\downarrow$ & METEOR & ROUGE-L \\\\",
            "\\midrule",
        ]
        for _, row in sub.sort_values("model").iterrows():
            params_m = (row["params"] / 1e6) if not np.isnan(row["params"]) else float("nan")
            tex_lines.append(
                f"{C.MODEL_LABELS[row['model']]} & {params_m:.1f}M "
                f"& {row['bleu']:.2f} & {row['chrfpp']:.2f} & {row['ter']:.2f} "
                f"& {row['meteor']:.2f} & {row['rougeL']:.2f} \\\\")
        tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines) + "\n")
    with open(os.path.join(out_dir, "tables.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex_lines) + "\n")
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)


def write_prediction_exports(df: pd.DataFrame, out_dir: str) -> None:
    """Copy each run's ``predictions.tsv`` into ``results/predictions/``.

    Committing the hypotheses makes the qualitative analysis browsable on GitHub
    without shipping the (large) checkpoints.
    """
    import shutil

    dest = os.path.join(out_dir, "predictions")
    os.makedirs(dest, exist_ok=True)
    written = 0
    for _, row in df.iterrows():
        source = os.path.join(str(row["run_dir"]), "predictions.tsv")
        if not os.path.exists(source):
            continue
        name = f"{row['pair']}__{row['model']}_s{int(row['seed'])}.tsv"
        shutil.copyfile(source, os.path.join(dest, name))
        written += 1
    print(f"  {written} prediction files -> {dest}")


# --------------------------------------------------------------------------- #
# Significance testing
# --------------------------------------------------------------------------- #
def _load_predictions(run_dir: str) -> Dict[str, List[str]]:
    path = os.path.join(run_dir, "predictions.tsv")
    if not os.path.exists(path):
        return {}
    refs, hyps = [], []
    with open(path, encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            refs.append(parts[1])
            hyps.append(parts[2])
    return {"refs": refs, "hyps": hyps}


def write_significance(df: pd.DataFrame, out_dir: str, n_boot: int = 500) -> None:
    rows = []
    for pair in C.PAIR_ORDER:
        sub = df[df["pair"] == pair].sort_values(["model", "seed"])
        models = [m for m in C.MODEL_ORDER if m in set(sub["model"])]
        # One run per model keeps the paired test well defined when several
        # seeds exist; use the smallest seed.
        first = {m: sub[sub["model"] == m].iloc[0] for m in models}
        preds = {m: _load_predictions(first[m]["run_dir"]) for m in models}
        refs = None
        for m in models:
            if not preds[m]:
                refs = None
                break
            if refs is None:
                refs = preds[m]["refs"]
            elif preds[m]["refs"] != refs:
                print(f"  ! {pair}: reference mismatch between runs, skipping significance")
                refs = None
                break
        if not refs:
            continue
        for i, m_a in enumerate(models):
            for m_b in models[i + 1:]:
                test = M.paired_bootstrap(M.corpus_bleu, preds[m_a]["hyps"],
                                          preds[m_b]["hyps"], refs,
                                          n_samples=n_boot, seed=2024)
                rows.append({
                    "pair": pair, "model_a": m_a, "model_b": m_b,
                    "delta_bleu": round(test["diff"], 3),
                    "p_value": round(test["p_value"], 4),
                    "significant_0.05": test["p_value"] < 0.05,
                    "n": test["n"],
                })
    if rows:
        sig = pd.DataFrame(rows).sort_values(["pair", "model_a", "model_b"])
        sig.to_csv(os.path.join(out_dir, "significance.csv"), index=False)
        print("\nPaired bootstrap tests (BLEU):")
        print(sig.to_string(index=False))
    else:
        print("  (no significance tests: predictions.tsv missing)")


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
    })
    return plt


def write_figures(df: pd.DataFrame, root: str, out_dir: str) -> None:
    plt = _style()
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    summary = summarise(df)

    # --- 1. BLEU by pair, grouped bars with CIs ---------------------------- #
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    width = 0.26
    x = np.arange(len(C.PAIR_ORDER))
    for i, model in enumerate(C.MODEL_ORDER):
        sub = summary[summary["model"] == model].set_index("pair").reindex(C.PAIR_ORDER)
        vals = sub["bleu"].to_numpy(dtype=float)
        lo = sub["bleu_lo"].to_numpy(dtype=float)
        hi = sub["bleu_hi"].to_numpy(dtype=float)
        err = np.vstack([np.nan_to_num(vals - lo), np.nan_to_num(hi - vals)])
        ax.bar(x + (i - 1) * width, vals, width, label=C.MODEL_LABELS[model],
               color=MODEL_COLORS[model], yerr=err, capsize=3,
               error_kw={"elinewidth": 1, "ecolor": "#444444"})
        for xi, v in zip(x + (i - 1) * width, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([C.PAIRS[p]["name"].replace("English→", "En→") for p in C.PAIR_ORDER])
    ax.set_ylabel("test BLEU")
    ax.set_title("Translation quality by language pair (95% bootstrap CI)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_bleu_by_pair.png"), bbox_inches="tight")
    plt.close(fig)

    # --- 2. Metric grid ----------------------------------------------------- #
    panels = [("bleu", "BLEU ↑", 1), ("chrfpp", "chrF++ ↑", 1), ("ter", "TER ↓", -1),
              ("meteor", "METEOR ↑", 1), ("rougeL", "ROUGE-L ↑", 1), ("params", "Parameters", 1)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, (column, title, _sign) in zip(axes.ravel(), panels):
        for i, model in enumerate(C.MODEL_ORDER):
            sub = summary[summary["model"] == model].set_index("pair").reindex(C.PAIR_ORDER)
            vals = sub[column].to_numpy(dtype=float)
            if column == "params":
                vals = vals / 1e6
            ax.bar(x + (i - 1) * width, vals, width, color=MODEL_COLORS[model],
                   label=C.MODEL_LABELS[model])
        ax.set_xticks(x)
        ax.set_xticklabels(["En→De", "En→Fr", "En→Cs"], fontsize=8.5)
        ax.set_title(title)
        if column == "params":
            ax.set_ylabel("millions")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("All metrics on the test set", fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(os.path.join(fig_dir, "fig_metrics_grid.png"), bbox_inches="tight")
    plt.close(fig)

    # --- 3. Training curves -------------------------------------------------- #
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex="col")
    for col, pair in enumerate(C.PAIR_ORDER):
        for model in C.MODEL_ORDER:
            run_dirs = glob.glob(os.path.join(root, pair, f"{model}_s*"))
            for run_dir in sorted(run_dirs):
                history = read_jsonl(os.path.join(run_dir, "history.jsonl"))
                if not history:
                    continue
                epochs = [h["epoch"] for h in history]
                axes[0, col].plot(epochs, [h["val_loss"] for h in history],
                                  color=MODEL_COLORS[model], label=C.MODEL_LABELS[model],
                                  linewidth=1.8)
                axes[1, col].plot(epochs, [h["dev_bleu"] for h in history],
                                  color=MODEL_COLORS[model], linewidth=1.8)
        axes[0, col].set_title(C.PAIRS[pair]["name"])
        axes[1, col].set_xlabel("epoch")
    axes[0, 0].set_ylabel("validation loss")
    axes[1, 0].set_ylabel("dev BLEU (greedy)")
    axes[0, 0].legend()
    fig.suptitle("Validation loss and decoded development BLEU", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(fig_dir, "fig_training_curves.png"), bbox_inches="tight")
    plt.close(fig)

    # --- 4. Efficiency ------------------------------------------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for model in C.MODEL_ORDER:
        sub = summary[summary["model"] == model]
        axes[0].scatter(sub["params"] / 1e6, sub["bleu"], s=55,
                        color=MODEL_COLORS[model], label=C.MODEL_LABELS[model],
                        edgecolor="white", linewidth=0.8)
        axes[1].scatter(sub["train_time_s"] / 60.0, sub["bleu"], s=55,
                        color=MODEL_COLORS[model], edgecolor="white", linewidth=0.8)
    axes[0].set_xlabel("trainable parameters (millions)")
    axes[0].set_ylabel("test BLEU")
    axes[0].set_title("Quality vs. capacity")
    axes[1].set_xlabel("training wall-clock (minutes)")
    axes[1].set_title("Quality vs. training cost")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_efficiency.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"  figures written to {fig_dir}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Aggregate runs into tables and figures.")
    p.add_argument("--root", default=C.RUNS_ROOT)
    p.add_argument("--out", default=os.path.join(C.PROJECT_ROOT, "results"))
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--no-significance", action="store_true")
    p.add_argument("--bootstrap", type=int, default=500)
    args = p.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    df = collect(args.root)
    print(f"collected {len(df)} runs")
    summary = summarise(df)
    write_tables(df, args.out)
    write_prediction_exports(df, args.out)
    if not args.no_significance:
        write_significance(df, args.out, n_boot=args.bootstrap)
    if not args.no_figures:
        try:
            write_figures(df, args.root, args.out)
        except ImportError as exc:
            print(f"  ! matplotlib missing, skipping figures: {exc}")

    save_json(os.path.join(args.out, "report_data.json"), {
        "runs": json.loads(df.to_json(orient="records")),
        "summary": json.loads(summary.to_json(orient="records")),
    })
    print(f"\nTables -> {args.out}/summary.md , tables.tex , test_scores.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
