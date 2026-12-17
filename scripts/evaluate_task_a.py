"""
evaluate_task_a.py - Task A, Part 4: integration & performance evaluation.

Compares on data/taskA_eval.csv (45 labelled sentences):
  * Baseline     - conventional dictionary + edit-distance checker (our implementation)
  * pyspellchecker - library implementation of the same conventional idea (reference)
  * Proposed     - Intelligent noisy-channel + trigram-context checker
plus ablations of the proposed system and a confidence-threshold sweep.

Outputs (results/):
  taskA_metrics.csv, taskA_per_category.csv, taskA_per_sentence.csv,
  taskA_ablation.csv, taskA_thresholds.csv, taskA_failures.csv,
  taskA_comparison.png, taskA_per_category.png
"""
import csv
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "scripts"))
from plotstyle import grouped_bars, setup  # noqa: E402
from spellcore import pipeline  # noqa: E402
from spellcore.metrics import evaluate  # noqa: E402

RES = os.path.join(BASE, "results")
METRICS = ["precision", "recall", "f1", "f0.5", "correction_accuracy", "suggestion_accuracy",
           "false_correction_rate", "sentence_accuracy", "semantic_preservation"]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt(m):
    return {k: round(m[k], 4) if isinstance(m[k], float) else m[k] for k in m}


def main():
    os.makedirs(RES, exist_ok=True)
    data = list(csv.DictReader(open(os.path.join(BASE, "data", "taskA_eval.csv"))))
    systems = {
        "Baseline (dict+edit distance)": pipeline.baseline(),
        "pyspellchecker": pipeline.pyspell(),
        "Proposed (noisy channel+context)": pipeline.intelligent(),
    }
    metrics_rows, per_sent, per_cat = [], {}, []
    for name, s in systems.items():
        m, sents, _ = evaluate(s, data)
        metrics_rows.append({"system": name, **fmt(m)})
        per_sent[name] = sents
        for cat in ["NW", "RW", "MULTI", "AMB", "PN", "OK"]:
            sub = [d for d in data if d["category"] == cat]
            mc, _, _ = evaluate(s, sub)
            per_cat.append({"system": name, "category": cat, "n_sentences": len(sub),
                            "errors": mc["errors"], "correction_accuracy": round(mc["correction_accuracy"], 4),
                            "false_corrections": mc["false_corrections"],
                            "sentence_accuracy": round(mc["sentence_accuracy"], 4)})
    write_csv(os.path.join(RES, "taskA_metrics.csv"), metrics_rows)
    write_csv(os.path.join(RES, "taskA_per_category.csv"), per_cat)

    names = list(systems)
    rows = []
    for i, d in enumerate(data):
        r = {"id": d["id"], "category": d["category"], "original": d["original"], "expected": d["expected"]}
        for n in names:
            short = n.split(" ")[0]
            r[f"{short}_output"] = per_sent[n][i]["generated"]
            r[f"{short}_exact"] = per_sent[n][i]["exact"]
        prop = per_sent[names[-1]][i]
        r["Proposed_missed"] = prop["missed_errors"]
        r["Proposed_wrong"] = prop["wrong_corrections"]
        r["Proposed_unnecessary"] = prop["unnecessary_modifications"]
        rows.append(r)
    write_csv(os.path.join(RES, "taskA_per_sentence.csv"), rows)
    fails = [r for r in rows if not r["Proposed_exact"]]
    write_csv(os.path.join(RES, "taskA_failures.csv"),
              [{k: r[k] for k in ("id", "category", "original", "expected", "Proposed_output",
                                  "Proposed_missed", "Proposed_wrong", "Proposed_unnecessary")} for r in fails])

    # ------------------------------------------------------------ ablations
    abl = []
    for label, cfg in [("Full proposed system", {}),
                       ("- context LM (unigram prior only)", {"use_context": False}),
                       ("- real-word module", {"use_realword": False}),
                       ("- protection heuristics", {"use_protection": False}),
                       ("- 'keep original' option (keep prior ~ 0)", {"keep_prior_oov": 1e-12, "keep_prior_cap": 1e-12})]:
        m, _, _ = evaluate(pipeline.intelligent(**cfg), data)
        abl.append({"variant": label, **{k: round(m[k], 4) for k in METRICS}})
    write_csv(os.path.join(RES, "taskA_ablation.csv"), abl)

    # ------------------------------------------------------------ thresholds
    # Same rule as the app and the headline run: real-word edits need max(tau, 0.6), so the
    # tau = 0.5 row reproduces taskA_metrics.csv exactly. tau_rw is written out for clarity.
    thr = []
    for tau in [0.0, 0.3, 0.5, 0.7, 0.9]:
        tau_rw = max(tau, 0.6)
        m, _, _ = evaluate(pipeline.intelligent(tau=tau, tau_rw=tau_rw), data)
        thr.append({"tau": tau, "tau_rw": tau_rw, **{k: round(m[k], 4) for k in METRICS}})
    write_csv(os.path.join(RES, "taskA_thresholds.csv"), thr)

    # ------------------------------------------------------------ plots
    plt = setup()
    keys = ["precision", "recall", "f1", "correction_accuracy", "false_correction_rate"]
    labels = ["Precision", "Recall", "F1", "Correction\naccuracy", "False correction\nrate"]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    grouped_bars(ax, labels, {r["system"]: [r[k] for k in keys] for r in metrics_rows}, "score")
    ax.set_ylim(0, 1.1)
    ax.set_title("Task A - baseline vs proposed spell checker (45 sentences)", loc="left", fontsize=11)
    fig.savefig(os.path.join(RES, "taskA_comparison.png"))
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    cats = ["NW", "RW", "MULTI", "AMB", "PN", "OK"]
    grouped_bars(ax, ["Non-word", "Real-word", "Multiple", "Ambiguous", "Proper noun\n/ term", "Correct"],
                 {n: [next(p["sentence_accuracy"] for p in per_cat if p["system"] == n and p["category"] == c)
                      for c in cats] for n in names}, "sentence accuracy")
    ax.set_ylim(0, 1.15)
    ax.set_title("Task A - sentence accuracy per error category", loc="left", fontsize=11)
    fig.savefig(os.path.join(RES, "taskA_per_category.png"))

    for r in metrics_rows:
        print(r)
    print("ablation:")
    for r in abl:
        print("  ", r["variant"], r["correction_accuracy"], r["false_correction_rate"], r["f1"])
    print("thresholds:")
    for r in thr:
        print("  ", r["tau"], r["correction_accuracy"], r["false_correction_rate"], r["precision"], r["recall"])


if __name__ == "__main__":
    main()
