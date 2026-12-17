"""
evaluate_task_b.py - Task B: general-purpose vs domain-adaptive correction.

  Strategy 1 : general spelling + grammar (no domain adaptation)
  Strategy 2 : domain-adaptive spelling + grammar (gold domain label given)
  Strategy 2-auto : domain identified automatically by the Naive Bayes classifier

Steps
  0. choose mu (domain-LM interpolation weight) on data/taskB_dev.csv ONLY
  1. evaluate both strategies on data/taskB_eval.csv (overall + per domain)
  2. sweep correction-confidence thresholds tau in {0.3, 0.5, 0.7, 0.9}
  3. ablate each domain-adaptive component
  4. domain identification accuracy
Outputs -> results/taskB_*.csv, results/taskB_*.png
"""
import csv
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "scripts"))
from plotstyle import SERIES, grouped_bars, setup  # noqa: E402
from spellcore import pipeline, semantic  # noqa: E402
from spellcore.metrics import evaluate  # noqa: E402

RES = os.path.join(BASE, "results")
KEYS = ["correction_accuracy", "false_correction_rate", "term_preservation", "semantic_preservation",
        "sentence_accuracy", "precision", "recall", "f1"]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Router:
    """Sends each sentence to the Strategy-2 checker of its labelled domain."""

    def __init__(self, data, systems):
        self.dom = {d["original"]: d["domain"] for d in data}
        self.systems = systems

    def check(self, text):
        return self.systems[self.dom[text]].check(text)


def s2_router(data, profile_overrides=None, **cfg):
    return Router(data, {d: pipeline.strategy2(d, profile_overrides=profile_overrides, **cfg)
                         for d in ("healthcare", "software")})


def run(system, data, keys=KEYS):
    """Evaluate one system; returns (rounded metric dict, per-sentence records, raw metrics).

    A metric the dataset cannot support is left OUT rather than reported as 0.0
    (e.g. term_preservation on taskB_dev.csv, which has no protected_terms column).
    """
    m, sents, _ = evaluate(system, data, terms_col="protected_terms")
    return {k: round(m[k], 4) for k in keys if k in m}, sents, m


def main():
    os.makedirs(RES, exist_ok=True)
    data = list(csv.DictReader(open(os.path.join(BASE, "data", "taskB_eval.csv"))))
    dev = list(csv.DictReader(open(os.path.join(BASE, "data", "taskB_dev.csv"))))

    # ---------------------------------------------------- 0. dev: choose mu
    # NOTE: the dev set is tiny (12 sentences, 4 errors). Every mu >= 0.2 reaches the same
    # score, so the sweep only shows that mu > 0 is needed - it cannot pick 0.35 over 0.5.
    # 0.35 is a judgement call (middle of the plateau, general LM keeps most of the weight).
    mu_rows = []
    for mu in [0.0, 0.1, 0.2, 0.35, 0.5, 0.7]:
        m, _, raw = run(s2_router(dev, {"mu": mu}), dev)
        mu_rows.append({"mu": mu, "errors": raw["errors"], **m})
    write_csv(os.path.join(RES, "taskB_dev_mu.csv"), mu_rows)

    # ---------------------------------------------------- 1. main comparison
    systems = {"Strategy 1 (general)": pipeline.strategy1(),
               "Strategy 2 (domain-adaptive)": s2_router(data),
               "Strategy 2 (auto domain-ID)": pipeline.auto()}
    rows, outs = [], {}
    for name, s in systems.items():
        for dom in ("all", "healthcare", "software"):
            sub = data if dom == "all" else [d for d in data if d["domain"] == dom]
            m, sents, raw = run(s, sub)
            rows.append({"strategy": name, "domain": dom, "sentences": len(sub), "errors": raw["errors"],
                         "false_corrections": raw["false_corrections"], **m})
            if dom == "all":
                outs[name] = sents
    write_csv(os.path.join(RES, "taskB_metrics.csv"), rows)

    names = list(systems)
    per = []
    for i, d in enumerate(data):
        r = {k: d[k] for k in ("id", "domain", "categories", "original", "expected", "protected_terms")}
        for n, tag in zip(names, ["S1", "S2", "S2auto"]):
            s = outs[n][i]
            r[f"{tag}_generated"] = s["generated"]
            r[f"{tag}_exact"] = s["exact"]
            r[f"{tag}_unnecessary_modifications"] = s["unnecessary_modifications"]
            r[f"{tag}_wrong_corrections"] = s["wrong_corrections"]
            r[f"{tag}_missed"] = s["missed_errors"]
            r[f"{tag}_meaning_preserved"] = s["meaning_preserved"]
        per.append(r)
    # ---------------------------------------------------- 1b. embedding-based semantic similarity
    # Second, model-based view of semantic preservation: cos(E(expected), E(generated)),
    # see spellcore/semantic.py. Optional - skipped if sentence-transformers is missing.
    if semantic.available():
        for n, tag in zip(names, ["S1", "S2", "S2auto"]):
            cos = semantic.cosine_pairs([(d["expected"], r[f"{tag}_generated"]) for d, r in zip(data, per)])
            for r, c in zip(per, cos):
                r[f"{tag}_sem_cos"] = round(c, 4)
            for row in rows:
                if row["strategy"] == n:
                    sub = [c for d, c in zip(data, cos) if row["domain"] in ("all", d["domain"])]
                    row["sem_cos_mean"] = round(sum(sub) / len(sub), 4)
                    row["sem_cos_min"] = round(min(sub), 4)
        write_csv(os.path.join(RES, "taskB_metrics.csv"), rows)
        # Probe: does the embedding notice edits that change the meaning? (pairs = intended vs edited)
        probes = [
            ("polarity flip (clinical)", "The pt is hypotensive, so hold the amlodipine.",
             "The pt is hypertensive, so hold the amlodipine."),
            ("polarity flip (software)", "Set the flag to false to disable async loading.",
             "Set the flag to false to disable sync loading."),
            ("drug swap (H13, made by Strategy 2)", "Start prednisolone 5 mg po daily for the flare.",
             "Start prednisone 5 mg po daily for the flare."),
            ("schedule destroyed (H07, Strategy 1)", "Hold metformin and start insulin 10 units qhs.",
             "Hold metformin and start insulin 10 units was."),
            ("direction flip", "Increase the dose of insulin if glucose remains high.",
             "Decrease the dose of insulin if glucose remains high."),
            ("uncorrected typos, meaning intact (reference)", "The patient was given paracetamol for the fever.",
             "The pateint was given paracetamol for the feaver."),
            ("unrelated sentence (reference)", "The patient was given paracetamol for the fever.",
             "Run npm install and then start the dev server on localhost."),
        ]
        sims = semantic.cosine_pairs([(a, b) for _, a, b in probes])
        write_csv(os.path.join(RES, "taskB_semantic_probe.csv"),
                  [{"case": c, "intended": a, "edited": b, "cosine": round(s, 4)}
                   for (c, a, b), s in zip(probes, sims)])
    else:
        print("sentence-transformers not installed - embedding similarity skipped")
    write_csv(os.path.join(RES, "taskB_per_sentence.csv"), per)

    # ---------------------------------------------------- 2. thresholds
    thr = []
    for tau in [0.3, 0.5, 0.7, 0.9]:
        for name, s in [("Strategy 1", pipeline.strategy1(tau=tau, tau_rw=tau)),
                        ("Strategy 2", s2_router(data, {"tau": tau, "tau_rw": tau}, tau=tau, tau_rw=tau))]:
            for dom in ("all", "healthcare", "software"):
                sub = data if dom == "all" else [d for d in data if d["domain"] == dom]
                m, _, _ = run(s, sub)
                thr.append({"tau": tau, "strategy": name, "domain": dom, **m})
    write_csv(os.path.join(RES, "taskB_thresholds.csv"), thr)

    # ---------------------------------------------------- 3. ablation of domain components
    abl = []
    for label, ov in [("Strategy 2 (all components)", {}),
                      ("- terminology lexicon", {"use_lexicon": False}),
                      ("- domain LM (mu=0)", {"use_lm": False}),
                      ("- initialism article rule", {"use_article_rule": False}),
                      ("- code/dosage patterns", {"protect_code": False, "protect_dose": False}),
                      ("- domain thresholds (tau=0.5/0.6)", {"tau": None, "tau_rw": None})]:
        m, _, _ = run(s2_router(data, ov), data)
        abl.append({"variant": label, **m})
    write_csv(os.path.join(RES, "taskB_ablation.csv"), abl)

    # ---------------------------------------------------- 4. domain identification
    clf = pipeline.classifier()
    did = []
    for d in data:
        p, post = clf.predict(d["original"])
        did.append({"id": d["id"], "gold_domain": d["domain"], "predicted": p, "correct": p == d["domain"],
                    **{f"P({k})": round(v, 3) for k, v in post.items()}})
    write_csv(os.path.join(RES, "taskB_domain_id.csv"), did)

    # ---------------------------------------------------- plots
    plt = setup()
    lab = ["Correction\naccuracy", "False correction\nrate", "Terminology\npreservation", "Semantic\npreservation",
           "Sentence\naccuracy"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, dom in zip(axes, ("healthcare", "software")):
        ser = {n.split(" (")[0] + " (" + n.split(" (")[1]: [r[k] for k in KEYS[:5]]
               for n in names[:2] for r in rows if r["strategy"] == n and r["domain"] == dom}
        grouped_bars(ax, lab, ser)
        ax.set_title(f"{dom.capitalize()} ({sum(d['domain'] == dom for d in data)} sentences)", loc="left", fontsize=11)
        ax.set_ylim(0, 1.15)
        ax.tick_params(axis="x", labelsize=8)
    fig.savefig(os.path.join(RES, "taskB_strategies.png"))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric, title in [(axes[0], "correction_accuracy", "Correction accuracy"),
                              (axes[1], "false_correction_rate", "False correction rate")]:
        for i, st in enumerate(["Strategy 1", "Strategy 2"]):
            pts = [r for r in thr if r["strategy"] == st and r["domain"] == "all"]
            ax.plot([p["tau"] for p in pts], [p[metric] for p in pts], color=SERIES[i], lw=2,
                    marker="o", ms=6, label=st)
            for p in pts:
                ax.annotate(f"{p[metric]:.2f}", (p["tau"], p[metric]), textcoords="offset points",
                            xytext=(0, 7), ha="center", fontsize=7, color="#666666")
        ax.set_xlabel("confidence threshold tau")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xticks([0.3, 0.5, 0.7, 0.9])
        ax.set_ylim(-0.02, 1.05)
        ax.legend()
    fig.savefig(os.path.join(RES, "taskB_thresholds.png"))

    for r in rows:
        print(r["strategy"], r["domain"], {k: r[k] for k in KEYS[:5]})
    print("mu on dev:", [(r["mu"], r["correction_accuracy"], r["false_correction_rate"]) for r in mu_rows])
    print("ablation:")
    for r in abl:
        print("  ", r["variant"], {k: r[k] for k in KEYS[:4]})
    print("thresholds:")
    for r in thr:
        if r["domain"] == "all":
            print("  ", r["tau"], r["strategy"], r["correction_accuracy"], r["false_correction_rate"],
                  r["term_preservation"], r["semantic_preservation"])
    print("domain-ID accuracy:", sum(x["correct"] for x in did) / len(did))


if __name__ == "__main__":
    main()
