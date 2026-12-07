"""
tune_dev.py - grid search of ranking parameters on the DEVELOPMENT set only
(data/taskA_dev.csv). The evaluation set is never used here.

Objective  J = correction_accuracy - 2 * false_correction_rate
(false corrections are penalised twice as much as missed corrections, following
the precision-oriented F0.5 philosophy of GEC evaluation.)
"""
import csv
import itertools
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from spellcore import channel, pipeline  # noqa: E402
from spellcore.metrics import evaluate  # noqa: E402

GRID = {
    "beta": [2.0, 2.6, 3.2],
    "w_lm": [0.6, 0.8, 1.0],
    "alpha_rw": [0.90, 0.93, 0.95, 0.97],
    "keep_prior_oov": [0.005, 0.02, 0.05],
    "rw_edit1_penalty": [0.1, 0.25],
}


def main():
    dev = list(csv.DictReader(open(os.path.join(BASE, "data", "taskA_dev.csv"))))
    chk = pipeline.intelligent()
    rows = []
    for combo in itertools.product(*GRID.values()):
        p = dict(zip(GRID, combo))
        channel.BETA = p["beta"]
        for k in ("w_lm", "alpha_rw", "keep_prior_oov", "rw_edit1_penalty"):
            setattr(chk.cfg, k, p[k])
        m, _, _ = evaluate(chk, dev)
        J = m["correction_accuracy"] - 2 * m["false_correction_rate"]
        rows.append({**p, "J": round(J, 4), "CA": round(m["correction_accuracy"], 4),
                     "FCR": round(m["false_correction_rate"], 4), "F0.5": round(m["f0.5"], 4)})
    rows.sort(key=lambda r: (-r["J"], -r["F0.5"]))
    os.makedirs(os.path.join(BASE, "results"), exist_ok=True)
    with open(os.path.join(BASE, "results", "taskA_dev_tuning.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("top-5 parameter settings on DEV:")
    for r in rows[:5]:
        print("  ", r)


if __name__ == "__main__":
    main()
