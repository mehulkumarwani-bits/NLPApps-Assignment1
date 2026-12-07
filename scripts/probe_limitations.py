"""
probe_limitations.py - stress tests that look for NEW limitations introduced by
domain adaptation (not part of the scored evaluation set).
Output: results/taskB_probes.csv
"""
import csv
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from spellcore import pipeline  # noqa: E402

PROBES = [
    ("software", "The developer complained of left pain after typing.", "unchanged",
     "medical meaning inside a software text: domain LM over-trust"),
    ("software", "My left pain is worse after typing all day.", "unchanged",
     "medical meaning inside a software text: domain LM over-trust"),
    ("healthcare", "Pt said im feeling much better today.", "Pt said I'm feeling much better today.",
     "lexicon masking: 'im' = intramuscular abbreviation hides informal I'm"),
    ("healthcare", "Ask the pt to run npm install on the ward laptop.", "unchanged",
     "mixed-domain sentence: software term under healthcare profile"),
    ("software", "We need to cache the data to reduce the cost.", "unchanged",
     "cache vs cash: general LM prefers 'cash'"),
    ("software", "Run the tests and commit the canges to the brnach.", "Run the tests and commit the changes to the branch.",
     "domain LM rescues 'brnach'"),
    ("healthcare", "Patient was given 5 mg of warfrin.", "Patient was given 5 mg of warfarin.",
     "domain-lexicon candidate for misspelt drug"),
]


def main():
    s1 = pipeline.strategy1()
    s2 = {d: pipeline.strategy2(d) for d in ("healthcare", "software")}
    rows = []
    for dom, text, exp, note in PROBES:
        exp = text if exp == "unchanged" else exp
        o1, o2 = s1.check(text)["corrected"], s2[dom].check(text)["corrected"]
        rows.append({"profile": dom, "input": text, "expected": exp, "strategy1": o1, "strategy2": o2,
                     "S1_ok": o1 == exp, "S2_ok": o2 == exp, "what_it_tests": note})
        print(rows[-1])
    with open(os.path.join(BASE, "results", "taskB_probes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
