"""
evaluate_products.py - Task B Part 2: existing spelling/grammar-assistance products
evaluated on a COMMON SUBSET (the 24-sentence Task B evaluation set).

Products that could be run offline inside the lab / sandbox:
  * Hunspell (en_US, via spylls)  - engine of LibreOffice, Firefox, Chrome
  * pyspellchecker               - Norvig statistical checker
  * TextBlob                      - Norvig-style corrector
  * SymSpell (symspellpy)         - symmetric-delete checker, frequency ranked
  * autocorrect                   - frequency-based autocorrect
Each product is applied token-by-token with the same tokenizer, so that the same
metrics as Strategy 1 / Strategy 2 apply. (LanguageTool / Grammarly / MS Word
could not be executed here - see README & report: no Java download / no
network access to their servers; they need manual testing via their web UI.)
"""
import csv
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from spellcore import pipeline  # noqa: E402
from spellcore.metrics import evaluate  # noqa: E402
from spellcore.resources import hunspell  # noqa: E402
from spellcore.tokenizer import match_case, rebuild, tokenize  # noqa: E402


class TokenProduct:
    def __init__(self, name, fn, unknown=None):
        self.name, self.fn, self.unknown = name, fn, unknown

    def check(self, text):
        toks = tokenize(text)
        res, repl = [], {}
        for t in toks:
            r = {"idx": t.idx, "original": t.text, "status": "ok", "type": None, "suggestion": t.text}
            if t.text[0].isalpha() and t.text.replace("'", "").isalpha():
                w = t.text.lower()
                if self.unknown is None or self.unknown(t.text):
                    c = self.fn(w)
                    if c and c.lower() != w:
                        r.update(status="corrected", suggestion=match_case(t.text, c), type="spelling")
                        repl[t.idx] = r["suggestion"]
            res.append(r)
        return {"original": text, "corrected": rebuild(text, toks, repl), "tokens": res}


def products():
    out = {}
    hs = hunspell()
    out["Hunspell en_US (spylls)"] = TokenProduct(
        "Hunspell", lambda w: next(iter(hs.suggest(w)), None), unknown=lambda w: not hs.lookup(w))
    from spellchecker import SpellChecker
    sp = SpellChecker()
    out["pyspellchecker"] = TokenProduct("pyspellchecker", lambda w: sp.correction(w),
                                         unknown=lambda w: bool(sp.unknown([w.lower()])))
    from textblob import Word
    out["TextBlob"] = TokenProduct("TextBlob", lambda w: str(Word(w).correct()))
    try:
        import importlib.resources as ir
        from symspellpy import SymSpell, Verbosity
        sym = SymSpell(max_dictionary_edit_distance=2)
        sym.load_dictionary(str(ir.files("symspellpy") / "frequency_dictionary_en_82_765.txt"), 0, 1)

        def symfix(w):
            s = sym.lookup(w, Verbosity.TOP, max_edit_distance=2)
            return s[0].term if s else None
        out["SymSpell"] = TokenProduct("SymSpell", symfix)
    except Exception as e:  # pragma: no cover
        print("SymSpell unavailable:", e)
    from autocorrect import Speller
    spl = Speller(lang="en")
    out["autocorrect"] = TokenProduct("autocorrect", lambda w: spl(w))
    return out


def main():
    data = list(csv.DictReader(open(os.path.join(BASE, "data", "taskB_eval.csv"))))
    rows, per = [], {d["id"]: {"id": d["id"], "domain": d["domain"], "original": d["original"],
                               "expected": d["expected"]} for d in data}
    systems = dict(products())

    class Router:
        s = {d: pipeline.strategy2(d) for d in ("healthcare", "software")}
        dom = {d["original"]: d["domain"] for d in data}

        def check(self, t):
            return self.s[self.dom[t]].check(t)
    systems["Our Strategy 1 (general)"] = pipeline.strategy1()
    systems["Our Strategy 2 (domain-adaptive)"] = Router()
    for name, s in systems.items():
        m, sents, _ = evaluate(s, data, terms_col="protected_terms")
        rows.append({"product": name, **{k: round(m.get(k, 0), 4) for k in
                     ("correction_accuracy", "false_correction_rate", "term_preservation",
                      "semantic_preservation", "sentence_accuracy")}, "false_corrections": m["false_corrections"]})
        for d, s_ in zip(data, sents):
            per[d["id"]][name] = s_["generated"]
        print(rows[-1])
    with open(os.path.join(BASE, "results", "products_comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(BASE, "results", "products_per_sentence.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(per.values()))))
        w.writeheader()
        w.writerows(per.values())


if __name__ == "__main__":
    main()
