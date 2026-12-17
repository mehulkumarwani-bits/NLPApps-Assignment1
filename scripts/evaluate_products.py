"""
evaluate_products.py - Task B Part 2: existing spelling/grammar-assistance products
evaluated on a COMMON SUBSET (the full Task B evaluation set, data/taskB_eval.csv).

Spelling AND grammar product (run automatically, offline):
  * LanguageTool (open-source grammar + spelling checker, the engine behind the
    languagetool.org web service) - run through language_tool_python, which downloads
    the LanguageTool server once and runs it LOCALLY (needs Java >= 17). No text is
    sent to an external service.
Spelling-only libraries:
  * Hunspell (en_US, via spylls)  - engine of LibreOffice, Firefox, Chrome
  * pyspellchecker               - Norvig statistical checker
  * TextBlob                      - Norvig-style corrector
  * SymSpell (symspellpy)         - symmetric-delete checker, frequency ranked
  * autocorrect                   - frequency-based autocorrect
Manually tested products (Grammarly, MS Word / Editor, ...):
  results/manual_products_template.csv has one row per evaluation sentence. Paste each
  sentence into the product, accept every suggestion it makes, and paste the resulting
  text into the "<Product> output" column. Filled columns are scored here with the same
  metrics; empty columns are skipped (and reported as "not tested").

Each product is mapped onto the same tokenizer so that the token-level metrics used for
Strategy 1 / Strategy 2 apply unchanged.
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


class LanguageToolProduct:
    """LanguageTool (local server) mapped onto our tokens.

    A LanguageTool match is a character span + ranked replacements. To keep the metrics
    token-aligned:
      * span covers exactly ONE word token and the top replacement is ONE word
        -> applied as a correction of that token (what "accept suggestion" would do);
      * anything else (multi-word rewrites, punctuation/style hints)
        -> the covered word tokens are marked 'suggested' (counts for detection, text unchanged)
           and the match is counted in self.unaligned so the report can state how many.
    """

    def __init__(self):
        import language_tool_python
        # local server; LanguageTool is downloaded to ~/.cache/language_tool_python on first use
        self.tool = language_tool_python.LanguageTool("en-US")
        self.unaligned = 0
        self.rule_log = []  # (sentence, flagged text, rule id, category, top replacement)

    def check(self, text):
        toks = tokenize(text)
        res = [{"idx": t.idx, "original": t.text, "status": "ok", "type": None, "suggestion": t.text}
               for t in toks]
        repl = {}
        for m in self.tool.check(text):
            start, end = m.offset, m.offset + m.error_length
            covered = [t for t in toks if t.start < end and t.end > start and t.text[0].isalpha()]
            top = m.replacements[0] if m.replacements else None
            self.rule_log.append((text, text[start:end], m.rule_id, m.category, top))
            if not covered:
                continue
            if len(covered) == 1 and top and " " not in top.strip() and top.strip():
                t = covered[0]
                res[t.idx].update(status="corrected", suggestion=top.strip(),
                                  type="grammar" if m.category != "TYPOS" else "spelling")
                repl[t.idx] = top.strip()
            else:
                self.unaligned += 1
                for t in covered:
                    if res[t.idx]["status"] == "ok":
                        res[t.idx].update(status="suggested", type=m.category)
        return {"original": text, "corrected": rebuild(text, toks, repl), "tokens": res}

    def close(self):
        self.tool.close()


class ManualProduct:
    """Scores outputs that were produced by hand in a product's own UI (e.g. Grammarly).

    The pasted output must keep the same word tokens as the input (one-for-one edits);
    sentences whose token count changed cannot be aligned and are kept unchanged + counted.
    """

    def __init__(self, outputs):
        self.outputs = outputs  # original sentence -> pasted product output
        self.unaligned = 0

    def check(self, text):
        toks = tokenize(text)
        out = self.outputs.get(text, "").strip() or text
        otoks = tokenize(out)
        res = [{"idx": t.idx, "original": t.text, "status": "ok", "type": None, "suggestion": t.text}
               for t in toks]
        if len(otoks) != len(toks):
            self.unaligned += 1
            return {"original": text, "corrected": out, "tokens": res}
        for t, o in zip(toks, otoks):
            if t.text != o.text:
                res[t.idx].update(status="corrected", suggestion=o.text, type="manual")
        return {"original": text, "corrected": out, "tokens": res}


MANUAL_TEMPLATE = os.path.join(BASE, "results", "manual_products_template.csv")
MANUAL_PRODUCTS = ("Grammarly", "MS Word Editor")


def manual_products(data):
    """Create the template on first run; afterwards return ManualProduct for filled columns."""
    if not os.path.exists(MANUAL_TEMPLATE):
        with open(MANUAL_TEMPLATE, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "domain", "original", "expected"]
                       + [f"{p} output" for p in MANUAL_PRODUCTS] + ["notes"])
            for d in data:
                w.writerow([d["id"], d["domain"], d["original"], d["expected"]] + [""] * (len(MANUAL_PRODUCTS) + 1))
        print("wrote", MANUAL_TEMPLATE, "- fill it in by hand to score Grammarly / MS Word")
        return {}
    rows = list(csv.DictReader(open(MANUAL_TEMPLATE)))
    out = {}
    for p in MANUAL_PRODUCTS:
        col = f"{p} output"
        filled = {r["original"]: r[col] for r in rows if r.get(col, "").strip()}
        if len(filled) == len(data):
            out[f"{p} (manual)"] = ManualProduct(filled)
        elif filled:
            print(f"{p}: only {len(filled)}/{len(data)} rows filled - skipped until complete")
    return out


def products():
    out = {}
    try:
        out["LanguageTool (local server)"] = LanguageToolProduct()
    except Exception as e:  # Java missing or download blocked -> documented as 'not tested'
        print("LanguageTool unavailable:", e)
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
    systems.update(manual_products(data))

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
                      "semantic_preservation", "sentence_accuracy", "precision", "recall")},
                     "false_corrections": m["false_corrections"],
                     # matches/sentences that could not be aligned 1:1 with our tokens (0 = all scored)
                     "unaligned": getattr(s, "unaligned", 0)})
        for d, s_ in zip(data, sents):
            per[d["id"]][name] = s_["generated"]
        print(rows[-1])
    # LanguageTool rule log: which rules fired on which words (used in report 7.3)
    lt = systems.get("LanguageTool (local server)")
    if lt is not None:
        with open(os.path.join(BASE, "results", "products_languagetool_matches.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sentence", "flagged_text", "rule_id", "category", "top_replacement"])
            seen = set()
            for r in lt.rule_log:  # evaluate() runs each sentence once, but dedupe defensively
                if r not in seen:
                    seen.add(r)
                    w.writerow(r)
        lt.close()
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
