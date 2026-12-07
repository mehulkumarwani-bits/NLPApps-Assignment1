"""
metrics.py - token-level evaluation (input and gold are token-aligned 1:1).

For every WORD token (punctuation/numbers excluded):
    error      : original != expected
    flagged    : system marked the token (corrected, suggested or flagged)
    output     : token in the system's final text (original if not auto-corrected)

  Detection precision  P = TP / (TP + FP)      TP = error & flagged, FP = ~error & flagged
  Detection recall     R = TP / (TP + FN)      FN = error & ~flagged
  F1 = 2PR/(P+R)            F0.5 = 1.25PR/(0.25P+R)   (precision-weighted, GEC standard)
  Correction accuracy  CA  = #(error & output == expected) / #error
  Suggestion accuracy  SA  = #(error & flagged & top-1 suggestion == expected) / #TP
  False correction rate FCR = #(~error & output != original) / #(~error)
  Sentence accuracy    = #(sentences whose output == expected) / #sentences

Task B additionally:
  Terminology preservation TPR = #(protected term tokens left unchanged) / #protected term tokens
  Semantic preservation    SPR = #(sentences with NO meaning-altering edit) / #sentences
      an edit is meaning-altering if it (a) modifies a token that was already
      correct, or (b) turns an erroneous token into something other than the
      expected word. (Missed errors do not alter the writer's meaning.)
"""
from .tokenizer import tokenize


def _norm(s):
    return s.replace("’", "'")


def sentence_details(system, original, expected, protected_terms=()):
    res = system.check(original)
    gold = [t.text for t in tokenize(expected)]
    rows = []
    for r, g in zip(res["tokens"], gold):
        o = r["original"]
        if not o[0].isalpha():
            continue
        out = r["suggestion"] if r["status"] == "corrected" else o
        top = r.get("top_suggestion") or (r["suggestion"] if r["status"] == "corrected" else None)
        if top is None and r.get("candidates"):
            alt = [c for c in r["candidates"] if c.get("generator") != "keep-original"]
            top = alt[0]["word"] if alt else None
        rows.append({
            "orig": o, "gold": g, "out": out, "top": top,
            "error": _norm(o) != _norm(g),
            "flagged": r["status"] in ("corrected", "suggested", "flagged"),
            "changed": _norm(out) != _norm(o),
            "type": r.get("type"), "status": r["status"],
            "protected_term": o in protected_terms,
        })
    return res, rows


def aggregate(all_rows, sentences):
    tp = sum(r["error"] and r["flagged"] for r in all_rows)
    fp = sum((not r["error"]) and r["flagged"] for r in all_rows)
    fn = sum(r["error"] and not r["flagged"] for r in all_rows)
    n_err = sum(r["error"] for r in all_rows)
    n_ok = sum(not r["error"] for r in all_rows)
    corr = sum(r["error"] and _norm(r["out"]).lower() == _norm(r["gold"]).lower() for r in all_rows)
    sugg = sum(bool(r["error"] and r["flagged"] and r["top"]
                    and _norm(r["top"]).lower() == _norm(r["gold"]).lower()) for r in all_rows)
    false_corr = sum((not r["error"]) and r["changed"] for r in all_rows)
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F1 = 2 * P * R / (P + R) if P + R else 0.0
    F05 = 1.25 * P * R / (0.25 * P + R) if P + R else 0.0
    terms = [r for r in all_rows if r["protected_term"]]
    out = {
        "TP": tp, "FP": fp, "FN": fn, "errors": n_err, "correct_tokens": n_ok,
        "precision": P, "recall": R, "f1": F1, "f0.5": F05,
        "correction_accuracy": corr / n_err if n_err else 0.0,
        "suggestion_accuracy": sugg / tp if tp else 0.0,
        "false_correction_rate": false_corr / n_ok if n_ok else 0.0,
        "false_corrections": false_corr,
        "sentence_accuracy": sum(s["exact"] for s in sentences) / len(sentences),
        "semantic_preservation": sum(s["meaning_preserved"] for s in sentences) / len(sentences),
    }
    if terms:
        out["term_preservation"] = sum(not r["changed"] for r in terms) / len(terms)
    return out


def evaluate(system, dataset, terms_col=None):
    """dataset: list of dicts with 'original','expected' (+ optional protected terms column)."""
    all_rows, sentences = [], []
    for d in dataset:
        terms = tuple(t for t in (d.get(terms_col) or "").split(";") if t) if terms_col else ()
        res, rows = sentence_details(system, d["original"], d["expected"], terms)
        altering = [r for r in rows if r["changed"] and (not r["error"] or
                                                          _norm(r["out"]).lower() != _norm(r["gold"]).lower())]
        exact = all(_norm(r["out"]).lower() == _norm(r["gold"]).lower() for r in rows)
        sentences.append({**d, "generated": res["corrected"], "exact": exact,
                          "meaning_preserved": not altering,
                          "unnecessary_modifications": "; ".join(f"{r['orig']}->{r['out']}" for r in altering
                                                                 if not r["error"]),
                          "wrong_corrections": "; ".join(f"{r['orig']}->{r['out']} (exp {r['gold']})"
                                                         for r in altering if r["error"]),
                          "missed_errors": "; ".join(f"{r['orig']} (exp {r['gold']})" for r in rows
                                                     if r["error"] and not r["changed"]),
                          "detected": sum(r["error"] and r["flagged"] for r in rows),
                          })
        all_rows.extend(rows)
    return aggregate(all_rows, sentences), sentences, all_rows
