"""
baseline.py - CONVENTIONAL spell checkers used for comparison.

BaselineEditDistance  (primary baseline, our own implementation)
    Classic dictionary + edit-distance checker (Norvig 2007 style):
      * detection  : token not in dictionary  -> error   (non-word only)
      * candidates : dictionary words at Damerau-Levenshtein distance 1, else 2
      * ranking    : unigram frequency only (no context, no channel weights)
      * no protection of proper nouns / acronyms, no "keep original" option.

PySpellBaseline  (secondary reference)
    pyspellchecker library (Norvig algorithm with its own frequency list).
"""
from .candidates import edits1
from .resources import load, hunspell
from .tokenizer import match_case, rebuild, tokenize


class BaselineEditDistance:
    name = "Baseline (dictionary + edit distance)"

    def __init__(self):
        self.lex, _, _ = load()
        self.hs = hunspell()

    def known(self, w):
        lw = w.lower()
        return lw in self.lex or self.hs.lookup(lw)

    def correct_word(self, w):
        lw = w.lower()
        c1 = [c for c in edits1(lw) if c in self.lex]
        if c1:
            return c1, max(c1, key=lambda c: self.lex[c])
        c2 = {e2 for e in edits1(lw) for e2 in edits1(e) if e2 in self.lex}
        if c2:
            return list(c2), max(c2, key=lambda c: self.lex[c])
        return [], None

    def check(self, text):
        tokens = tokenize(text)
        results, repl = [], {}
        for t in tokens:
            info = {"idx": t.idx, "original": t.text, "status": "ok", "type": None,
                    "suggestion": t.text, "candidates": [], "start": t.start, "end": t.end}
            if t.text[0].isalpha() and not self.known(t.text):
                cands, best = self.correct_word(t.text)
                info["type"] = "non-word"
                info["candidates"] = [{"word": c, "prob": self.lex[c]} for c in
                                      sorted(cands, key=lambda c: -self.lex[c])[:6]]
                if best:
                    info.update(status="corrected", suggestion=match_case(t.text, best))
                    repl[t.idx] = info["suggestion"]
                else:
                    info["status"] = "flagged"
            results.append(info)
        return {"original": text, "corrected": rebuild(text, tokens, repl), "tokens": results}


class PySpellBaseline:
    name = "pyspellchecker (Norvig)"

    def __init__(self):
        from spellchecker import SpellChecker
        self.sp = SpellChecker()

    def check(self, text):
        tokens = tokenize(text)
        results, repl = [], {}
        for t in tokens:
            info = {"idx": t.idx, "original": t.text, "status": "ok", "type": None, "suggestion": t.text}
            w = t.text.lower()
            if t.text[0].isalpha() and t.text.isalpha() and w in self.sp.unknown([w]):
                best = self.sp.correction(w)
                info["type"] = "non-word"
                if best and best != w:
                    info.update(status="corrected", suggestion=match_case(t.text, best))
                    repl[t.idx] = info["suggestion"]
                else:
                    info["status"] = "flagged"
            results.append(info)
        return {"original": text, "corrected": rebuild(text, tokens, repl), "tokens": results}
