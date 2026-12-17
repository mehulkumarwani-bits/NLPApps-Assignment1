"""
checker.py - the Intelligent (context-aware, noisy-channel) spell checker.

Pipeline for every token
------------------------
1. PROTECTION  : punctuation, numbers, URLs, e-mails, inline code, acronyms
                 (ALL-CAPS), alphanumerics (HbA1c, q6h), mixed-case terms
                 (iPhone, getUser), identifiers (user_id, os.path, c/o),
                 proper nouns (Capitalised, not sentence-initial, unknown in
                 lower case), user dictionary and (Strategy 2) domain lexicon.
2. DETECTION   : non-word  = token not in Hunspell-filtered lexicon
                 real-word = token in a confusion set / has frequent
                             edit-1 neighbours whose CONTEXT probability is higher
3. CANDIDATES  : edit-1, edit-2, phonetic (Metaphone), word-split  (candidates.py)
4. RANKING     : noisy channel with context
                    score(c) = log P(x|c) + W_LM * log P(context | c)
                 P(x|c)  weighted Damerau-Levenshtein channel  (channel.py)
                 P(ctx|c) interpolated trigram over l2 l1 c r1 r2 (lm.py)
                 The ORIGINAL token is always a competitor ("keep"), so the
                 system retains it when evidence for a change is weak.
5. DECISION    : posterior = softmax(scores);  apply if posterior(top) >= tau,
                 otherwise only SUGGEST (original retained).
"""
import json
import math
import os
import re
import time
from dataclasses import dataclass, field

from . import channel
from .candidates import generate, real_word_neighbours
from .channel import channel_prob
from .lm import NgramLM, lm_tokens_from, window_logprob, context_window
from .resources import RES_DIR, hunspell, load, normalize_lm_token
from .tokenizer import match_case, rebuild, tokenize


@dataclass
class Config:
    """Defaults below were selected by grid search on data/taskA_dev.csv (scripts/tune_dev.py)."""
    w_lm: float = 0.8             # weight of the context LM vs channel model
    keep_prior_oov: float = 0.02  # prior that an unknown token is actually valid
    keep_prior_cap: float = 0.30  # same prior for a Capitalised unknown token (likely a name)
    alpha_rw: float = 0.90        # prior that a real (dictionary) word is intended
    conf_channel: float = 0.6     # channel prob for confusion-set (homophone) swaps
    use_rw_edit1: bool = True     # also consider frequent edit-1 real words
    rw_edit1_penalty: float = 0.10  # extra prior penalty on edit-1 real-word swaps
    tau: float = 0.50             # confidence threshold to AUTO-apply a correction
    tau_rw: float = 0.60          # stricter threshold for real-word changes
    max_candidates: int = 9
    grammar: bool = False         # run the grammar component after spelling
    domain: str = "general"
    use_context: bool = True      # ablation: False -> unigram prior only (no context)
    use_realword: bool = True     # ablation: False -> no real-word error module
    use_protection: bool = True   # ablation: False -> no proper-noun/acronym heuristics


SPLIT_COST = 0.8   # edit cost of a missing space (cheaper than a full insertion of 1.0)


def _softmax(scores):
    """Turn log-scores into a probability distribution (max-shifted for numerical stability).
    The resulting 'posterior' of the best alternative is the confidence compared with tau."""
    m = max(scores)
    ex = [math.exp(s - m) for s in scores]
    z = sum(ex)
    return [e / z for e in ex]


class IntelligentSpellChecker:
    name = "Intelligent (noisy-channel + trigram context)"

    def __init__(self, config: Config = None, domain_profile=None, grammar_checker=None):
        self.cfg = config or Config()
        self.lex, self.phon, counts = load()
        self.lm = NgramLM(counts)
        self.hs = hunspell()
        self.profile = domain_profile           # Strategy 2 (None => general)
        if domain_profile is not None:
            self.lm = domain_profile.mixed_lm(self.lm)
        self.grammar = grammar_checker
        self.user_dict = set()
        self.confusion = {}
        with open(os.path.join(RES_DIR, "confusion_sets.json")) as f:
            for s in json.load(f)["sets"]:
                for w in s:
                    self.confusion.setdefault(w, set()).update(x for x in s if x != w)
        self._known_cache = {}

    # ------------------------------------------------------------------ lexicon
    def is_known(self, w):
        if w in self._known_cache:
            return self._known_cache[w]
        lw = w.lower().replace("’", "'")
        ok = lw in self.lex or self.hs.lookup(lw) or self.hs.lookup(w)
        if not ok and "-" in lw:
            ok = all(p and (p in self.lex or self.hs.lookup(p)) for p in lw.split("-"))
        self._known_cache[w] = bool(ok)
        return bool(ok)

    # ------------------------------------------------------------------ protection
    def protection_reason(self, tok):
        t = tok.text
        if t.startswith("`"):
            return "inline code"
        if t.startswith(("http", "www.")) or "@" in t:
            return "URL / e-mail"
        if not t[0].isalpha():
            return "number / symbol"
        if t.lower() in self.user_dict:
            return "user dictionary"
        if self.profile is not None:
            r = self.profile.protect(tok, self)
            if r:
                return r
        if not self.cfg.use_protection:
            return None
        if any(ch.isdigit() for ch in t):
            return "alphanumeric code"
        if len(t) >= 2 and t.isupper():
            return "acronym / abbreviation"
        if any(ch.isupper() for ch in t[1:]) and not t.isupper():
            return "mixed-case term"
        if re.search(r"[_./]", t):
            return "identifier / abbreviation"
        if t[0].isupper() and not tok.sent_initial and not self.is_known(t.lower()):
            return "proper noun"
        if t[0].isupper() and tok.sent_initial and not self.is_known(t.lower()) and self.hs.lookup(t):
            return "proper noun"
        return None

    # ------------------------------------------------------------------ scoring
    def _ctx_lp(self, lm_toks, i, cand):
        if not self.cfg.use_context:
            base = self.lm.g if hasattr(self.lm, "g") else self.lm
            return sum(math.log(max(base.p_uni(c), 1e-9)) for c in cand.split(" "))
        l2, l1, r1, r2 = context_window(lm_toks, i)
        if " " in cand:  # split candidate "a b"
            a, b = cand.split(" ", 1)
            return (math.log(self.lm.prob(a, l2, l1)) + math.log(self.lm.prob(b, l1, a))
                    + math.log(self.lm.prob(r1, a, b)))
        return window_logprob(self.lm, cand, l2, l1, r1, r2)

    def rank_nonword(self, x, lm_toks, i):
        """Rank correction candidates for an unknown token x at position i.

        Returns rows sorted by score, each with the channel probability, context
        log-probability, combined score and softmax posterior ('prob'); the UI shows them all.
        """
        cands = generate(x, self.lex, self.phon)
        if self.profile is not None:
            cands.update(self.profile.extra_candidates(x))
        rows = []
        xl = x.lower()
        for c, gen in cands.items():
            if " " in c:
                # word-split candidate ("alot" -> "a lot"): one space insertion, cost SPLIT_COST.
                # Read channel.BETA at call time so the dev-set grid search (tune_dev.py) applies here too.
                pch = math.exp(-channel.BETA * SPLIT_COST)
                info = {"cost": SPLIT_COST, "ops": ["space-insertion"], "phonetic": False}
            else:
                pch, info = channel_prob(xl, c)
            lp_ctx = self._ctx_lp(lm_toks, i, c)
            rows.append({"word": c, "generator": gen, "channel": pch, "lm": lp_ctx,
                         "score": math.log(pch) + self.cfg.w_lm * lp_ctx, **info})
        # the original token competes as "keep": an unknown word may still be valid (a name,
        # a new term). Its prior is small (0.02), larger for Capitalised tokens (0.30), and it
        # is scored with the same LM, so a token that fits its context well can survive.
        keep_ctx = self._ctx_lp(lm_toks, i, xl)
        kp = self.cfg.keep_prior_cap if (x[0].isupper() and x[1:].islower()) else self.cfg.keep_prior_oov
        rows.append({"word": xl, "generator": "keep-original", "channel": kp,
                     "lm": keep_ctx, "score": math.log(kp) + self.cfg.w_lm * keep_ctx,
                     "cost": 0.0, "ops": [], "phonetic": True})
        probs = _softmax([r["score"] for r in rows])
        for r, p in zip(rows, probs):
            r["prob"] = p
        rows.sort(key=lambda r: -r["score"])
        return rows

    def rank_realword(self, w, lm_toks, i):
        """Rank a DICTIONARY word against its plausible intended alternatives.

        Mays, Damerau & Mercer (1991) real-word model: the typed word is the intended one
        with prior alpha_rw (0.90); the remaining 1 - alpha_rw is shared among the
        alternatives. Alternatives come from confusion sets (their/there/they're, ...),
        from frequent edit-1 neighbours and, in Strategy 2, from the domain profile.
        The context LM must outweigh the strong prior before a change wins, which is why
        real-word changes also need the stricter tau_rw.
        """
        wl = w.lower()
        conf = self.confusion.get(wl, set())
        nb = real_word_neighbours(wl, self.lex) if self.cfg.use_rw_edit1 else set()
        if self.profile is not None:
            conf = conf | self.profile.extra_confusions(wl)
        alts = set(conf) | nb
        if not alts:
            return None
        n_alt = len(alts)
        rows = [{"word": wl, "generator": "keep-original", "channel": self.cfg.alpha_rw,
                 "lm": self._ctx_lp(lm_toks, i, wl), "cost": 0.0, "ops": [], "phonetic": True}]
        rows[0]["score"] = math.log(self.cfg.alpha_rw) + self.cfg.w_lm * rows[0]["lm"]
        for a in alts:
            if a in conf:
                pch, info, gen = self.cfg.conf_channel, {"cost": 0.0, "ops": ["confusion-set"],
                                                         "phonetic": True}, "confusion-set"
            else:
                pch, info = channel_prob(wl, a)
                pch *= self.cfg.rw_edit1_penalty
                gen = "edit-1 real word"
            # confusion-set members share the error mass equally; edit-1 words are
            # additionally penalised (they are far more numerous -> more false alarms)
            prior = (1 - self.cfg.alpha_rw) / (len(conf) if a in conf else n_alt)
            lp = self._ctx_lp(lm_toks, i, a)
            rows.append({"word": a, "generator": gen, "channel": pch, "lm": lp,
                         "score": math.log(prior) + math.log(pch) + self.cfg.w_lm * lp, **info})
        probs = _softmax([r["score"] for r in rows])
        for r, p in zip(rows, probs):
            r["prob"] = p
        rows.sort(key=lambda r: -r["score"])
        return rows

    # ------------------------------------------------------------------ main API
    def thresholds(self):
        tau, tau_rw = self.cfg.tau, self.cfg.tau_rw
        if self.profile is not None and self.profile.tau is not None:
            tau = max(tau, self.profile.tau)
            tau_rw = max(tau_rw, self.profile.tau_rw)
        return tau, tau_rw

    def check(self, text):
        """Check a (multi-sentence) text. Returns a JSON-serialisable dict:
        original / corrected text, spell-only text, one record per token (status, type,
        candidates with scores, confidence, reason), the domain and effective thresholds.

        Token status: ok | protected | corrected (auto-applied) | suggested (below tau,
        original kept) | flagged (non-word kept: no candidate or 'keep' won).
        """
        t0 = time.time()
        tokens = tokenize(text)
        lm_toks = lm_tokens_from(tokens)
        tau, tau_rw = self.thresholds()
        results, repl = [], {}  # repl: token index -> replacement text
        for tok in tokens:
            info = {"idx": tok.idx, "start": tok.start, "end": tok.end, "original": tok.text,
                    "status": "ok", "type": None, "suggestion": tok.text, "candidates": [],
                    "confidence": None, "reason": ""}
            reason = self.protection_reason(tok)
            if reason:
                if tok.text[0].isalpha():
                    info.update(status="protected", reason=reason)
                results.append(info)
                continue
            word = tok.text
            # non-word path: token not in the lexicon. Real-word path: plain alphabetic
            # dictionary word, not a mid-sentence Capitalised word (likely a name).
            if not self.is_known(word):
                rows = self.rank_nonword(word, lm_toks, tok.idx)
                info["type"] = "non-word"
                self._decide(info, rows, tau, word, kind="non-word")
            elif self.cfg.use_realword and re.fullmatch(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)?", word) and len(word) > 1 and not (word[0].isupper() and not tok.sent_initial):
                rows = self.rank_realword(word, lm_toks, tok.idx)
                if rows and rows[0]["word"] != word.lower():
                    info["type"] = "real-word"
                    self._decide(info, rows, tau_rw, word, kind="real-word")
            if info["status"] == "corrected":
                repl[tok.idx] = info["suggestion"]
                # feed the correction back into the context so the NEXT token is scored
                # against "the restaurant was" rather than "the resturant was"
                lm_toks[tok.idx] = normalize_lm_token(info["suggestion"].split(" ")[0])
            results.append(info)

        spell_corrected = rebuild(text, tokens, repl)
        grammar_edits = []
        if self.cfg.grammar and self.grammar is not None:
            grammar_edits = self.grammar.check(tokens, results, profile=self.profile)
            for g in grammar_edits:
                r = results[g["idx"]]
                r.update(type="grammar", rule=g["rule"], reason=g["message"],
                         candidates=[{"word": g["replacement"], "prob": g["confidence"], "score": 0,
                                      "generator": "grammar-rule", "channel": 1, "lm": 0, "ops": [g["rule"]],
                                      "cost": 0, "phonetic": False},
                                     {"word": r["suggestion"], "prob": 1 - g["confidence"], "score": 0,
                                      "generator": "keep-original", "channel": 1, "lm": 0, "ops": [],
                                      "cost": 0, "phonetic": True}],
                         confidence=round(g["confidence"], 3))
                if g["confidence"] >= tau:
                    r.update(status="corrected", suggestion=g["replacement"])
                    repl[g["idx"]] = g["replacement"]
                else:
                    r.update(status="suggested", suggestion=r["suggestion"])
        corrected = rebuild(text, tokens, repl)
        return {"original": text, "corrected": corrected, "spell_corrected": spell_corrected,
                "tokens": results, "domain": self.profile.name if self.profile else "general",
                "thresholds": {"tau": tau, "tau_rw": tau_rw}, "elapsed_ms": round(1000 * (time.time() - t0), 1)}

    def _decide(self, info, rows, tau, word, kind):
        """Three-way decision on ranked rows (updates info in place):
          retain   - "keep-original" is the top-scoring hypothesis (insufficient evidence)
          correct  - best alternative's posterior >= tau (auto-applied)
          suggest  - best alternative wins but posterior < tau (shown, original kept)
        """
        top = rows[0]
        best_alt = next((r for r in rows if r["generator"] != "keep-original"), None)
        info["candidates"] = [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
                              for r in rows[: self.cfg.max_candidates + 1]]
        if best_alt is None:
            info.update(status="flagged", confidence=0.0,
                        reason=f"{kind}: no candidate found - original retained")
            return
        conf = best_alt["prob"]
        info["confidence"] = round(conf, 4)
        sugg = match_case(word, best_alt["word"])
        if top["generator"] == "keep-original":
            info.update(status="flagged" if kind == "non-word" else "ok",
                        suggestion=word,
                        reason=f"{kind}: insufficient evidence (keep p={top['prob']:.2f}) - original retained")
            if kind == "real-word":
                info["type"] = None
        elif conf >= tau:
            info.update(status="corrected", suggestion=sugg,
                        reason=f"{kind}: '{word}' -> '{sugg}' (p={conf:.2f} >= tau={tau})")
        else:
            info.update(status="suggested", suggestion=word,
                        reason=f"{kind}: low confidence (p={conf:.2f} < tau={tau}) - suggestion only")
            info["top_suggestion"] = sugg

    def add_to_dictionary(self, word):
        self.user_dict.add(word.lower())
        self._known_cache.pop(word, None)
