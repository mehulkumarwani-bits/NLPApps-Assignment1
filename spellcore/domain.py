"""
domain.py - Task B domain-adaptive enhancements (Strategy 2).

Five complementary NLP techniques are combined in a DomainProfile:

 1. Terminology protection      domain lexicon + orthographic patterns
                                (dosages q6h/500mg, code identifiers, CLI flags,
                                file names, camelCase/snake_case)
 2. Domain-specific frequencies  an n-gram LM trained on a domain corpus and
                                linearly interpolated with the general LM
                                (P = mu*P_dom + (1-mu)*P_gen)  -> domain-aware
                                candidate ranking & real-word decisions
 3. Domain-lexicon candidates   misspelt domain terms (metfromin, kuberntes) get
                                the right candidate even if it is not in Hunspell
 4. Domain grammar rule          initialism-aware a/an (an MRI, an HTTP, a URL)
 5. Confidence thresholds        per-domain tau (risk-averse in healthcare)

DomainClassifier identifies the domain when the user does not specify it
(multinomial Naive Bayes over unigrams + lexicon-hit prior).
"""
import math
import os
import re
from collections import Counter

from .channel import dl_distance
from .lm import DomainMixLM, NgramLM
from .resources import RES_DIR, normalize_lm_token
from .tokenizer import words as tok_words

DOM_DIR = os.path.join(RES_DIR, "domain")

CODE_RE = re.compile(
    r"^(?:[a-z]+[A-Z]\w*"                 # camelCase
    r"|\w+_\w+"                           # snake_case
    r"|\w+\.(?:py|js|ts|json|yaml|yml|txt|md|sh|cfg|ini|toml|xml|html|css|java|cs)"  # file names
    r"|--?[a-z][\w-]*)$"                  # CLI flags
)
DOSE_RE = re.compile(r"^(?:q\d+h|\d+(?:\.\d+)?(?:mg|mcg|ml|g|units?|iu)|x\d+)$", re.I)

LETTER_VOWEL_SOUND = set("AEFHILMNORSX")   # letter NAMES that start with a vowel sound


def _read_list(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


def _corpus_sentences(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield [normalize_lm_token(w) for w in tok_words(line)]


def count_domain(path):
    uni, bi, tri = Counter(), Counter(), Counter()
    for s in _corpus_sentences(path):
        s = ["<s>", "<s>"] + s + ["</s>"]
        for i in range(2, len(s)):
            uni[s[i]] += 1
            bi[(s[i - 1], s[i])] += 1
            tri[(s[i - 2], s[i - 1], s[i])] += 1
    ctx1, ctx2 = Counter(), Counter()
    for (a, _), c in bi.items():
        ctx1[a] += c
    for (a, b, _), c in tri.items():
        ctx2[(a, b)] += c
    return {"uni": uni, "bi": bi, "tri": tri, "ctx1": ctx1, "ctx2": ctx2, "N": sum(uni.values())}


class DomainProfile:
    def __init__(self, name, lexicon_file, corpus_file, mu=0.35, tau=None, tau_rw=None,
                 protect_code=False, protect_dose=False, use_lexicon=True, use_lm=True,
                 use_article_rule=True):
        self.name = name
        self.terms = {t.lower() for t in _read_list(lexicon_file)} if use_lexicon else set()
        self.initialisms_as_words = set(_read_list(os.path.join(DOM_DIR, "initialisms.txt")))
        self.counts = count_domain(corpus_file)
        self.mu, self.tau, self.tau_rw = mu, tau, tau_rw
        self.protect_code, self.protect_dose = protect_code, protect_dose
        self.use_lm, self.use_article_rule = use_lm, use_article_rule
        # domain unigram mixed with the general wordfreq prior (add-one smoothed)
        V = len(self.counts["uni"]) + 1
        N = self.counts["N"]
        self._p_dom_uni = lambda w: (self.counts["uni"].get(w, 0) + 0.1) / (N + 0.1 * V * 50)

    # -------------------------------------------------- 1. protection
    def protect(self, tok, checker):
        t, lt = tok.text, tok.text.lower()
        if lt in self.terms:
            return f"{self.name} term"
        if self.protect_dose and DOSE_RE.match(t):
            return f"{self.name} dosage / frequency"
        if self.protect_code and CODE_RE.match(t):
            return f"{self.name} code identifier"
        return None

    # -------------------------------------------------- 2. domain LM
    def mixed_lm(self, general_lm):
        if not self.use_lm:
            return general_lm
        dom = NgramLM(self.counts, lambdas=(0.45, 0.35, 0.20),
                      unigram_fn=lambda w: 0.5 * self._p_dom_uni(w) + 0.5 * general_lm.p_uni(w))
        return DomainMixLM(general_lm, dom, mu=self.mu)

    # -------------------------------------------------- 3. extra candidates
    def extra_candidates(self, x):
        """Domain terms within Damerau-Levenshtein 2 of an unknown token become candidates
        (atorvastin -> atorvastatin, kubernets -> kubernetes): general lexicons lack them.

        Known risk (evaluation sentence H13): a CORRECT term that is missing from the lexicon
        but close to a listed one is "repaired" into it - prednisolone -> prednisone, a
        different drug. The lexicon has no way to tell a typo from a look-alike name; the
        proposed architecture therefore never auto-applies drug-to-drug edits.
        Length > 3 and alphabetic only: short abbreviations (qd/qid) are too close to each other.
        """
        xl = x.lower()
        return {t: "domain-lexicon" for t in self.terms
                if t.isalpha() and abs(len(t) - len(xl)) <= 2 and len(t) > 3 and dl_distance(t, xl) <= 2}

    def extra_confusions(self, w):
        return set()

    # -------------------------------------------------- 4. article rule
    def article_sound(self, word):
        if not self.use_article_rule:
            return None
        core = word.strip("`")
        if len(core) >= 2 and core.isupper() and core not in self.initialisms_as_words:
            return "vowel" if core[0] in LETTER_VOWEL_SOUND else "consonant"
        if core.lower() in ("url", "usb", "ui", "ux"):  # spelled letters when lower-cased too
            return "consonant"
        return None


PROFILE_SETTINGS = {
    # tau: auto-apply threshold.  Healthcare is risk-averse (wrong edit to a drug
    # or dose can harm a patient) -> higher threshold, more "suggest only".
    # These are MINIMUMS: checker.thresholds() uses max(requested tau, profile tau).
    # They are risk-policy choices, not tuned values; the evaluation shows their cost
    # (fewer automatic SVA fixes) and that 0.70 does NOT block the confident 0.74
    # prednisolone -> prednisone edit (taskB_thresholds.csv).
    # mu: domain-LM weight, see lm.DomainMixLM.
    "healthcare": dict(lexicon_file="healthcare_lexicon.txt", corpus_file="healthcare_corpus.txt",
                       mu=0.35, tau=0.70, tau_rw=0.75, protect_dose=True),
    "software": dict(lexicon_file="software_lexicon.txt", corpus_file="software_corpus.txt",
                     mu=0.35, tau=0.55, tau_rw=0.65, protect_code=True),
}


def make_profile(name, **overrides):
    s = dict(PROFILE_SETTINGS[name])
    s.update(overrides)
    s["lexicon_file"] = os.path.join(DOM_DIR, s["lexicon_file"])
    s["corpus_file"] = os.path.join(DOM_DIR, s["corpus_file"])
    return DomainProfile(name, **s)


# ===================================================================== domain identification
class DomainClassifier:
    """Multinomial Naive Bayes (add-1) over lower-cased CONTENT-word unigrams
    (stop-words removed) + a lexicon-hit bonus.
    Classes: healthcare, software, general (size-balanced Brown sample).
    Returns 'general' if the posterior of the best domain < min_conf."""

    def __init__(self, min_conf=0.6, lexicon_bonus=2.0, general_words=4000):
        from nltk.corpus import brown, stopwords
        try:
            self.stop = set(stopwords.words("english"))
        except LookupError:
            self.stop = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "is", "was", "for", "with"}
        self.min_conf, self.bonus = min_conf, lexicon_bonus
        docs, self.lex = {}, {}
        for d in ("healthcare", "software"):
            with open(os.path.join(DOM_DIR, f"{d}_corpus.txt")) as f:
                docs[d] = self._content(f.read())
            self.lex[d] = {t.lower() for t in _read_list(os.path.join(DOM_DIR, PROFILE_SETTINGS[d]["lexicon_file"]))}
        gen = " ".join(brown.words(categories=["news", "fiction", "lore", "hobbies"]))
        docs["general"] = self._content(gen)[:general_words]
        self.counts = {c: Counter(ws) for c, ws in docs.items()}
        self.totals = {c: sum(v.values()) for c, v in self.counts.items()}
        self.V = len(set().union(*[set(v) for v in self.counts.values()]))

    def _content(self, text):
        return [w.lower() for w in tok_words(text) if w[0].isalpha() and w.lower() not in self.stop]

    def predict(self, text):
        ws = self._content(text)
        scores = {}
        for c in self.counts:
            s = math.log(1 / 3)
            for w in ws:
                s += math.log((self.counts[c].get(w, 0) + 1) / (self.totals[c] + self.V))
                if c in self.lex and w in self.lex[c]:
                    s += self.bonus
            scores[c] = s
        m = max(scores.values())
        z = sum(math.exp(v - m) for v in scores.values())
        post = {c: math.exp(v - m) / z for c, v in scores.items()}
        best = max(post, key=post.get)
        if best != "general" and post[best] < self.min_conf:
            best = "general"
        return best, post
