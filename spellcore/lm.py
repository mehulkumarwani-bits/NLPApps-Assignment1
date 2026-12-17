"""
lm.py - interpolated trigram language model (Jelinek-Mercer interpolation).

    P_I(w | u, v) = l3 * C(u,v,w)/C(u,v) + l2 * C(v,w)/C(v) + l1 * P_uni(w)

P_uni comes from wordfreq (very large corpus => robust prior for rare words);
the bi/trigram statistics come from the NLTK training corpora. This is the
"interpolate a unigram and a bigram" idea from the Session-2 slides extended to
trigrams.

`DomainMixLM` linearly interpolates a general LM with a small domain LM
(Task B, Strategy 2):   P(w|h) = mu * P_dom(w|h) + (1 - mu) * P_gen(w|h)
"""
import math

from wordfreq import word_frequency

from .resources import normalize_lm_token

FLOOR = 1e-9  # probability floor for never-seen words


class NgramLM:
    """Interpolated trigram LM over pre-computed counts (see resources.py / domain.count_domain).

    counts keys: uni, bi, tri (n-gram -> count), ctx1 (v -> C(v,*)), ctx2 ((u,v) -> C(u,v,*)), N.
    lambdas = (l3, l2, l1) must sum to 1 so prob() stays a distribution. The unigram weight
    0.15 is deliberately non-trivial: the 3.5M-token training corpus has no trigram for most
    test contexts, and the wordfreq unigram is what keeps rare-but-valid words competitive.
    """

    def __init__(self, counts, lambdas=(0.55, 0.30, 0.15), unigram_fn=None):
        self.c = counts
        self.l3, self.l2, self.l1 = lambdas
        self.unigram_fn = unigram_fn  # domain LMs plug in a domain/general unigram mixture here

    def p_uni(self, w):
        if self.unigram_fn is not None:
            return self.unigram_fn(w)
        # sentence markers and <num> are not in wordfreq -> use corpus relative frequency
        if w in ("<s>", "</s>", "<num>") or not w[0].isalpha():
            return max(self.c["uni"].get(w, 0) / self.c["N"], FLOOR)
        return max(word_frequency(w, "en"), FLOOR)

    def prob(self, w, u, v):
        """P_I(w | u v): ML trigram and bigram estimates (0 if the context was never seen)
        interpolated with the unigram prior, which is never 0 thanks to FLOOR."""
        c = self.c
        p3 = 0.0
        c2 = c["ctx2"].get((u, v), 0)
        if c2:
            p3 = c["tri"].get((u, v, w), 0) / c2
        p2 = 0.0
        c1 = c["ctx1"].get(v, 0)
        if c1:
            p2 = c["bi"].get((v, w), 0) / c1
        return self.l3 * p3 + self.l2 * p2 + self.l1 * self.p_uni(w)


class DomainMixLM:
    """mu * P_domain + (1-mu) * P_general (both interpolated trigram models)."""

    def __init__(self, general: NgramLM, domain: NgramLM, mu=0.35):
        # mu = weight of the domain LM. The 12-sentence dev set only shows that mu > 0 is
        # needed (every mu >= 0.2 scores the same), so 0.35 is a judgement call that keeps
        # most of the weight on the far larger general model. See results/taskB_dev_mu.csv.
        self.g, self.d, self.mu = general, domain, mu

    def prob(self, w, u, v):
        return self.mu * self.d.prob(w, u, v) + (1 - self.mu) * self.g.prob(w, u, v)


def context_window(lm_tokens, i):
    """Left and right context (2 words each side) around position i."""
    padded = ["<s>", "<s>"] + lm_tokens + ["</s>", "</s>"]
    j = i + 2
    return padded[j - 2], padded[j - 1], padded[j + 1], padded[j + 2]


def window_logprob(lm, cand, l2, l1, r1, r2):
    """Sum of log-probs of every trigram that contains the candidate word:
       P(c|l2,l1) * P(r1|l1,c) * P(r2|c,r1)  - captures left AND right context."""
    lp = math.log(lm.prob(cand, l2, l1))
    lp += math.log(lm.prob(r1, l1, cand))
    if r1 != "</s>":
        lp += math.log(lm.prob(r2, cand, r1))
    return lp


def lm_tokens_from(tokens):
    """Map tokenizer tokens to LM vocabulary (lower-case, numbers -> <num>, backticks removed).
    The checker overwrites entries in this list as it corrects words, so later tokens are
    scored against the already-corrected left context."""
    return [normalize_lm_token(t.text.strip("`")) for t in tokens]
