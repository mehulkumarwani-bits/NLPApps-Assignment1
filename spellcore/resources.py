"""
resources.py - builds and caches the language resources.

  * Lexicon      : 200k most frequent English word forms (wordfreq, built from
                   Wikipedia, subtitles, news, books, web text, Reddit, Twitter)
                   FILTERED through the Hunspell en_US dictionary, so frequent
                   web misspellings such as "teh"/"recieve" are NOT in the lexicon.
  * Unigram prior: P(w) from wordfreq (smooth, broad-coverage).
  * Context LM   : interpolated trigram model trained on NLTK corpora
                   (Brown, Reuters, Webtext, NPS chat ~ 3.4M tokens).
  * Phonetic idx : Metaphone code -> words (for phonetic candidate generation).

Everything is cached in resources/cache/*.pkl by `python scripts/build_resources.py`.
"""
import os
import pickle
import re
from collections import Counter, defaultdict

import jellyfish
from wordfreq import top_n_list, word_frequency

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(BASE, "resources")
CACHE = os.path.join(RES_DIR, "cache")
HUNSPELL_PATHS = [os.path.join(RES_DIR, "hunspell", "en_US"), "/usr/share/hunspell/en_US"]

_hunspell = None


def hunspell():
    """Lazily load the Hunspell en_US dictionary through spylls (pure Python)."""
    global _hunspell
    if _hunspell is None:
        from spylls.hunspell import Dictionary
        for p in HUNSPELL_PATHS:
            if os.path.exists(p + ".dic"):
                _hunspell = Dictionary.from_files(p)
                break
        else:
            raise FileNotFoundError("Hunspell en_US.dic/.aff not found - see README")
    return _hunspell


def normalize_lm_token(w: str) -> str:
    w = w.lower().replace("’", "'")
    if re.fullmatch(r"[\d.,:]+", w):
        return "<num>"
    return w


# --------------------------------------------------------------------------- lexicon
def build_lexicon(n=200_000):
    hs = hunspell()
    lex = {}
    for w in top_n_list("en", n):
        if not re.fullmatch(r"[a-z]+(?:'[a-z]+)?", w):
            continue
        if hs.lookup(w):
            lex[w] = word_frequency(w, "en")
    # a few closed-class words that wordfreq tokenises differently
    for w in ["i", "a"]:
        lex[w] = word_frequency(w, "en")
    return lex


def build_phonetic_index(lexicon, min_freq=1e-7):
    idx = defaultdict(list)
    for w, f in lexicon.items():
        if f >= min_freq and len(w) > 1:
            idx[jellyfish.metaphone(w)].append(w)
    return dict(idx)


# --------------------------------------------------------------------------- n-gram LM
def lm_sentences():
    """Yield tokenised, lower-cased sentences from the NLTK training corpora."""
    from nltk.corpus import brown, reuters, webtext, nps_chat
    for corp in (brown, reuters):
        for s in corp.sents():
            yield [normalize_lm_token(w) for w in s]
    from nltk.tokenize import word_tokenize
    for fid in webtext.fileids():
        for s in webtext.sents(fid):
            yield [normalize_lm_token(w) for w in s]
    for p in nps_chat.posts():
        yield [normalize_lm_token(w) for w in p]


def count_ngrams(sentences, min_tri=2):
    uni, bi, tri = Counter(), Counter(), Counter()
    for s in sentences:
        s = ["<s>", "<s>"] + s + ["</s>"]
        for i in range(2, len(s)):
            uni[s[i]] += 1
            bi[(s[i - 1], s[i])] += 1
            tri[(s[i - 2], s[i - 1], s[i])] += 1
        bi[("<s>", "<s>")] += 1
    tri = Counter({k: v for k, v in tri.items() if v >= min_tri})
    ctx1 = Counter()
    for (a, b), c in bi.items():
        ctx1[a] += c
    ctx2 = Counter()
    for (a, b, c), n in tri.items():
        ctx2[(a, b)] += n
    return {"uni": uni, "bi": bi, "tri": tri, "ctx1": ctx1, "ctx2": ctx2,
            "N": sum(uni.values())}


def build_all(verbose=True):
    os.makedirs(CACHE, exist_ok=True)
    if verbose:
        print("[1/3] building Hunspell-filtered frequency lexicon ...")
    lex = build_lexicon()
    if verbose:
        print(f"      lexicon size = {len(lex):,}")
        print("[2/3] building metaphone phonetic index ...")
    ph = build_phonetic_index(lex)
    if verbose:
        print("[3/3] counting n-grams on Brown+Reuters+Webtext+NPS chat ...")
    lm = count_ngrams(lm_sentences())
    if verbose:
        print(f"      tokens={lm['N']:,}  bigrams={len(lm['bi']):,}  trigrams(>=2)={len(lm['tri']):,}")
    with open(os.path.join(CACHE, "lexicon.pkl"), "wb") as f:
        pickle.dump({"lexicon": lex, "phonetic": ph}, f)
    with open(os.path.join(CACHE, "general_lm.pkl"), "wb") as f:
        pickle.dump(lm, f)
    return lex, ph, lm


_CACHE = {}


def load():
    """Load cached resources (building them on first use)."""
    if "lex" in _CACHE:
        return _CACHE["lex"], _CACHE["ph"], _CACHE["lm"]
    lp, gp = os.path.join(CACHE, "lexicon.pkl"), os.path.join(CACHE, "general_lm.pkl")
    if not (os.path.exists(lp) and os.path.exists(gp)):
        lex, ph, lm = build_all()
    else:
        with open(lp, "rb") as f:
            d = pickle.load(f)
        lex, ph = d["lexicon"], d["phonetic"]
        with open(gp, "rb") as f:
            lm = pickle.load(f)
    _CACHE.update(lex=lex, ph=ph, lm=lm)
    return lex, ph, lm
