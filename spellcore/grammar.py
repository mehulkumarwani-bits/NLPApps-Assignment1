"""
grammar.py - lightweight rule-based grammar checker (POS-tag driven).

Pipeline (Session 2, "Grammar Checking Techniques"):
    tokenisation -> POS tagging (NLTK averaged perceptron) -> rules -> suggestion

Error categories supported
  ART  : indefinite article  a / an          ("a apple" -> "an apple")
  SVA  : subject-verb agreement              ("He go" -> "He goes", "They was" -> "They were",
                                              "The patient have" -> "The patient has")
  MOD  : modal-verb form                     ("could of" -> "could have", "can goes" -> "can go")
  REP  : repeated word (flag only)           ("the the")

Domain hook: `profile.article_sound(word)` lets a domain profile override how
the first sound of a word is determined (initialisms such as MRI, HTTP, URL).

Rule confidences (0.90 / 0.80 / 0.65 / 0.30) are fixed, hand-set reliabilities, not
learned probabilities: high for patterns that are almost never valid English
("could of", "a apple"), lower for determiner+noun agreement (0.65) because it depends on
the POS tagger getting noun-vs-verb right, which fails on domain text (see failures S10,
S02 in the report). They are compared with the same tau as spelling edits, so at the
healthcare tau = 0.70 the 0.65 agreement rule only SUGGESTS.
"""
import nltk

from .tokenizer import match_case

AN_EXCEPTIONS = {"hour", "hours", "honest", "honestly", "honor", "honour", "heir", "herb", "hourly"}
A_EXCEPTIONS = {"one", "once", "user", "users", "unit", "union", "unique", "university", "uniform",
                "useful", "usual", "usually", "utility", "european", "euro", "unicorn", "ubiquitous",
                "usb", "use", "used", "usage", "uranium", "eulogy", "ewe", "unanimous", "uterus", "urine",
                "urinary", "ureter", "urea"}
SUBJ_3SG = {"he", "she", "it"}
SUBJ_PL = {"i", "you", "we", "they"}
MODALS = {"can", "could", "will", "would", "shall", "should", "may", "might", "must"}
IRREG_3SG = {"have": "has", "do": "does", "be": "is", "are": "is", "go": "goes"}
IRREG_BASE = {"has": "have", "does": "do", "is": "are", "goes": "go", "was": "were"}
SG_DETS = {"the", "a", "an", "this", "that", "each", "every", "my", "his", "her", "our", "your", "their"}


def to_3sg(v):
    lv = v.lower()
    if lv in IRREG_3SG:
        return IRREG_3SG[lv]
    if lv.endswith(("s", "x", "z", "ch", "sh", "o")):
        return lv + "es"
    if len(lv) > 1 and lv.endswith("y") and lv[-2] not in "aeiou":
        return lv[:-1] + "ies"
    return lv + "s"


def to_base(v):
    lv = v.lower()
    if lv in IRREG_BASE:
        return IRREG_BASE[lv]
    if lv.endswith("ies"):
        return lv[:-3] + "y"
    if lv.endswith(("sses", "xes", "zes", "ches", "shes", "oes")):
        return lv[:-2]
    if lv.endswith("s") and not lv.endswith("ss"):
        return lv[:-1]
    return lv


def general_article_sound(word):
    """General-purpose rule: decide 'an' if the word starts with a vowel letter
    (with a small list of pronunciation exceptions)."""
    w = word.lower()
    if w in AN_EXCEPTIONS:
        return "vowel"
    if w in A_EXCEPTIONS:
        return "consonant"
    return "vowel" if w[:1] in "aeiou" else "consonant"


class GrammarChecker:
    CATEGORIES = ["ART", "SVA", "MOD", "REP"]

    def __init__(self, enabled=("ART", "SVA", "MOD", "REP")):
        self.enabled = set(enabled)

    def check(self, tokens, results, profile=None):
        """Run the rules over the SPELL-CORRECTED tokens and return a list of edits
        {idx, replacement, rule, message, confidence}; checker.check() applies them.

        Grammar runs after spelling so that e.g. "an aple" is judged on "apple".
        Punctuation is dropped before tagging; idxs maps positions in the word sequence
        back to token indices so edits land on the right token.
        """
        words = [r["suggestion"] for r in results]
        idxs = [i for i, w in enumerate(words) if w and (w[0].isalnum() or w[0] == "`")]
        seq = [words[i] for i in idxs]
        if not seq:
            return []
        tags = [t for _, t in nltk.pos_tag(seq)]  # Penn Treebank tags (VBZ, VBP, NN, NNS, ...)
        edits = []

        def add(k, repl, rule, msg, conf):
            # record an edit for word k; no-op edits are dropped (REP is a flag, so it is kept)
            gi = idxs[k]
            if repl.lower() != words[gi].lower() or rule == "REP":
                edits.append({"idx": gi, "replacement": match_case(words[gi], repl), "rule": rule,
                              "message": msg, "confidence": conf})

        for k, w in enumerate(seq):
            lw = w.lower()
            nxt = seq[k + 1] if k + 1 < len(seq) else None
            prev = seq[k - 1].lower() if k > 0 else None
            # ---------------- ART
            if "ART" in self.enabled and lw in ("a", "an") and nxt and nxt[0].isalpha():
                sound = None
                if profile is not None:
                    sound = profile.article_sound(nxt)
                if sound is None:
                    sound = general_article_sound(nxt)
                want = "an" if sound == "vowel" else "a"
                if lw != want:
                    add(k, want, "ART", f"ART: use '{want}' before '{nxt}' ({sound} sound)", 0.90)
            # ---------------- MOD
            if "MOD" in self.enabled and lw in MODALS and nxt:
                if nxt.lower() == "of":
                    add(k + 1, "have", "MOD", f"MOD: '{w} of' -> '{w} have'", 0.90)
                elif tags[k + 1] == "VBZ" and nxt.lower() not in ("is", "has", "was"):
                    add(k + 1, to_base(nxt), "MOD", f"MOD: modal '{w}' takes the base form", 0.80)
            # ---------------- SVA (pronoun subject)
            if "SVA" in self.enabled and nxt and k + 1 < len(seq):
                nt, nl = tags[k + 1], nxt.lower()
                # "if he were", "I wish she were": subjunctive, so 'were' is correct there
                if lw in SUBJ_3SG and prev not in ("if", "wish", "that", "as"):
                    if nl == "were":
                        add(k + 1, "was", "SVA", f"SVA: '{w}' takes singular 'was'", 0.80)
                    elif nl == "don't":
                        add(k + 1, "doesn't", "SVA", f"SVA: '{w} doesn't'", 0.85)
                    elif nt == "VBP" or (nt == "VB" and nl not in MODALS):
                        add(k + 1, to_3sg(nxt), "SVA", f"SVA: 3rd-person singular subject '{w}'", 0.80)
                elif lw in SUBJ_PL:
                    if nl == "was" and lw != "i":
                        add(k + 1, "were", "SVA", f"SVA: '{w}' takes plural 'were'", 0.80)
                    elif nl == "is":
                        add(k + 1, "am" if lw == "i" else "are", "SVA", f"SVA: '{w}' + be", 0.85)
                    elif nl == "doesn't":
                        add(k + 1, "don't", "SVA", f"SVA: '{w} don't'", 0.85)
                    elif nt == "VBZ" and nl not in ("is", "was"):
                        add(k + 1, to_base(nxt), "SVA", f"SVA: plural subject '{w}' takes base form", 0.80)
                # ---------------- SVA (determiner + noun subject)
                # Only the noun directly before the verb is checked ("The patient have"); a
                # dependency parse would be needed for long subjects ("The results of the test is").
                elif tags[k] in ("NN", "NNS") and prev in SG_DETS | {"these", "those", "all", "many", "both"}:
                    if tags[k] == "NN" and prev not in ("these", "those", "all", "many", "both"):
                        if nt == "VBP" and nl not in MODALS:
                            add(k + 1, to_3sg(nxt), "SVA", f"SVA: singular subject '{w}'", 0.65)
                    elif tags[k] == "NNS" and nt == "VBZ":
                        add(k + 1, to_base(nxt), "SVA", f"SVA: plural subject '{w}'", 0.65)
            # ---------------- REP  ("had had" and "that that" can be grammatical, so excluded;
            # confidence 0.30 keeps it below any tau, i.e. always a suggestion only)
            if "REP" in self.enabled and nxt and lw == nxt.lower() and lw.isalpha() and lw not in ("had", "that"):
                add(k + 1, nxt, "REP", f"REP: repeated word '{nxt}' (consider deleting)", 0.30)
        return edits
