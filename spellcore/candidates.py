"""
candidates.py - candidate generation (Session 2: "Spellcheck candidate generation").

Four complementary generators:
  1. Edit distance 1  (insertion, deletion, substitution, transposition) ∩ lexicon
  2. Edit distance 2  (two edits)                                        ∩ lexicon
  3. Phonetic         (same Metaphone code, Damerau-Levenshtein <= 3)
  4. Word split       (run-on words: "thisidea" -> "this idea")

~80% of human typos are within distance 1 and ~98% within distance 2 (Damerau
1964), so 1+2 give high recall; 3 rescues pronunciation-driven errors; 4 handles
missing spaces.
"""
import jellyfish

from .channel import dl_distance

LETTERS = "abcdefghijklmnopqrstuvwxyz'"


def edits1(word):
    """All strings one Damerau edit away from `word` (Norvig 2007).

    The four operations are exactly the error types the assignment asks us to handle,
    seen from the correction side: the typo 'untill' is fixed by a DELETE, 'goverment'
    by an INSERT, 'definately' by a REPLACE, and 'recieve' by a TRANSPOSE.
    For a word of length n this yields ~54n+25 strings, most of them not words.
    """
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [L + R[1:] for L, R in splits if R]
    transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
    replaces = [L + c + R[1:] for L, R in splits if R for c in LETTERS]
    inserts = [L + c + R for L, R in splits for c in LETTERS]
    return set(deletes + transposes + replaces + inserts)


def edits2(word):
    return {e2 for e1 in edits1(word) for e2 in edits1(e1)}


def generate(word, lexicon, phonetic_index, max_ed2_len=15, min_split_freq=1e-6):
    """Return dict cand -> generator label for a (lower-cased) non-word.

    The label records WHICH generator first proposed the candidate; it is shown in the UI
    and used in the ablation. Ranking is done later in checker.py, so generators favour
    recall (many candidates) and leave precision to the noisy-channel + LM score.
    """
    w = word.lower()
    out = {}
    e1 = edits1(w)
    for c in e1:
        if c in lexicon:
            out[c] = "edit-1"
    # edit-2 grows quadratically (~(54n)^2 strings), so it is skipped for very long tokens
    if len(w) <= max_ed2_len:
        for c in {e2 for e in e1 for e2 in edits1(e)}:
            if c in lexicon and c not in out and c != w:
                out[c] = "edit-2"
    # phonetic: same Metaphone key ("fone" ~ "phone"); the DL <= 3 cap stops it proposing
    # unrelated words that merely sound alike
    for c in phonetic_index.get(jellyfish.metaphone(w), []):
        if c not in out and c != w and dl_distance(c, w) <= 3:
            out[c] = "phonetic"
    # split: run-on words. Both halves must be reasonably frequent and single letters are
    # only allowed for "a"/"i", otherwise almost any word splits into junk ("t his").
    for i in range(1, len(w)):
        a, b = w[:i], w[i:]
        if (a in lexicon and b in lexicon and lexicon[a] > min_split_freq
                and lexicon[b] > min_split_freq and (len(a) > 1 or a in ("a", "i"))
                and len(b) > 1):
            out[a + " " + b] = "split"
    return out


def real_word_neighbours(word, lexicon, min_freq=3e-5):
    """Edit-distance-1 real words (frequent ones only) for real-word checking.

    Every dictionary word is a potential real-word error, so the alternatives are limited to
    frequent neighbours (min_freq) - rare neighbours would add false alarms and almost never
    be the intended word."""
    return {c for c in edits1(word.lower())
            if c in lexicon and c != word.lower() and lexicon[c] >= min_freq}
