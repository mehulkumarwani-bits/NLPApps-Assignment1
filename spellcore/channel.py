"""
channel.py - error (channel) model  P(x | w)  of the noisy channel.

Instead of a learned confusion matrix (not available offline) we use a
*weighted* Damerau-Levenshtein distance whose costs encode well-documented
typing / cognitive error patterns (Damerau 1964; Kernighan, Church & Gale 1990):

  substitution         1.00   (0.60 if keys are adjacent on QWERTY,
                               0.70 if vowel<->vowel, e.g. seperate->separate)
  insertion/deletion   1.00   (0.50 if it doubles/undoubles a letter,
                               e.g. occured->occurred, untill->until)
  transposition        0.70   (adjacent swap, e.g. teh->the, recieve->receive)

  P(x|w) = exp(-BETA * cost) * phonetic_bonus

The phonetic bonus (Metaphone/Soundex equality) models "sounds-like" errors
(fone->phone, nite->night) that plain edit distance under-rates.
"""
import math

import jellyfish

BETA = 3.2          # sharpness of the channel model (grid-searched on the dev set)
PHON_BONUS = 6.0    # multiplicative bonus when Metaphone codes are equal (~ one edit cheaper)

_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_POS = {ch: (r, c) for r, row in enumerate(_ROWS) for c, ch in enumerate(row)}
VOWELS = set("aeiou")


def keyboard_adjacent(a, b):
    if a not in _POS or b not in _POS:
        return False
    (r1, c1), (r2, c2) = _POS[a], _POS[b]
    return abs(r1 - r2) <= 1 and abs(c1 - c2) <= 1 and (a != b)


def sub_cost(a, b):
    if a == b:
        return 0.0
    if keyboard_adjacent(a, b):
        return 0.6
    if a in VOWELS and b in VOWELS:
        return 0.7
    return 1.0


def indel_cost(s, i, ch):
    """Cost of inserting/deleting `ch` next to position i of s (double letters cheap)."""
    if (i > 0 and s[i - 1] == ch) or (i + 1 < len(s) and s[i + 1] == ch):
        return 0.5
    return 1.0


def weighted_dl(x, w):
    """Weighted optimal-string-alignment Damerau-Levenshtein distance x -> w.
    Returns (cost, list_of_operation_names)."""
    n, m = len(x), len(w)
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    op = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0] = D[i - 1][0] + indel_cost(x, i - 1, x[i - 1])
        op[i][0] = "insertion"   # x has an extra character
    for j in range(1, m + 1):
        D[0][j] = D[0][j - 1] + indel_cost(w, j - 1, w[j - 1])
        op[0][j] = "deletion"    # x is missing a character
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best, bop = D[i - 1][j - 1] + sub_cost(x[i - 1], w[j - 1]), (
                "match" if x[i - 1] == w[j - 1] else "substitution")
            # x has an extra char -> the writer INSERTED it (we must delete)
            c = D[i - 1][j] + indel_cost(x, i - 1, x[i - 1])
            if c < best:
                best, bop = c, "insertion"
            # x is missing a char -> the writer DELETED it
            c = D[i][j - 1] + indel_cost(w, j - 1, w[j - 1])
            if c < best:
                best, bop = c, "deletion"
            if i > 1 and j > 1 and x[i - 1] == w[j - 2] and x[i - 2] == w[j - 1] and x[i - 1] != x[i - 2]:
                c = D[i - 2][j - 2] + 0.7
                if c < best:
                    best, bop = c, "transposition"
            D[i][j], op[i][j] = best, bop
    # back-trace operation names (error types the writer made)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        o = op[i][j]
        if o in ("match", "substitution"):
            if o == "substitution":
                ops.append(o)
            i, j = i - 1, j - 1
        elif o == "insertion":
            ops.append(o); i -= 1
        elif o == "deletion":
            ops.append(o); j -= 1
        elif o == "transposition":
            ops.append(o); i, j = i - 2, j - 2
        else:
            break
    return D[n][m], ops[::-1]


def dl_distance(a, b):
    """Plain (unweighted) Damerau-Levenshtein distance."""
    return jellyfish.damerau_levenshtein_distance(a, b)


def phonetic_match(a, b):
    return jellyfish.metaphone(a) == jellyfish.metaphone(b)


def channel_prob(x, w):
    """P(x | w) and an explanation dict."""
    x, w = x.lower(), w.lower()
    if x == w:
        return 1.0, {"cost": 0.0, "ops": [], "phonetic": True}
    cost, ops = weighted_dl(x, w)
    ph = phonetic_match(x, w)
    p = math.exp(-BETA * cost) * (PHON_BONUS if ph else 1.0)
    return min(p, 0.99), {"cost": round(cost, 2), "ops": ops, "phonetic": ph}
