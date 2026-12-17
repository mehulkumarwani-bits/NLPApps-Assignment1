"""
tokenizer.py - span-preserving tokenizer used by every component.

Every token keeps its (start, end) character offsets so that corrections can be
written back into the ORIGINAL string without disturbing whitespace or
punctuation. Evaluation relies on the same tokenizer for the input sentence and
the gold correction, so token i of one aligns with token i of the other.
"""
import re
from dataclasses import dataclass

# Order matters: the first alternative that matches wins.
TOKEN_RE = re.compile(
    r"`[^`]+`"                                     # inline code  `npm install`
    r"|https?://\S+|www\.\S+"                      # URLs
    r"|[\w.+-]+@[\w-]+\.[\w.]+"                    # e-mail addresses
    r"|[A-Za-z][A-Za-z0-9]*(?:[_/'’.\-][A-Za-z0-9]+)*"  # words, it's, c/o, user_id, follow-up, os.path
    r"|\d+(?:[.,:]\d+)*[A-Za-z]*"                  # numbers / 500mg / 10:30
    r"|[^\sA-Za-z\d]"                              # any other single symbol
)

WORD_RE = re.compile(r"^[A-Za-z]+(?:['’][A-Za-z]+)?$")


@dataclass
class Token:
    text: str
    start: int
    end: int
    idx: int
    sent_initial: bool = False

    @property
    def is_word(self) -> bool:
        """Plain alphabetic word (optionally with one apostrophe)."""
        return bool(WORD_RE.match(self.text))


# Abbreviations whose full stop does NOT end a sentence: titles that precede a name and
# short forms that are followed by more of the same sentence (compared in lower case).
# Without this, "Dr. Ramesh" marked "Ramesh" as sentence-initial, which switched off the
# proper-noun protection in checker.protection_reason() and let it be "corrected" to "Games".
# "etc." is deliberately excluded because it often ends a sentence.
NON_FINAL_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "capt", "col", "gen", "lt", "sgt", "rev",
    "vs", "e.g", "i.e", "cf", "approx", "no", "fig", "dept", "inc", "ltd", "co",
}


def _ends_sentence(tokens, t):
    """True if token t ('.', '!' or '?') ends a sentence. `tokens` holds the tokens
    BEFORE t, so tokens[-1] is the word right before the punctuation mark.
    A '.' after a known abbreviation (Dr.) or a single capital initial (J. K. Rowling)
    does not end the sentence. Limitation: an abbreviation that really is sentence-final
    ("... Acme Inc. Ramesh joined") makes the next word look mid-sentence, which only
    makes it MORE protected - a safe failure."""
    if t.text in {"!", "?"}:
        return True
    if t.text != ".":
        return False
    prev = tokens[-1].text if tokens else ""
    if prev.lower() in NON_FINAL_ABBREV:
        return False
    if len(prev) == 1 and prev.isupper():   # name initials
        return False
    return True


def tokenize(text: str):
    """Return a list of Token objects with offsets and sentence-initial flags."""
    tokens, new_sentence = [], True
    for i, m in enumerate(TOKEN_RE.finditer(text)):
        t = Token(m.group(), m.start(), m.end(), i, sent_initial=False)
        if t.text[0].isalpha() or t.text[0].isdigit() or t.text[0] == "`":
            t.sent_initial = new_sentence
            new_sentence = False
        if _ends_sentence(tokens, t):
            new_sentence = True
        tokens.append(t)
    return tokens


def words(text: str):
    return [t.text for t in tokenize(text)]


def rebuild(text: str, tokens, replacements: dict) -> str:
    """Rebuild `text` replacing token idx -> new string (offset based)."""
    out, last = [], 0
    for t in tokens:
        if t.idx in replacements:
            out.append(text[last:t.start])
            out.append(replacements[t.idx])
            last = t.end
    out.append(text[last:])
    return "".join(out)


def match_case(src: str, new: str) -> str:
    """Transfer the casing pattern of `src` onto `new` (Recieve -> Receive)."""
    if not new:
        return new
    if src.isupper() and len(src) > 1:
        return new.upper()
    if src[0].isupper():
        return new[0].upper() + new[1:]
    return new
