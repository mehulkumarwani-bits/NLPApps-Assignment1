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


def tokenize(text: str):
    """Return a list of Token objects with offsets and sentence-initial flags."""
    tokens, new_sentence = [], True
    for i, m in enumerate(TOKEN_RE.finditer(text)):
        t = Token(m.group(), m.start(), m.end(), i, sent_initial=False)
        if t.text[0].isalpha() or t.text[0].isdigit() or t.text[0] == "`":
            t.sent_initial = new_sentence
            new_sentence = False
        if t.text in {".", "!", "?"}:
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
