"""
build_resources.py - one-time setup: downloads NLTK data and builds the cached
lexicon / phonetic index / trigram LM in resources/cache (about 30 seconds).
"""
import os
import sys

import nltk

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

for pkg in ["brown", "reuters", "webtext", "nps_chat", "punkt", "punkt_tab", "stopwords",
            "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    ok = nltk.download(pkg, quiet=True)
    print(f"nltk {pkg:<32} {'ok' if ok else 'FAILED'}")

from spellcore import resources  # noqa: E402

resources.build_all()
print("Resources ready in", resources.CACHE)
