"""
pipeline.py - factory functions that assemble the systems compared in the report.

    baseline()                 conventional dictionary + edit-distance checker
    intelligent()              Task A system (spelling only)
    strategy1()                Task B Strategy 1: general spelling + grammar
    strategy2(domain)          Task B Strategy 2: domain-adaptive spelling + grammar
    auto(text)                 Strategy 2 with automatic domain identification
"""
from .baseline import BaselineEditDistance, PySpellBaseline
from .checker import Config, IntelligentSpellChecker
from .domain import DomainClassifier, make_profile
from .grammar import GrammarChecker

_CACHE = {}


def baseline():
    return BaselineEditDistance()


def pyspell():
    return PySpellBaseline()


def intelligent(**cfg):
    return IntelligentSpellChecker(Config(**cfg))


def strategy1(**cfg):
    cfg.setdefault("grammar", True)
    return IntelligentSpellChecker(Config(**cfg), grammar_checker=GrammarChecker())


def strategy2(domain, profile_overrides=None, **cfg):
    cfg.setdefault("grammar", True)
    cfg.setdefault("domain", domain)
    prof = make_profile(domain, **(profile_overrides or {}))
    return IntelligentSpellChecker(Config(**cfg), domain_profile=prof, grammar_checker=GrammarChecker())


def classifier():
    if "clf" not in _CACHE:
        _CACHE["clf"] = DomainClassifier()
    return _CACHE["clf"]


class AutoDomainChecker:
    """Strategy 2 when the user does NOT specify the domain: the Naive Bayes
    domain classifier picks the profile per input text ('general' -> Strategy 1)."""
    name = "Strategy 2 (auto domain)"

    def __init__(self, **cfg):
        self.clf = classifier()
        self.systems = {"general": strategy1(**cfg),
                        "healthcare": strategy2("healthcare", **cfg),
                        "software": strategy2("software", **cfg)}

    def check(self, text):
        dom, post = self.clf.predict(text)
        res = self.systems[dom].check(text)
        res["domain"], res["domain_posterior"] = dom, {k: round(v, 3) for k, v in post.items()}
        return res


def auto(**cfg):
    return AutoDomainChecker(**cfg)
