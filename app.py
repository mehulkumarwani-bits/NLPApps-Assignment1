"""
app.py - Flask backend of the Intelligent Spell Checker (Task A + Task B).

Run:   python app.py            ->  http://127.0.0.1:5000
       python app.py --port 8080 --host 0.0.0.0   (Virtual Lab / remote VM)

Endpoints
  GET  /                    web UI (templates/index.html + static/app.js)
  POST /api/check           {text, domain: auto|general|healthcare|software, tau, grammar}
  POST /api/finalize        {original, final, decisions[]}  -> logged to terminal + feedback file
  POST /api/dictionary      {word}                          -> add to user dictionary

The original and corrected text are printed on the server TERMINAL for every request.
"""
import argparse
import json
import os
import time

from flask import Flask, jsonify, render_template, request

from spellcore import pipeline
from spellcore.checker import Config, IntelligentSpellChecker
from spellcore.domain import make_profile
from spellcore.grammar import GrammarChecker

BASE = os.path.dirname(os.path.abspath(__file__))
FEEDBACK = os.path.join(BASE, "results", "user_feedback.jsonl")
app = Flask(__name__)
_checkers = {}
USER_DICT = set()

C = {"red": "\033[91m", "green": "\033[92m", "yellow": "\033[93m", "blue": "\033[94m", "end": "\033[0m",
     "bold": "\033[1m"}


def get_checker(domain, tau, grammar):
    """Return a (cached) checker for one (domain, tau, grammar) combination.

    Thresholds work exactly as in the evaluation scripts:
      * tau comes from the UI slider; real-word edits need max(tau, 0.6) (Config default).
      * A domain profile carries its own MINIMUM thresholds from domain.PROFILE_SETTINGS
        (healthcare 0.70 / 0.75, software 0.55 / 0.65). IntelligentSpellChecker.thresholds()
        applies max(slider, profile minimum), so the slider can make a domain stricter
        but never looser than its risk policy. The effective values are returned in
        res["thresholds"] and shown in the UI.
    Building a checker loads the LM (~seconds), so instances are cached per key.
    """
    key = (domain, tau, grammar)
    if key not in _checkers:
        cfg = Config(grammar=grammar, tau=tau, tau_rw=max(tau, 0.6))
        prof = None if domain == "general" else make_profile(domain)
        _checkers[key] = IntelligentSpellChecker(cfg, domain_profile=prof,
                                                 grammar_checker=GrammarChecker() if grammar else None)
    chk = _checkers[key]
    chk.user_dict |= USER_DICT  # words added via /api/dictionary apply to every checker
    return chk


def log_terminal(res):
    print(f"\n{C['bold']}{'=' * 78}{C['end']}")
    print(f"{C['bold']}[{time.strftime('%H:%M:%S')}] domain={res['domain']}  "
          f"tau={res['thresholds']['tau']}  time={res['elapsed_ms']} ms{C['end']}")
    print(f"{C['yellow']}ORIGINAL :{C['end']} {res['original']}")
    print(f"{C['green']}CORRECTED:{C['end']} {res['corrected']}")
    for t in res["tokens"]:
        if t["status"] in ("corrected", "suggested", "flagged"):
            cands = ", ".join(f"{c['word']}({c['prob']:.3f})" for c in t["candidates"][:4])
            col = C["red"] if t["type"] == "non-word" else C["blue"]
            print(f"   {col}{t['type']:<9}{C['end']} {t['original']:<15} -> {t['suggestion']:<15} "
                  f"[{t['status']}]  {cands}")
        elif t["status"] == "protected":
            print(f"   protected {t['original']:<15} ({t['reason']})")


@app.route("/")
def index():
    return render_template("index.html")


@app.post("/api/check")
def api_check():
    body = request.get_json(force=True)
    text = body.get("text", "")
    domain = body.get("domain", "auto")
    tau = float(body.get("tau", 0.5))
    grammar = bool(body.get("grammar", True))
    posterior = None
    if domain == "auto":
        domain, posterior = pipeline.classifier().predict(text)
        posterior = {k: round(v, 3) for k, v in posterior.items()}
    res = get_checker(domain, round(tau, 2), grammar).check(text)
    res["domain_posterior"] = posterior
    log_terminal(res)
    return jsonify(res)


@app.post("/api/finalize")
def api_finalize():
    body = request.get_json(force=True)
    print(f"\n{C['bold']}--- USER-REVIEWED RESULT ---{C['end']}")
    print(f"{C['yellow']}ORIGINAL :{C['end']} {body.get('original')}")
    print(f"{C['green']}FINAL    :{C['end']} {body.get('final')}")
    for d in body.get("decisions", []):
        print(f"   {d.get('action'):<9} {d.get('original')} -> {d.get('chosen')}")
    os.makedirs(os.path.dirname(FEEDBACK), exist_ok=True)
    with open(FEEDBACK, "a") as f:
        f.write(json.dumps({"time": time.time(), **body}) + "\n")
    return jsonify({"ok": True})


@app.post("/api/dictionary")
def api_dictionary():
    w = request.get_json(force=True).get("word", "").strip().lower()
    if w:
        USER_DICT.add(w)
        for chk in _checkers.values():
            chk.add_to_dictionary(w)
        print(f"   [dictionary] added '{w}'")
    return jsonify({"ok": True, "user_dictionary": sorted(USER_DICT)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args()
    print("Loading language resources (first run builds the cache, ~30 s) ...")
    get_checker("general", 0.5, True)
    pipeline.classifier()
    print(f"Ready -> http://{a.host}:{a.port}")
    app.run(host=a.host, port=a.port, debug=False)
