# NLP Applications (AIMLCZG519) – Assignment 1, Problem Statement 4
## Intelligent Spell Checker with Domain-Adaptive Grammar Correction

Web-based spell checker (Flask + HTML/JS) with noisy-channel candidate ranking, trigram context,
real-word error detection, terminology protection and confidence-gated corrections (Task A), extended
with a rule-based grammar checker and domain-adaptive correction for **healthcare** and **software
documentation** (Task B).

### 1. Quick start (BITS Prayogshala Virtual Lab / any Linux, macOS or Windows machine)
```bash
cd NLPApps-Assignment1
python3 -m venv .venv && source .venv/bin/activate        # optional
pip install -r requirements.txt
python scripts/build_resources.py     # downloads NLTK data, builds resources/cache (~30 s, once)
python app.py                         # http://127.0.0.1:5000
python app.py --host 0.0.0.0 --port 8080    # if the lab VM is reached from another browser
```
Requirements: Python ≥ 3.9, ~400 MB RAM, internet only for the one-time `pip` / NLTK download.
The Hunspell en_US dictionary is bundled in `resources/hunspell/` (no system package needed).
*If NLTK downloads are blocked by a proxy that NLTK refuses, set `NLTK_ALLOW_PROXIED_URLOPEN=1`.*

Reproduce **all** experiments: `bash run_all.sh` (outputs in `results/`).

Optional evaluation extras (the scripts skip them if missing):
* `sentence-transformers` – MiniLM embedding similarity (downloads ~90 MB once; pulls PyTorch).
* `language_tool_python` + **Java ≥ 17** – runs LanguageTool *locally* for the product comparison (downloads ~260 MB once).
* `playwright` + `playwright install chromium` – PDF export and screenshots.

Products that cannot be scripted (Grammarly, MS Word): paste each sentence of `data/taskB_eval.csv` into the
product, accept its suggestions, and paste the result into `results/manual_products_template.csv`. The next
`python scripts/evaluate_products.py` scores every fully filled column with the same metrics.

### 2. Using the web app
1. Type/paste text (several sentences) or pick a sample; choose the domain (auto / general / healthcare / software) and threshold τ.
   Domain profiles enforce a **minimum** τ (healthcare 0.70, software 0.55): the slider can make them stricter, not looser.
   The effective thresholds are shown above the results.
2. **Check text** – errors are highlighted (red non-word, blue real-word, green grammar, amber low-confidence, dotted = protected term).
3. Click a word → ranked candidates with P(x|w), context log-probability, score and posterior → **Accept**, **Reject**, click a row to **select an alternative**, or **Add to dictionary**.
4. Original and corrected text are shown on the page **and printed in the terminal**; **Finalize & log** prints the user-reviewed text and stores decisions in `results/user_feedback.jsonl` (committed with one sample entry, from the session in screenshot 05).

### 3. Repository layout
| Path | Content |
|---|---|
| `app.py`, `templates/`, `static/` | Flask backend, HTML / JavaScript / CSS frontend |
| `spellcore/tokenizer.py` | span-preserving tokenizer |
| `spellcore/resources.py` | lexicon (wordfreq ∩ Hunspell), Metaphone index, n-gram counts |
| `spellcore/lm.py` | interpolated trigram LM; domain-mixture LM |
| `spellcore/channel.py` | weighted Damerau-Levenshtein channel model + phonetic bonus |
| `spellcore/candidates.py` | edit-1/2, phonetic, split candidates |
| `spellcore/checker.py` | intelligent checker: protection, detection, ranking, decision |
| `spellcore/baseline.py` | conventional dictionary + edit-distance baseline; pyspellchecker wrapper |
| `spellcore/grammar.py` | grammar checker (ART, SVA, MOD, REP) |
| `spellcore/domain.py` | domain profiles (lexicon, domain LM, candidates, article rule, thresholds), Naive Bayes domain classifier |
| `spellcore/metrics.py`, `spellcore/pipeline.py` | metrics; system factories |
| `spellcore/semantic.py` | optional MiniLM sentence-embedding similarity (evaluation only) |
| `resources/` | confusion sets, domain lexicons & development corpora, initialisms, Hunspell dictionary |
| `data/` | labelled datasets: `taskA_eval.csv` (45), `taskA_dev.csv` (24), `taskB_eval.csv` (28), `taskB_dev.csv` (12) |
| `scripts/` | dataset creation, tuning, evaluations, screenshots, notebook / report builders |
| `results/` | all metrics CSVs and charts |
| `screenshots/` | application workflow, domain corrections, failure cases, terminal |
| `docs/` | architecture and pipeline diagrams (Graphviz sources + PNG) |
| `NLPA1_PS4_Code_and_Output.(pdf/html/ipynb)` | all code with executed output |
| `NLPA1_PS4_Technical_Report.(pdf/html)` | technical report |

### 4. Headline results
| | Correction acc. | False corr. rate | F1 (detection) |
|---|---|---|---|
| Task A baseline (dict + edit distance) | 61.4% | 4.0% | 0.667 |
| Task A proposed | **84.1%** | **0.0%** | **0.909** |

| Task B (28 sentences, 19 error tokens) | Correction acc. | False corr. rate | Term preservation | Semantic preservation |
|---|---|---|---|---|
| Strategy 1 – general | 52.6% | 4.8% | 86.8% | 67.9% |
| Strategy 2 – domain-adaptive | **73.7%** | **0.4%** | **98.1%** | **96.4%** |
| LanguageTool (local, for reference) | 63.2% | 4.8% | 77.4% | 57.1% |
| Grammarly (manual, for reference)\* | 68.4% | 2.8% | 88.7% | 78.6% |

\* Token-aligned scoring counts the 7 sentences Grammarly re-punctuated or rephrased as unchanged; counted by hand it corrects 17/19 error tokens (89.5%) but also rewrites domain terms (dockerd → Docker, hx → history) and changes meaning in H08 (patients → patient). See report Section 7.3.

With only 19 error tokens, one token ≈ 5 percentage points, so read only the large Strategy 1 → 2 gap as robust.
The Task B domain corpora were cleaned of every line sharing a word 4-gram with an evaluation sentence
(`make_datasets.py` enforces this). That cleaning lowered Strategy 2 from the 84.2% reported earlier.
