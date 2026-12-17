#!/usr/bin/env bash
# Reproduces every result of the submission (about 10-15 minutes on a laptop CPU).
# Optional extras (skipped gracefully if missing): sentence-transformers (embedding
# similarity), language_tool_python + Java >= 17 (LanguageTool comparison),
# playwright + chromium (PDF export).
set -e
cd "$(dirname "$0")"
pip install -r requirements.txt
python scripts/build_resources.py      # NLTK data + lexicon / trigram-LM cache
python scripts/make_datasets.py        # labelled CSV datasets + 4-gram leakage check vs domain corpora
python scripts/tune_dev.py             # parameter grid search on the DEV set (~3 min)
python scripts/evaluate_task_a.py      # Task A: baseline vs proposed, ablation, thresholds
python scripts/evaluate_task_b.py      # Task B: Strategy 1 vs 2, thresholds, ablation, domain-ID, embeddings
python scripts/probe_limitations.py    # Task B: new-limitation probes
python scripts/evaluate_products.py    # Task B.2: LanguageTool + spelling libraries (+ manual template)
python scripts/build_notebook.py       # code + output notebook -> .ipynb/.html
python scripts/export_pdf.py           # notebook -> PDF (needs playwright + chromium)
python scripts/build_report.py         # technical report -> .html/.pdf (needs playwright + chromium)
echo "Done. Start the web app with:  python app.py   (http://127.0.0.1:5000)"
