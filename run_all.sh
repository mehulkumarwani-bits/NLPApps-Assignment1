#!/usr/bin/env bash
# Reproduces every result of the submission (about 10 minutes on a laptop CPU).
set -e
cd "$(dirname "$0")"
pip install -r requirements.txt
python scripts/build_resources.py      # NLTK data + lexicon / trigram-LM cache
python scripts/make_datasets.py        # labelled CSV datasets
python scripts/tune_dev.py             # parameter grid search on the DEV set (~3 min)
python scripts/evaluate_task_a.py      # Task A: baseline vs proposed, ablation, thresholds
python scripts/evaluate_task_b.py      # Task B: Strategy 1 vs 2, thresholds, ablation, domain-ID
python scripts/probe_limitations.py    # Task B: new-limitation probes
python scripts/evaluate_products.py    # Task B.2: existing products on the common subset
python scripts/build_notebook.py       # code + output notebook -> .ipynb/.html
python scripts/export_pdf.py           # notebook -> PDF (needs playwright + chromium)
echo "Done. Start the web app with:  python app.py   (http://127.0.0.1:5000)"
