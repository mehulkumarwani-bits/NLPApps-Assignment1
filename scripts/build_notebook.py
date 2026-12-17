"""
build_notebook.py - generates and EXECUTES NLPA1_PS4_Code_and_Output.ipynb
(all source code + live outputs), then exports it to HTML.
usage: python scripts/build_notebook.py
"""
import os

import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(BASE, "NLPA1_PS4_Code_and_Output.ipynb")

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell


def show_src(path):
    return code(f"from IPython.display import Code\nCode(filename={path!r}, language='python')")


cells = [
    md("# NLP Applications (AIMLCZG519) - Assignment 1, Problem Statement 4\n"
       "## Intelligent Spell Checker with Domain-Adaptive Grammar Correction - Code & Output\n"
       "This notebook contains **all source code** of the submission and the **executed output** of every "
       "experiment (Task A and Task B). Re-run top-to-bottom in the Virtual Lab after "
       "`pip install -r requirements.txt` and `python scripts/build_resources.py`.\n\n"
       "| Group number | 57 |\n|---|---|\n"
       "| Member 1 – Name / BITS ID | MEHUL KUMAR WANI / 2025aa05133 |\n| Member 2 – Name / BITS ID | S S RAMA KISHORE NAMALA / 2025aa05452 |\n"
       "| Member 3 – Name / BITS ID | VED PRAKASH / 2025aa05979 |\n| Member 4 – Name / BITS ID | AJAY KUMAR / 2024ab05288 |"),
    code("import os, sys, platform, csv, json\nimport pandas as pd\n"
         "os.chdir(os.path.abspath('.'))\nsys.path.insert(0, os.path.abspath('.'))\n"
         "pd.set_option('display.max_colwidth', 120); pd.set_option('display.width', 200)\n"
         "print('Python', platform.python_version(), '|', platform.platform())\n"
         "import flask, nltk, wordfreq\n"
         "print('Flask', flask.__version__, '| NLTK', nltk.__version__, '| wordfreq', __import__('importlib.metadata').metadata.version('wordfreq'))"),
    md("## 1. Source code\n### 1.1 Tokenizer"), show_src("spellcore/tokenizer.py"),
    md("### 1.2 Language resources (lexicon, phonetic index, n-gram counts)"), show_src("spellcore/resources.py"),
    md("### 1.3 Interpolated trigram language model"), show_src("spellcore/lm.py"),
    md("### 1.4 Channel (error) model - weighted Damerau-Levenshtein + phonetic"), show_src("spellcore/channel.py"),
    md("### 1.5 Candidate generation"), show_src("spellcore/candidates.py"),
    md("### 1.6 Intelligent spell checker (detection, ranking, decision)"), show_src("spellcore/checker.py"),
    md("### 1.7 Baseline (conventional dictionary + edit distance) and pyspellchecker"), show_src("spellcore/baseline.py"),
    md("### 1.8 Grammar checker (Task B)"), show_src("spellcore/grammar.py"),
    md("### 1.9 Domain-adaptive components and domain identification (Task B)"), show_src("spellcore/domain.py"),
    md("### 1.10 Metrics"), show_src("spellcore/metrics.py"),
    md("### 1.10b Embedding similarity (optional, evaluation only)"), show_src("spellcore/semantic.py"),
    md("### 1.11 Pipelines"), show_src("spellcore/pipeline.py"),
    md("### 1.12 Flask backend"), show_src("app.py"),
    md("### 1.13 Frontend (HTML / JavaScript)"),
    code("from IPython.display import Code\nCode(filename='templates/index.html', language='html')"),
    code("Code(filename='static/app.js', language='javascript')"),
    md("### 1.14 Datasets and evaluation scripts"), show_src("scripts/make_datasets.py"),
    show_src("scripts/tune_dev.py"), show_src("scripts/evaluate_task_a.py"), show_src("scripts/evaluate_task_b.py"),
    show_src("scripts/evaluate_products.py"), show_src("scripts/probe_limitations.py"),

    md("## 2. Resources"),
    code("from spellcore import resources\nlex, ph, lm = resources.load()\n"
         "print(f'lexicon: {len(lex):,} word forms | metaphone keys: {len(ph):,}')\n"
         "print(f\"LM tokens: {lm['N']:,} | bigrams: {len(lm['bi']):,} | trigrams(>=2): {len(lm['tri']):,}\")\n"
         "for w in ['recieve','teh','definately','receive','metformin','kubectl','async']:\n"
         "    print(f'{w:<12} in lexicon: {w in lex}')"),
    md("## 3. Task A - interactive examples (same engine as the web app)"),
    code("from spellcore import pipeline\nchk = pipeline.intelligent()\n"
         "demo = ['I will recieve the pakage tommorow morning.', 'Their going to the park after lunch.',\n"
         "        'She could not decide weather to go.', 'I would like a peace of cake.',\n"
         "        'I have thisidea for a project.', 'Call me on the fone tonite.',\n"
         "        'Satya Nadella spoke about Azure in Hyderabad.', 'The HbA1c test and the eGFR were normal.']\n"
         "for t in demo:\n    r = chk.check(t)\n    print('ORIGINAL :', t)\n    print('CORRECTED:', r['corrected'])\n"
         "    for x in r['tokens']:\n        if x['status'] in ('corrected','suggested','flagged'):\n"
         "            print(f\"   {x['type']:<9} {x['original']:<10} -> {x['suggestion']:<10} [{x['status']}] \"\n"
         "                  + ', '.join(f\"{c['word']}:{c['prob']:.3f}\" for c in x['candidates'][:4]))\n"
         "        elif x['status']=='protected': print(f\"   protected {x['original']} ({x['reason']})\")\n    print()"),
    md("### Ranking scores of one ambiguous word (`acress`)"),
    code("r = chk.check('The acress gave a stunning performance.')\n"
         "pd.DataFrame([t for t in r['tokens'] if t['type']][0]['candidates'])[['word','generator','ops','cost','channel','lm','score','prob']]"),
    md("## 4. Task A - datasets"),
    code("!python scripts/make_datasets.py\nA = pd.read_csv('data/taskA_eval.csv'); print(A.category.value_counts().to_dict())\nA"),
    md("## 5. Task A - parameter tuning on the DEV set only"),
    code("pd.read_csv('results/taskA_dev_tuning.csv').head(8)"),
    md("## 6. Task A - baseline vs proposed (evaluation set)"),
    code("!python scripts/evaluate_task_a.py > /dev/null\npd.read_csv('results/taskA_metrics.csv')"),
    code("from IPython.display import Image\nImage('results/taskA_comparison.png')"),
    code("pd.read_csv('results/taskA_per_category.csv').pivot(index='category', columns='system', values='sentence_accuracy')"),
    code("Image('results/taskA_per_category.png')"),
    md("### Ablation and confidence thresholds"),
    code("pd.read_csv('results/taskA_ablation.csv')"),
    code("pd.read_csv('results/taskA_thresholds.csv')"),
    md("### Per-sentence outputs and failure cases"),
    code("pd.read_csv('results/taskA_per_sentence.csv')[['id','category','original','Baseline_output','Proposed_output','Proposed_exact']]"),
    code("pd.read_csv('results/taskA_failures.csv')"),
    md("## 7. Task B - domain-adaptive spelling + grammar\n### Dataset\n"
       "No domain-corpus line shares a word 4-gram with any evaluation sentence (checked in `make_datasets.py`)."),
    code("B = pd.read_csv('data/taskB_eval.csv'); print(B.domain.value_counts().to_dict(), '| error tokens:', B.n_errors.sum()); B"),
    code("s1, s2h, s2s = pipeline.strategy1(), pipeline.strategy2('healthcare'), pipeline.strategy2('software')\n"
         "for _, row in B.iterrows():\n    s2 = s2h if row.domain=='healthcare' else s2s\n"
         "    print(row.id, row.original)\n    print('     S1:', s1.check(row.original)['corrected'])\n"
         "    print('     S2:', s2.check(row.original)['corrected'])"),
    md("### Strategy 1 vs Strategy 2 (and automatic domain identification)"),
    code("!python scripts/evaluate_task_b.py > /dev/null\npd.read_csv('results/taskB_metrics.csv')"),
    code("Image('results/taskB_strategies.png')"),
    md("### Embedding similarity probe (MiniLM): does cosine notice meaning-changing edits?"),
    code("pd.read_csv('results/taskB_semantic_probe.csv') if os.path.exists('results/taskB_semantic_probe.csv') else 'sentence-transformers not installed'"),
    md("### Choice of mu on the dev set (note: every mu >= 0.1 ties - the dev set cannot pick a value)"),
    code("pd.read_csv('results/taskB_dev_mu.csv')"),
    md("### Confidence-threshold analysis"),
    code("pd.read_csv('results/taskB_thresholds.csv')"),
    code("Image('results/taskB_thresholds.png')"),
    md("### Ablation of domain-adaptive components"), code("pd.read_csv('results/taskB_ablation.csv')"),
    md("### Domain identification"), code("pd.read_csv('results/taskB_domain_id.csv')"),
    md("### Per-sentence record (original, expected, generated, unnecessary modifications)"),
    code("pd.read_csv('results/taskB_per_sentence.csv')[['id','original','expected','S1_generated','S1_unnecessary_modifications','S2_generated','S2_unnecessary_modifications','S2_missed']]"),
    md("### Limitation probes (new limitations introduced by domain adaptation)"),
    code("!python scripts/probe_limitations.py > /dev/null\npd.read_csv('results/taskB_probes.csv')"),
    md("## 8. Existing products on the common subset"),
    code("!python scripts/evaluate_products.py > /dev/null\npd.read_csv('results/products_comparison.csv')"),
    code("pd.read_csv('results/products_per_sentence.csv')"),
    md("### LanguageTool matches (rule id, category, top replacement)"),
    code("pd.read_csv('results/products_languagetool_matches.csv') if os.path.exists('results/products_languagetool_matches.csv') else 'LanguageTool not available'"),
    md("## 9. Web application smoke test (Flask test client)"),
    code("import app as webapp\nc = webapp.app.test_client()\n"
         "r = c.post('/api/check', json={'text': 'Increase the does of insulin. Run npm install.', 'domain': 'auto', 'tau': 0.5})\n"
         "print(r.status_code, r.get_json()['corrected'], r.get_json()['domain'])"),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                              "language": "python"}})
print("executing notebook ...")
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": BASE}}).execute()
nbf.write(nb, NB)
html, _ = HTMLExporter(template_name="lab").from_notebook_node(nb)
with open(NB.replace(".ipynb", ".html"), "w") as f:
    f.write(html)
print("written", NB, "and .html")
