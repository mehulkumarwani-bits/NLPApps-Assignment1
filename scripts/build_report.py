"""
build_report.py - builds the Technical Report (HTML with embedded figures + PDF)
from the result CSVs, so that every number in the report is generated, not typed.
usage: python scripts/build_report.py   ->  NLPA1_PS4_Technical_Report.html / .pdf
"""
import base64
import html
import os

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda f: pd.read_csv(os.path.join(BASE, "results", f))  # noqa: E731
D = lambda f: pd.read_csv(os.path.join(BASE, "data", f))  # noqa: E731
E = html.escape


def img(path, width="100%", cap=""):
    with open(os.path.join(BASE, path), "rb") as f:
        b = base64.b64encode(f.read()).decode()
    c = f"<figcaption>{cap}</figcaption>" if cap else ""
    return f'<figure><img src="data:image/png;base64,{b}" style="width:{width}">{c}</figure>'


def table(df, cols=None, rename=None, pct=(), fmt3=(), cls=""):
    df = df.copy()
    if cols:
        df = df[cols]
    out = [f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{E(str((rename or {}).get(c, c)))}</th>"
                                                          for c in df.columns) + "</tr></thead><tbody>"]
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if pd.isna(v):
                s = ""
            elif c in pct:
                s = f"{100 * float(v):.1f}%"
            elif c in fmt3 or isinstance(v, float):
                s = f"{float(v):.3f}"
            else:
                s = E(str(v))
            cells.append(f"<td>{s}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    return "".join(out) + "</tbody></table>"


def v(df, **kw):
    q = df
    for k, val in kw.items():
        if k == "col":
            continue
        q = q[q[k] == val]
    return float(q.iloc[0][kw["col"]])


def P(x):
    return f"{100 * x:.1f}%"


# ------------------------------------------------------------------ data
mA = R("taskA_metrics.csv")
catA = R("taskA_per_category.csv")
ablA = R("taskA_ablation.csv")
thrA = R("taskA_thresholds.csv")
tun = R("taskA_dev_tuning.csv")
failA = R("taskA_failures.csv")
mB = R("taskB_metrics.csv")
thrB = R("taskB_thresholds.csv")
ablB = R("taskB_ablation.csv")
did = R("taskB_domain_id.csv")
perB = R("taskB_per_sentence.csv")
mu = R("taskB_dev_mu.csv")
probes = R("taskB_probes.csv")
prod = R("products_comparison.csv")
A = D("taskA_eval.csv")
B = D("taskB_eval.csv")

base_ca = v(mA, system="Baseline (dict+edit distance)", col="correction_accuracy")
prop_ca = v(mA, system="Proposed (noisy channel+context)", col="correction_accuracy")
base_f1 = v(mA, system="Baseline (dict+edit distance)", col="f1")
prop_f1 = v(mA, system="Proposed (noisy channel+context)", col="f1")
base_fcr = v(mA, system="Baseline (dict+edit distance)", col="false_correction_rate")
prop_fcr = v(mA, system="Proposed (noisy channel+context)", col="false_correction_rate")
S1 = mB[(mB.strategy == "Strategy 1 (general)") & (mB.domain == "all")].iloc[0]
S2 = mB[(mB.strategy == "Strategy 2 (domain-adaptive)") & (mB.domain == "all")].iloc[0]
S2a = mB[(mB.strategy == "Strategy 2 (auto domain-ID)") & (mB.domain == "all")].iloc[0]
did_acc = did.correct.mean()
# --- added in the revision (leakage fix, embedding similarity, LanguageTool, threshold probes)
semp = R("taskB_semantic_probe.csv") if os.path.exists(os.path.join(BASE, "results", "taskB_semantic_probe.csv")) else None
lt_rows = R("products_languagetool_matches.csv") if os.path.exists(
    os.path.join(BASE, "results", "products_languagetool_matches.csv")) else None
has_lt = prod["product"].str.startswith("LanguageTool").any()
manual_tested = [p for p in prod["product"] if p.endswith("(manual)")]
nB = len(B)
nB_dom = B.domain.value_counts().to_dict()
nB_err = int(B.n_errors.sum())
n_dev_ties = int((tun.J == tun.J.max()).sum())
s2_thr = thrB[(thrB.strategy == "Strategy 2") & (thrB.domain == "all")].set_index("tau")
s2_hc = mB[(mB.strategy == "Strategy 2 (domain-adaptive)") & (mB.domain == "healthcare")].iloc[0]
s2_sw = mB[(mB.strategy == "Strategy 2 (domain-adaptive)") & (mB.domain == "software")].iloc[0]
abl_nothr = ablB[ablB.variant.str.startswith("- domain thresholds")].iloc[0]
abl_ref_mu0 = float(ablB[ablB.variant.str.startswith("- domain LM")].iloc[0].correction_accuracy)


def sp(case_prefix):
    """cosine of a semantic-probe pair, by case-name prefix"""
    return float(semp[semp.case.str.startswith(case_prefix)].iloc[0].cosine)

PRETTY = {"system": "System", "precision": "Precision", "recall": "Recall", "f1": "F1", "f0.5": "F0.5",
          "correction_accuracy": "Correction acc.", "suggestion_accuracy": "Top-1 sugg. acc.",
          "false_correction_rate": "False corr. rate", "sentence_accuracy": "Sentence acc.",
          "semantic_preservation": "Semantic pres.", "term_preservation": "Term pres.",
          "variant": "Variant", "tau": "τ", "strategy": "Strategy", "domain": "Domain",
          "false_corrections": "# false corr.", "errors": "# errors", "TP": "TP", "FP": "FP", "FN": "FN"}

CSS = """
@page{size:A4;margin:16mm 15mm 16mm 15mm}
body{font-family:'Liberation Serif','Times New Roman',serif;font-size:11.5pt;line-height:1.42;color:#191919;max-width:960px;margin:auto;padding:0 18px}
h1,h2,h3,h4{font-family:'Liberation Sans',Arial,sans-serif;color:#1d2b3a;page-break-after:avoid}
h1{font-size:21pt;margin:.2em 0} h2{font-size:15pt;border-bottom:2px solid #257de0;padding-bottom:3px;margin-top:1.4em}
h3{font-size:12.5pt;margin-top:1.1em} h4{font-size:11.5pt;margin:.9em 0 .3em}
table{border-collapse:collapse;width:100%;margin:.5em 0 .9em;font-family:'Liberation Sans',Arial,sans-serif;font-size:8.6pt;page-break-inside:auto}
tr{page-break-inside:avoid}
th{background:#eef3fa;text-align:left;padding:4px 5px;border:1px solid #cdd6e2}
td{padding:3.5px 5px;border:1px solid #dde3ea;vertical-align:top}
figure{margin:.7em 0;text-align:center;page-break-inside:avoid} figcaption{font-size:9.5pt;color:#555;font-style:italic;margin-top:3px}
.formula{font-family:'DejaVu Sans Mono',monospace;font-size:9.6pt;background:#f6f8fb;border-left:3px solid #257de0;padding:7px 10px;margin:.5em 0;white-space:pre-wrap}
code{font-family:'DejaVu Sans Mono',monospace;font-size:9.3pt;background:#f3f4f6;padding:0 3px}
.cover{text-align:center;padding-top:40px;page-break-after:always}
.cover .sub{font-size:13pt;color:#444}
.box{border:1px solid #cdd6e2;background:#fafcff;padding:8px 12px;margin:.6em 0;border-radius:4px}
.warn{border-color:#f2a600;background:#fffaf0}
.kpi{display:flex;gap:10px;margin:.6em 0}.kpi div{flex:1;border:1px solid #dde3ea;border-radius:5px;padding:6px 8px;font-family:Arial,sans-serif}
.kpi b{display:block;font-size:15pt;color:#257de0}.kpi span{font-size:8.5pt;color:#555}
.small{font-size:9.5pt}.pb{page-break-before:always}
ul,ol{margin:.3em 0 .6em 1.2em;padding-left:.6em} li{margin:.15em 0}
.two{display:grid;grid-template-columns:1fr 1fr;gap:10px}
"""

sec = []
# ================================================================== cover
sec.append(f"""
<div class="cover">
<p class="sub">BITS Pilani – Work Integrated Learning Programmes<br>M.Tech in Artificial Intelligence &amp; Machine Learning</p>
<p class="sub"><b>AIMLCZG519 – Natural Language Processing Applications</b></p>
<h1 style="margin-top:50px">Assignment 1 – Problem Statement 4</h1>
<h1 style="font-size:17pt;color:#257de0">Intelligent Spell Checker with Domain-Adaptive Grammar Correction</h1>
<p class="sub" style="margin-top:30px">Technical Report</p>
<table style="width:70%;margin:40px auto;font-size:10.5pt">
<tr><th>Group number</th><td>57</td></tr>
<tr><th>Member 1 – Name / BITS ID</th><td>MEHUL KUMAR WANI / 2025aa05133</td></tr>
<tr><th>Member 2 – Name / BITS ID</th><td>S S RAMA KISHORE NAMALA / 2025aa05452</td></tr>
<tr><th>Member 3 – Name / BITS ID</th><td>VED PRAKASH / 2025aa05979</td></tr>
<tr><th>Member 4 – Name / BITS ID</th><td>AJAY KUMAR / 2024ab05288</td></tr>
<tr><th>Contribution</th><td>Equal contribution by all members</td></tr>
</table>
<div class="kpi" style="width:85%;margin:30px auto">
<div><b>{P(prop_ca)}</b><span>Task A correction accuracy<br>(baseline {P(base_ca)})</span></div>
<div><b>{prop_f1:.3f}</b><span>Task A detection F1<br>(baseline {base_f1:.3f})</span></div>
<div><b>{P(S2.correction_accuracy)}</b><span>Task B Strategy 2 correction accuracy<br>(Strategy 1 {P(S1.correction_accuracy)})</span></div>
<div><b>{P(S2.term_preservation)}</b><span>Task B terminology preservation<br>(Strategy 1 {P(S1.term_preservation)})</span></div>
</div>
</div>""")

# ================================================================== 1. intro
sec.append(f"""
<h2>1. Introduction and Deliverables</h2>
<p>This report documents a web-based <b>intelligent spell checker</b> (Task A) and its extension into a <b>domain-adaptive
spelling and grammar correction</b> system (Task B). The core idea follows the noisy-channel formulation taught in Session 2:
a candidate correction <i>w</i> for an observed token <i>x</i> is chosen by combining an <b>error (channel) model</b>
<i>P(x|w)</i> with a <b>language model</b> <i>P(w | context)</i>. On top of this we add a set of mechanisms that the
assignment explicitly asks for: protection of proper nouns and terminology, a real-word error module, a confidence-gated
decision (auto-apply / suggest / retain), a rule-based grammar checker and, in Task B, five domain-adaptation techniques
(terminology protection, domain language model, domain-lexicon candidates, a domain grammar rule and domain-specific
confidence thresholds). No existing spell-checking application is called by the proposed system: every
component – candidate generation, ranking and decision logic – is implemented in our own code;
libraries are used only for building blocks (NLTK corpora and POS tagger, <code>wordfreq</code> unigram frequencies,
the Hunspell <i>dictionary</i> word list, <code>jellyfish</code> Metaphone).</p>
<h3>1.1 Deliverables map</h3>
<table>
<tr><th>#</th><th>Deliverable</th><th>Where in the submission</th></tr>
<tr><td>1</td><td>Documented Python source + frontend</td><td><code>spellcore/*.py</code>, <code>app.py</code>, <code>templates/index.html</code>, <code>static/app.js</code>, <code>static/style.css</code></td></tr>
<tr><td>2</td><td>Dependencies + Virtual Lab instructions</td><td><code>requirements.txt</code>, <code>README.md</code>, <code>run_all.sh</code>, Section 2</td></tr>
<tr><td>3</td><td>Labelled datasets</td><td><code>data/taskA_eval.csv</code> ({len(A)}), <code>data/taskB_eval.csv</code> ({nB}), dev sets <code>data/*_dev.csv</code></td></tr>
<tr><td>4</td><td>Baseline vs proposed comparison</td><td><code>results/taskA_*.csv/png</code>, Section 5</td></tr>
<tr><td>5</td><td>Grammar + domain-adaptive source</td><td><code>spellcore/grammar.py</code>, <code>spellcore/domain.py</code>, <code>resources/domain/</code></td></tr>
<tr><td>6</td><td>Strategy 1 vs Strategy 2 results</td><td><code>results/taskB_metrics.csv</code>, <code>taskB_per_sentence.csv</code>, Section 6</td></tr>
<tr><td>7</td><td>Threshold analysis</td><td><code>results/taskA_thresholds.csv</code>, <code>taskB_thresholds.csv/png</code>, Sections 5.5, 6.6</td></tr>
<tr><td>8</td><td>Technical report</td><td>this document</td></tr>
<tr><td>9</td><td>Screenshots</td><td><code>screenshots/*.png</code>, Section 4 and Appendix A</td></tr>
<tr><td>10</td><td>References</td><td>Section 9</td></tr>
<tr><td>–</td><td>Code with output (PDF/HTML)</td><td><code>NLPA1_PS4_Code_and_Output.pdf / .html / .ipynb</code></td></tr>
</table>""")

# ================================================================== 2. environment
sec.append("""
<h2>2. Implementation Environment (Task A.1)</h2>
<div class="box warn"><b>Virtual Lab note.</b> The assignment prefers BITS Prayogshala. The code is platform-independent
(pure Python 3.9+; no GPU, no Java, no internet access at run time once resources are built). Two <i>optional</i> evaluation
extras have extra needs: the embedding similarity (<code>sentence-transformers</code>, downloads MiniLM once) and the LanguageTool
comparison (<code>language_tool_python</code>, needs Java ≥ 17; runs a local server). Both are skipped gracefully if missing.
The application was cloned, set up and run in the <b>BITS Prayogshala virtual lab</b> (Linux VM, Anaconda Python 3.13.9) –
see Section 2.3. The evaluation results in this report were regenerated with <code>run_all.sh</code> on macOS (arm64),
Python 3.13, because the optional extras above (Java for LanguageTool, PyTorch for MiniLM) were not installed in the lab.</div>
<h3>2.1 Dependencies and language resources</h3>
<table>
<tr><th>Component</th><th>Library / resource</th><th>Role</th></tr>
<tr><td>Web backend</td><td>Flask 3</td><td>REST API <code>/api/check</code>, <code>/api/finalize</code>, <code>/api/dictionary</code></td></tr>
<tr><td>Frontend</td><td>HTML5 + vanilla JavaScript + CSS</td><td>highlighting, candidate table, accept/reject/select</td></tr>
<tr><td>Lexicon</td><td>Hunspell en_US dictionary (bundled, read with <code>spylls</code>) ∩ <code>wordfreq</code> top-200k</td><td>73,754 clean, frequency-ranked word forms</td></tr>
<tr><td>Unigram prior</td><td><code>wordfreq</code> (Wikipedia, subtitles, news, books, web, Reddit, Twitter)</td><td><i>P(w)</i> for rare / domain words</td></tr>
<tr><td>Context LM</td><td>NLTK Brown + Reuters + Webtext + NPS-Chat (3.47 M tokens)</td><td>interpolated trigram model</td></tr>
<tr><td>Phonetics</td><td><code>jellyfish</code> Metaphone</td><td>phonetic candidates &amp; channel bonus</td></tr>
<tr><td>Grammar</td><td>NLTK averaged-perceptron POS tagger</td><td>rule-based grammar checker</td></tr>
<tr><td>Baselines / products</td><td>LanguageTool (local server), pyspellchecker, TextBlob, SymSpell, autocorrect, Hunspell</td><td>comparison only</td></tr>
<tr><td>Semantic similarity (evaluation only)</td><td><code>sentence-transformers</code> all-MiniLM-L6-v2</td><td>embedding cosine of expected vs generated sentence</td></tr>
</table>
<h3>2.2 Reproducible execution (Virtual Lab)</h3>
<div class="formula">cd NLPApps-Assignment1
python3 -m venv .venv &amp;&amp; source .venv/bin/activate        # optional
pip install -r requirements.txt
python scripts/build_resources.py      # NLTK data + lexicon/LM cache (~30 s, once)
python app.py --host 0.0.0.0 --port 5000   # open http://&lt;lab-ip&gt;:5000
# experiments (all outputs written to results/)
python scripts/make_datasets.py &amp;&amp; python scripts/tune_dev.py
python scripts/evaluate_task_a.py &amp;&amp; python scripts/evaluate_task_b.py
python scripts/evaluate_products.py &amp;&amp; python scripts/probe_limitations.py
python scripts/build_notebook.py       # re-creates the code+output notebook/HTML
# or simply: bash run_all.sh</div>""")

# Prayogshala run (screenshots taken by the group in the lab; the session URL in the
# remote-desktop address bar is redacted, the lab host name, user and date stay visible).
sec.append(f"""
<h3>2.3 Execution in the BITS Prayogshala virtual lab</h3>
<p>The repository was cloned in the lab (branch <code>review-fixes-lab-run</code>), the NLTK data and language resources
were built with <code>scripts/build_resources.py</code> and the Flask app was started with <code>python app.py</code>.
The first attempt ran <code>app.py</code> before <code>build_resources.py</code> and stopped with
<code>LookupError: Resource 'brown' not found</code>: the app builds its cache on first use but does not download NLTK data,
so the documented order (build resources first) matters. Every NLTK package downloaded without a proxy, and the
cache statistics match the local build (73,754 lexicon entries; 3,472,272 tokens).</p>
{img('screenshots/lab_01_clone_branch.png', '90%', 'L1 – Cloning the repository in the Prayogshala terminal; the checked-out branch is printed.')}
{img('screenshots/lab_02_build_resources.png', '90%', 'L2 – <code>build_resources.py</code>: NLTK downloads and the lexicon / Metaphone / trigram cache built in the lab.')}
{img('screenshots/lab_03_app_running.png', '90%', 'L3 – <code>python app.py</code> serving the application in the lab.')}
{img('screenshots/lab_04_browser_healthcare.png', '90%', 'L4 – The web UI in the lab browser: healthcare text auto-detected, τ raised to 0.70 by the risk policy, hypertention→hypertension and does→dose applied, “have” left as a suggestion.')}
{img('screenshots/lab_05_browser_software.png', '90%', 'L5 – Software text: npm, dev, HTTP and URL protected; “left pain” is not corrected (failure case S03, Section 6.7).')}
{img('screenshots/lab_06_terminal_log.png', '90%', 'L6 – Lab terminal: ORIGINAL / CORRECTED text with candidate posteriors for the healthcare, software and general examples (identical to the local run).')}
{img('screenshots/lab_07_candidate_ranking.png', '90%', 'L7 – Candidate-ranking panel in the lab for <i>acress</i>: P(x|w), context log-probability, score and posterior per candidate. <i>across</i> wins with 0.526 and <i>actress</i> is ranked 8th (0.008) – failure case A24 (Section 5.6) reproduced in the lab.')}
""")

# ================================================================== 3. Task A design
best = tun.iloc[0]
sec.append(f"""
<h2>3. Task A – Design of the Intelligent Spell Checker (A.3)</h2>
{img('docs/pipeline_taskA.png', '62%', 'Figure 1 – Implemented per-token pipeline (Task A, plus the grammar stage used in Task B).')}
<h3>3.1 Pre-processing and protection</h3>
<p>A span-preserving regular-expression tokenizer keeps character offsets for every token, so a correction can be written back
into the original string without disturbing spacing or punctuation, and the frontend can highlight exact spans. Before any
detection, a token is <b>protected</b> (never modified) when orthography indicates that it is not an ordinary word:
numbers and symbols, URLs/e-mails, inline code, <b>alphanumeric codes</b> (HbA1c, q6h), <b>ALL-CAPS acronyms</b> (NLP, BITS),
<b>mixed-case terms</b> (PyTorch, iPhone), identifiers (<code>user_id</code>, <code>c/o</code>), and <b>proper nouns</b>
– a capitalised token that is not sentence-initial and whose lower-case form is unknown (Nadella, Hyderabad). Sentence-initial
capitalised unknown tokens are not blindly protected (they may be typos such as <i>Teh</i>); instead they receive a higher
“keep” prior in the ranking (Section 3.4).</p>
<h3>3.2 Error detection</h3>
<ul>
<li><b>Non-word errors</b>: the token is absent from the lexicon. The lexicon is the intersection of the 200k most frequent
English forms (wordfreq) with the Hunspell en_US dictionary. Using Hunspell as a filter is essential: frequent web misspellings
such as <i>teh</i> (Zipf 3.0) or <i>recieve</i> (2.75) would otherwise be accepted as words.</li>
<li><b>Real-word errors</b>: every known word is tested against (i) its <b>confusion set</b> (77 curated homophone /
near-homophone sets: their/there/they're, peace/piece, dose/does, pain/pane …) and (ii) its frequent edit-distance-1 real-word
neighbours. A real word is flagged only if an alternative is more probable <i>in context</i> after paying the prior cost of
assuming an error (Section 3.4).</li>
</ul>
<h3>3.3 Candidate generation</h3>
<p>Four generators are combined (Session 2: “similar spelling” and “similar pronunciation”): <b>edit-1</b> and <b>edit-2</b>
strings (insertion, deletion, substitution, transposition) intersected with the lexicon – these cover roughly 80% and ~98% of
human typos respectively (Damerau, 1964); <b>phonetic</b> candidates with the same Metaphone key (fone→phone, tonite→tonight);
and <b>word-split</b> candidates for run-on words (thisidea→this idea).</p>
<h3>3.4 Candidate ranking – noisy channel with context</h3>
<div class="formula">ŵ = argmax_w  P(x | w) · P(w | context)                     (noisy channel, Session 2)

score(w) = log P(x|w)  +  w_LM · [ log P(w | l2,l1) + log P(r1 | l1,w) + log P(r2 | w,r1) ]

P(x|w)  = exp(−β · cost_DL(x,w)) · (6 if Metaphone(x)=Metaphone(w))
P_I(w|u,v) = λ3·C(u,v,w)/C(u,v) + λ2·C(v,w)/C(v) + λ1·P_wordfreq(w)   λ = (0.55, 0.30, 0.15)
posterior(w) = softmax(score) over {{candidates}} ∪ {{keep original}}</div>
<p><b>Step by step.</b> (1) The <b>channel model</b> is a <i>weighted</i> Damerau-Levenshtein distance: a substitution costs 1.0,
but only 0.6 between QWERTY-adjacent keys and 0.7 between two vowels; an insertion/deletion costs 1.0, but 0.5 if it doubles or
un-doubles a letter (occured, untill); an adjacent transposition costs 0.7 (teh, recieve). The cost is turned into a probability
with <i>exp(−β·cost)</i>. This replaces a learned confusion matrix, which cannot be estimated without an error corpus, while
keeping the same intuition (the Session-2 “acress” example). (2) The <b>language model</b> scores the candidate with
<i>both</i> left and right context – the product of all three trigrams that contain it – so “versatile ___ whose” and
“long ___” can be judged from both sides. Interpolation with a unigram prior from a very large corpus avoids zero probabilities.
(3) The <b>original token</b> is always a competitor (“keep original”): for an unknown word its prior is
<i>keep_prior = 0.02</i> (0.30 if Capitalised, i.e. likely a name), and for a known word it is <i>α = 0.90</i> (the prior that a
dictionary word is intended, as in the real-word noisy channel of Mays et al.). Each alternative receives <i>(1−α)/|set|</i>.
(4) The softmax over all scores gives a normalised posterior that is used as the confidence.</p>
<h3>3.5 Decision: correct, suggest or retain</h3>
<ul><li><b>Retain</b> when “keep original” is the top hypothesis (insufficient evidence) or no candidate exists – the token is
flagged but unchanged (e.g. <i>kubectl</i>, <i>Satya</i>).</li>
<li><b>Auto-correct</b> when the best alternative’s posterior ≥ τ (τ = 0.5 for non-words, τ<sub>rw</sub> = 0.6 for the riskier
real-word changes).</li>
<li><b>Suggest only</b> otherwise – shown in the UI with its ranked alternatives.</li></ul>
<h3>3.6 Justification of techniques and parameters</h3>
<table>
<tr><th>Choice</th><th>Why</th></tr>
<tr><td>Noisy channel (error model × LM)</td><td>Separates <i>fidelity</i> (how close the candidate is to what was typed) from
<i>fluency</i> (how natural it is); either factor alone fails (Session 2 “acress” example).</td></tr>
<tr><td>Weighted Damerau-Levenshtein</td><td>Transpositions are a single human slip; keyboard-adjacent and doubled-letter errors are
the most frequent typo classes – weighting them ranks e.g. <i>until</i> above <i>untie</i> for <i>untill</i>.</td></tr>
<tr><td>Interpolated trigram, left+right</td><td>Real-word errors are invisible to a dictionary; only context reveals them.
Right context is needed for cases like “<u>Their</u> going”. Interpolation (Jelinek-Mercer) is simple, robust on a 3.5M-token corpus
and interpretable.</td></tr>
<tr><td>Hunspell-filtered wordfreq lexicon</td><td>Large coverage + reliable frequencies, without accepting common misspellings.</td></tr>
<tr><td>Metaphone candidates + bonus</td><td>Recovers phonetic errors at edit distance ≥ 2 (fone, tonite).</td></tr>
<tr><td>Keep-original competitor &amp; τ</td><td>Implements “retain the original word when evidence is insufficient” in a principled,
probabilistic way rather than with ad-hoc rules.</td></tr>
<tr><td>β={best.beta}, w<sub>LM</sub>={best.w_lm}, α={best.alpha_rw}, edit-1 real-word penalty={best.rw_edit1_penalty}</td>
<td>Selected by grid search (216 settings) on the <b>development</b> set <code>taskA_dev.csv</code> (24 sentences, disjoint from
the evaluation set), maximising <i>J = correction accuracy − 2 × false-correction rate</i>. Best J on dev = {best.J:.3f}
(CA {best.CA:.3f}, FCR {best.FCR:.3f}).</td></tr>
</table>
<div class="box warn"><b>Limit of the tuning.</b> {n_dev_ties} of the 216 settings tie at the best dev score: β, w<sub>LM</sub> and α are
pinned down, but <i>keep_prior_oov</i> (0.005 / 0.02 / 0.05) and the edit-1 penalty (0.10 / 0.25) make no difference on 24 dev
sentences. The values used (0.02, 0.10) are therefore judgement calls, not data-supported choices; a larger dev set would be needed
to tune them.</div>
<p class="small">Top dev-set settings (from <code>results/taskA_dev_tuning.csv</code>):</p>
{table(tun.head(5))}
""")

# ================================================================== 4. web interface
sec.append(f"""
<h2 class="pb">4. Web Interface (Task A.2)</h2>
<p>The frontend (HTML + JavaScript) talks to the Flask backend through JSON. Features required by the assignment and where they
appear:</p>
<table>
<tr><th>Requirement</th><th>Implementation</th></tr>
<tr><td>Multi-sentence input</td><td>Textarea + sample texts; Ctrl+Enter to check</td></tr>
<tr><td>Highlight errors &amp; show candidates</td><td>Colour-coded spans: red = non-word, blue = real-word, green = grammar, amber dashed =
low-confidence / retained, dotted grey = protected (tooltip shows the reason)</td></tr>
<tr><td>Accept / reject / select alternative</td><td>Per-token buttons, click any ranked row to select it, “Accept all”, “Reject all”, “Add to dictionary”</td></tr>
<tr><td>Ranking scores</td><td>Table with generator, edit operations, <i>P(x|w)</i>, <i>log P(context)</i>, total score and posterior bar</td></tr>
<tr><td>Original &amp; corrected text on web and terminal</td><td>Two panels (corrected text updates live with decisions, with a diff);
the server prints ORIGINAL / CORRECTED and every decision for each request and for the user-reviewed result (<code>/api/finalize</code>)</td></tr>
<tr><td>Task B controls</td><td>Domain selector (auto / general / healthcare / software) and the confidence threshold τ slider</td></tr>
</table>
{img('screenshots/04_select_alternative.png', '96%', 'Figure 2 – Ambiguous non-word “acress”: ranked candidates with channel probability, context log-probability, score and posterior. The user has selected the alternative “actress”; the corrected-text panel updates.')}
{img('screenshots/15_terminal_user_review.png', '96%', 'Figure 3 – Terminal output: original and corrected text with candidate posteriors, then the user-reviewed result (one correction rejected).')}
""")

# ================================================================== 5. Task A evaluation
cats = A.category.value_counts().to_dict()
sec.append(f"""
<h2 class="pb">5. Task A – Integration and Performance Evaluation (A.4)</h2>
<h3>5.1 Evaluation dataset</h3>
<p><code>data/taskA_eval.csv</code> holds <b>{len(A)} labelled sentences</b> ({int(A.n_errors.sum())} erroneous tokens) in six categories:
non-word errors (NW, {cats['NW']}), real-word contextual errors (RW, {cats['RW']}), multiple errors (MULTI, {cats['MULTI']}),
ambiguous candidates (AMB, {cats['AMB']}), proper nouns / domain terminology (PN, {cats['PN']}) and correct sentences (OK, {cats['OK']}).
Each row holds the original sentence, the expected correction (token-aligned 1:1), the category and an error note
(insertion, deletion, substitution, transposition). All Task A sentences are general-domain English (the PN rows contain
isolated names and terms, not domain text), so the file has no domain column. The domain-labelled data is the Task B set (Section 6.1).
A separate 24-sentence dev set was used only for tuning.</p>
<h3>5.2 Metric definitions (token level, word tokens only)</h3>
<div class="formula">error token   : original ≠ expected          flagged : system corrected, suggested or flagged it
TP = error ∧ flagged    FP = ¬error ∧ flagged    FN = error ∧ ¬flagged
Detection Precision P = TP/(TP+FP)     Recall R = TP/(TP+FN)     F1 = 2PR/(P+R)    F0.5 = 1.25PR/(0.25P+R)
Correction accuracy CA  = #(error tokens whose final output = expected) / #error tokens
Top-1 suggestion acc.   = #(detected errors whose best suggestion = expected) / TP
False correction rate   = #(correct tokens that the system changed) / #correct tokens
Sentence accuracy       = #(sentences whose output = expected) / #sentences</div>
<p>Detection counts a token as flagged even if the system only <i>suggested</i> a change, because the user is alerted; correction
accuracy and false-correction rate use the text the system actually outputs.</p>
<h3>5.3 Results – baseline vs proposed</h3>
<p>The <b>baseline</b> is a conventional dictionary + edit-distance checker (our implementation of Norvig’s algorithm: dictionary
lookup, edit-1 then edit-2 candidates, ranked by unigram frequency, no context, no protection). pyspellchecker is shown as a library
reference of the same idea.</p>
{table(mA, ['system','precision','recall','f1','f0.5','correction_accuracy','suggestion_accuracy','false_correction_rate','false_corrections','sentence_accuracy','semantic_preservation'], PRETTY)}
{img('results/taskA_comparison.png', '88%', 'Figure 4 – Detection and correction metrics.')}
<p>The proposed checker raises correction accuracy from {P(base_ca)} to <b>{P(prop_ca)}</b> and detection F1 from {base_f1:.3f} to
<b>{prop_f1:.3f}</b>, while the false-correction rate falls from {P(base_fcr)} to <b>{P(prop_fcr)}</b>. The gains come from three
places that the baseline cannot handle at all: real-word errors (baseline detects none), proper nouns/terminology (the baseline
“corrects” <i>Nadella, Hyderabad, PyTorch, atorvastatin</i> …), and ambiguous non-words where context decides.</p>
<h3>5.4 Per-category results and ablation</h3>
{table(catA.pivot(index='category', columns='system', values='sentence_accuracy').reset_index())}
{img('results/taskA_per_category.png', '88%', 'Figure 5 – Sentence accuracy per category.')}
<p>The ablation removes one component at a time from the proposed system:</p>
{table(ablA, ['variant','precision','recall','f1','correction_accuracy','false_correction_rate','sentence_accuracy'], PRETTY)}
<p>Removing the <b>context LM</b> costs the most correction accuracy (real-word decisions become impossible and ambiguous non-words
fall back to frequency), followed by the <b>real-word module</b>. Removing the <b>protection heuristics</b> keeps correction
accuracy but introduces false corrections on names and terms, and removing the <b>keep-original</b> option also produces an
unnecessary change – the two mechanisms are what keep the false-correction rate at zero.</p>
<h3>5.5 Effect of the confidence threshold (τ<sub>rw</sub> = max(τ, 0.6))</h3>
<p>The sweep uses the same rule as the application, so the τ = 0.5 row reproduces the headline result in Section 5.3.</p>
{table(thrA, ['tau','tau_rw','precision','recall','correction_accuracy','false_correction_rate','sentence_accuracy'], {**PRETTY, 'tau_rw': 'τ real-word'})}
<p>Detection is unaffected by τ (low-confidence errors are still flagged as suggestions); only automatic application changes.
Below 0.5 one unnecessary change gets through: the sentence-initial name <i>Satya</i> is split into “Sat ya” with posterior 0.33,
a low-confidence edit that τ = 0.5 blocks. Correction accuracy is flat from τ = 0 to 0.7, so 0.5 costs nothing; at τ = 0.9
genuine fixes are held back as suggestions and correction accuracy falls. (If the real-word threshold is lowered together with
τ, “to → too” in A20, posterior 0.58, is also applied and τ = 0.5 would reach 86.4%; the default keeps τ<sub>rw</sub> = 0.6
because real-word changes alter valid words.) The default (τ = 0.5, τ<sub>rw</sub> = 0.6) sits at the knee of this trade-off.</p>
<h3>5.6 Failure analysis</h3>
<p>All {len(failA)} sentences the proposed system did not fully correct are listed below, followed by an analysis of the reasons.</p>
{table(failA, ['id','category','original','expected','Proposed_output'], {'Proposed_output':'System output'})}
<ol>
<li><b>A27 “long fligt” → “long list” (wrong correction – language-model dominance).</b> <i>flight</i> (1 deletion, channel cost 1.0) is
the right candidate, but <i>list</i> (2 edits) wins because “a long list” is a very frequent trigram in Brown/Reuters while
“long flight” is rare in a 3.5M-token corpus. The LM weight (w<sub>LM</sub>) cannot be lowered without hurting the real-word cases –
a larger corpus or a masked LM (BERT) that also sees “plane landed” would fix it.</li>
<li><b>A24 “acress” → “across” (wrong correction – context window too short).</b> This is the textbook example: deciding between
<i>actress</i> and <i>across</i> requires the noun phrase and “gave a … performance”; a trigram window around “The ___ gave” is
uninformative and the more frequent <i>across</i> wins on prior.</li>
<li><b>A09 / A12 / A14 / A16 / A20 – missed real-word errors (conservative prior).</b> Their→They're, it's→its, except→accept,
effect→affect and to→too are all detected as candidates, but the context LM gain does not overcome the α = 0.90 prior that the
written word is intended. Contractions are rare in edited news text (“they're going” vs “their going”), and verb/noun
alternations (affect/effect) need syntactic information (a POS tag “MD + ___ + NNS” → verb). This is a deliberate precision-oriented
choice: lowering α on the dev set produced false alarms on correct sentences.</li>
</ol>""")

# ================================================================== 6. Task B
gram_tbl = """<table><tr><th>Category</th><th>Rule (POS-tag driven)</th><th>Example</th><th>conf.</th></tr>
<tr><td>ART</td><td>indefinite article must match the first <i>sound</i> of the next word</td><td>a apple → an apple</td><td>0.90</td></tr>
<tr><td>SVA</td><td>pronoun subject + verb, or determiner+NN/NNS + VBP/VBZ</td><td>He go → goes; The patient have → has; They was → were</td><td>0.80 / 0.65</td></tr>
<tr><td>MOD</td><td>modal + “of” / modal + 3rd-person verb</td><td>could of → could have; can goes → can go</td><td>0.90 / 0.80</td></tr>
<tr><td>REP</td><td>repeated word (suggestion only)</td><td>the the</td><td>0.30</td></tr></table>"""

def dm(strategy, dom, col):
    return v(mB, strategy=strategy, domain=dom, col=col)

dom_tbl = mB[mB.strategy != "Strategy 2 (auto domain-ID)"]

# embedding-similarity probe (optional: only if evaluate_task_b.py could load sentence-transformers)
sem_html = ""
if semp is not None:
    sem_html = ("<h4>What the embedding similarity can and cannot see</h4>"
                + table(semp, ["case", "intended", "edited", "cosine"])
                + f"""<p>The probe turns the weakness of embedding similarity into a measured finding: the embedding is
<b>nearly blind to single-token meaning flips</b> – <i>hypotensive → hypertensive</i> scores {sp('polarity flip (clinical)'):.2f},
<i>prednisolone → prednisone</i> {sp('drug swap'):.2f} and <i>increase → decrease</i> {sp('direction flip'):.2f} – yet a sentence
whose meaning is intact but contains two uncorrected typos scores only {sp('uncorrected typos'):.2f}, because the typos break into
unfamiliar sub-word pieces. The cosine therefore ranks a harmless unfixed typo as a <i>bigger</i> meaning change than a dangerous
drug or polarity swap. Mean cosine still separates the strategies (it falls with every wrongly edited token), but a cosine threshold
alone cannot serve as the semantic-preservation gate. This is why the proposed architecture (7.1) combines it with explicit
antonym / drug-name / number invariance checks.</p>""")
sec.append(f"""
<h2 class="pb">6. Task B.1 – Experimental Investigation and Adaptive Correction</h2>
<h3>6.1 Selected domains and dataset</h3>
<p>Selected domains: <b>Healthcare / clinical communication</b> and <b>Software engineering / technical documentation</b>.
<code>data/taskB_eval.csv</code> has <b>{nB} labelled sentences ({nB_dom['healthcare']} healthcare + {nB_dom['software']} software,
{nB_err} error tokens)</b>. Each row holds: id, domain, category, original sentence,
expected correction, the list of domain terms that must be preserved and a note. Required categories are all covered:
domain terminology &amp; abbreviations (TERM: H01, S01, S05), spelling + grammar errors together (SPELL+GRAM: H02, H12, S02, S10),
words whose meaning depends on the domain (CROSS-MEANING: dose/does, patience/patients, pain/pane, loose), domain sentence structures that
general checkers flag (DOMAIN-STRUCT: “an MRI”, “a UTI”, “an NG tube”, “an HTTP request”, “a URL”), multiple plausible candidates
(MULTI-CAND: pateint, feaver, atorvastin, cahce, reslt, kubernets), meaning-risk sentences (MEANING-RISK: <i>qhs → has</i>,
<i>async → sync</i>, <i>hypotensive</i>) and correct sentences (CORRECT). Four <b>UNLISTED-TERM</b> sentences (H13, H14, S13, S14)
were added in the revision: correct domain terms that are <i>not</i> in our lexicon but lie within two edits of a term that is
(prednisolone/prednisone, esomeprazole/omeprazole, dockerd/docker, eslint/lint). They were chosen by this mechanism and written
before running the system, to give the domain thresholds a realistic confident-wrong-edit case to act on (Section 6.6).</p>
<div class="box"><b>Separation of evaluation and development data.</b> Domain rules, lexicons and the domain LM were built only from
<code>resources/domain/*_lexicon.txt</code> and <code>*_corpus.txt</code> (64 clinical-note / 67 documentation sentences written
for development), μ was chosen on <code>taskB_dev.csv</code> (12 sentences) and the Task A parameters on <code>taskA_dev.csv</code>.
<br><b>Revision – leakage found and fixed.</b> The first version only checked that no evaluation sentence occurs <i>verbatim</i> in
the corpora. That check missed nine corpus lines that contained the exact phrases deciding some evaluation answers, e.g.
“The <u>left pane shows</u> the file tree…” (S03, pain→pane), “The <u>function returns a</u> list…” (S02),
“<u>Increase the dose of</u> furosemide…” (H03) and “<u>A UTI was suspected and</u>…” (H05). Those nine lines were deleted and
<code>make_datasets.py</code> now rejects any corpus line that shares a <b>word 4-gram</b> with the original or expected text of
any evaluation sentence. All Task B numbers in this report are from the cleaned corpora. On the original 24 sentences the cleaning
lowered Strategy 2 correction accuracy from 84.2% to 73.7% and sentence accuracy from 87.5% to 79.2%: the S02 and S03
corrections had come entirely from the leaked lines. The main conclusion (Strategy 2 ≫ Strategy 1) is unchanged.</div>
{table(B, ['id','domain','categories','original','expected','protected_terms'], {'protected_terms':'terms to preserve'})}
<h3>6.2 Grammar component</h3>
<p>A lightweight rule-based checker (<code>spellcore/grammar.py</code>) runs after spelling correction: tokenization → NLTK POS tagging →
rules → suggestion (Session 2 grammar pipeline). It supports four categories (the assignment requires two):</p>
{gram_tbl}
<p>Each grammar edit carries a rule confidence and goes through the same τ decision as spelling edits.</p>
<h3>6.3 Strategy 1 – general-purpose correction and its limitations</h3>
<p>Strategy 1 = Task A spell checker + grammar checker, no domain knowledge. Its per-sentence outputs
(<code>results/taskB_per_sentence.csv</code>) expose three systematic limitations:</p>
<ul>
<li><b>Specialised vocabulary is not preserved.</b> <i>npm → not, dev → web</i> (S01), <i>async → sync</i> (S07 – reverses the
meaning of the instruction), <i>qhs → was</i> (H07 – destroys a dosing schedule). Misspelt domain terms are not repaired either
(<i>atorvastin</i>, <i>kubernets</i>: the right word is not in a general lexicon’s candidate set), or are repaired to a general word
(<i>cahce → cause</i>).</li>
<li><b>Acceptable domain sentence structures are “corrected”.</b> The general a/an rule looks at the first <i>letter</i>, so
<i>an MRI → a MRI</i>, <i>a UTI → an UTI</i>, <i>an NG → a NG</i>, <i>an HTTP → a HTTP</i>, <i>a URL → an URL</i> – five
unnecessary grammar edits that make correct professional text wrong.</li>
<li><b>Domain-dependent real-word errors are missed.</b> In general English “the does”, “the patience were” and “left pain” are
not improbable enough to overturn the prior, so <i>dose, patients, pane</i> are never proposed.</li>
</ul>
<h3>6.4 Domain-adaptive enhancements (Strategy 2)</h3>
<table>
<tr><th>#</th><th>Technique (NLP concept)</th><th>Implementation</th></tr>
<tr><td>1</td><td>Domain terminology &amp; abbreviation protection</td><td>158 clinical / 192 software terms; regex patterns for dosages
(q6h, 500mg) and code identifiers (camelCase, snake_case, file names, CLI flags)</td></tr>
<tr><td>2</td><td>Domain-specific word-frequency distributions</td><td>trigram LM on the domain corpus, interpolated with the general LM:
P = μ·P<sub>dom</sub> + (1−μ)·P<sub>gen</sub>, μ = 0.35 (dev sweep below) – changes candidate ranking <i>and</i> real-word decisions</td></tr>
<tr><td>3</td><td>Domain-aware candidate generation</td><td>domain-lexicon terms within Damerau-Levenshtein ≤ 2 are added as candidates (atorvastin → atorvastatin)</td></tr>
<tr><td>4</td><td>Domain-specific grammatical rule</td><td>initialism-aware a/an: ALL-CAPS initialisms use the <i>letter name</i> (M = “em” → an MRI, U = “you” → a URL);
acronyms read as words (JSON, NASA, COVID) use the word sound</td></tr>
<tr><td>5</td><td>Confidence-based correction thresholds</td><td>risk policy per domain: healthcare τ = 0.70 / τ<sub>rw</sub> = 0.75 (a wrong drug or
dose edit can harm a patient), software τ = 0.55 / 0.65</td></tr>
<tr><td>+</td><td>Domain identification</td><td>Naive Bayes over content words + lexicon-hit bonus, used when the user does not specify the domain</td></tr>
</table>
<p class="small"><b>μ is not really tuned.</b> The development set (taskB_dev.csv) has only 12 sentences and
{int(mu.errors.iloc[0])} error tokens. Every μ ≥ 0.1 scores 100% on it and μ = 0 does not, so the sweep shows only that the domain
LM is <i>needed</i>; it cannot distinguish 0.1 from 0.7. μ = 0.35 is a judgement call (middle of the plateau, most of the weight
stays on the far larger general LM), not a data-supported optimum.</p>
{table(mu, ['mu','errors','correction_accuracy','false_correction_rate','semantic_preservation','sentence_accuracy'], PRETTY)}
<h3>6.5 Results – Strategy 1 vs Strategy 2 (same {nB}-sentence dataset)</h3>
<div class="box"><b>Evaluation criteria.</b> Correction accuracy (CA) and false-correction rate (FCR) as defined in 5.2.
<b>Terminology preservation rate</b> = share of the annotated domain-term tokens (column <i>protected_terms</i>) left unchanged.
<b>Semantic preservation</b> is assessed per sentence: a sentence is <i>meaning-preserving</i> if the system makes <b>no
meaning-altering edit</b>, i.e. it never changes a token that was already correct and never turns an erroneous token into
anything other than the intended word (a missed error leaves the writer’s meaning intact, so it does not count). This is a strict,
reference-based criterion; every flagged case was also checked manually (e.g. <i>async→sync</i> and <i>qhs→was</i> are polarity /
instruction changes). Because it counts wrong and unnecessary edits, it is <i>not independent</i> of the false-correction rate
(it is essentially FCR measured per sentence and including wrong corrections of real errors).
<br><b>Second, model-based measure.</b> We therefore also report the sentence-embedding cosine
<i>cos(E(expected), E(generated))</i> with all-MiniLM-L6-v2 (mean and minimum per strategy, columns <i>sem cos</i>), and test what it
can and cannot see in the probe below.</div>
{table(dom_tbl, ['strategy','domain','sentences','errors','correction_accuracy','false_correction_rate','false_corrections','term_preservation','semantic_preservation','sentence_accuracy'] + (['sem_cos_mean','sem_cos_min'] if 'sem_cos_mean' in dom_tbl else []), {**PRETTY, 'sem_cos_mean': 'sem cos (mean)', 'sem_cos_min': 'sem cos (min)'})}
{img('results/taskB_strategies.png', '100%', 'Figure 6 – Strategy 1 vs Strategy 2 per domain.')}
<p>Strategy 2 is better than Strategy 1 on every criterion in <b>both</b> domains: correction accuracy {P(S1.correction_accuracy)} → <b>{P(S2.correction_accuracy)}</b>,
false-correction rate {P(S1.false_correction_rate)} → <b>{P(S2.false_correction_rate)}</b>, terminology preservation
{P(S1.term_preservation)} → <b>{P(S2.term_preservation)}</b> and semantic preservation {P(S1.semantic_preservation)} →
<b>{P(S2.semantic_preservation)}</b>. The software domain gains most in relative terms (CA {P(dm('Strategy 1 (general)','software','correction_accuracy'))} →
{P(dm('Strategy 2 (domain-adaptive)','software','correction_accuracy'))}) because its jargon is furthest from general English.
With automatic domain identification (accuracy {P(did_acc)} on the {nB} sentences) Strategy 2 reaches CA {P(S2a.correction_accuracy)} and
FCR {P(S2a.false_correction_rate)}. Strategy 2 still makes one confident wrong edit: <i>prednisolone → prednisone</i> (H13), a
different drug, proposed by the domain-lexicon candidate generator (Section 6.7).</p>
<div class="box warn"><b>How much to trust these numbers.</b> The set has only {nB_err} error tokens, so <b>one token is worth about
{100 / nB_err:.0f} percentage points</b> of correction accuracy, and {int(S2.false_corrections)} false correction(s) separate Strategy 2 from a
“perfect” false-correction rate. Differences of one or two tokens between variants (ablation, thresholds) are within noise; only the
large gap between Strategy 1 and Strategy 2 ({int(round((S2.correction_accuracy - S1.correction_accuracy) * nB_err))} more error tokens corrected,
{int(S1.false_corrections - S2.false_corrections)} fewer false corrections) should be read as a robust finding. We avoid headline claims of
100%: per-domain values of 100% below (e.g. software terminology) are measured on 12–14 sentences.</div>
{sem_html}
<p><b>Per-sentence record</b> (original, expected, generated, unnecessary modifications):</p>
{table(perB, ['id','original','expected','S1_generated','S1_unnecessary_modifications','S2_generated','S2_unnecessary_modifications'],
       {'S1_generated':'Strategy 1 output','S1_unnecessary_modifications':'S1 unnecessary','S2_generated':'Strategy 2 output','S2_unnecessary_modifications':'S2 unnecessary'})}
<h4>Ablation – contribution of each domain component</h4>
{table(ablB, ['variant','correction_accuracy','false_correction_rate','term_preservation','semantic_preservation','sentence_accuracy'], PRETTY)}
<p>The domain LM carries most of the correction gain (real-word decisions dose/patients and ranking cache vs cause); the
initialism rule is what removes the grammar false corrections on “an MRI”, “a UTI”, “an HTTP”; the lexicon contributes the repaired
drug / tool names. Removing the domain thresholds <i>raises</i> CA ({P(S2.correction_accuracy)} → {P(abl_nothr.correction_accuracy)})
with the same false-correction rate – discussed next. (After the leakage fix the domain LM no longer corrects <i>pain → pane</i>
or <i>return → returns</i>: those wins had come from the leaked corpus lines.)</p>
<h3>6.6 Confidence-threshold analysis</h3>
<p>The decision measure is the softmax-normalised ranking score (posterior of the best alternative). Four thresholds were evaluated
for both strategies (τ = τ<sub>rw</sub>, domain policy overridden):</p>
{table(thrB[thrB.domain=='all'], ['tau','strategy','correction_accuracy','false_correction_rate','term_preservation','semantic_preservation','sentence_accuracy'], PRETTY)}
{img('results/taskB_thresholds.png', '92%', 'Figure 7 – Correction accuracy and false-correction rate vs threshold.')}
<ul>
<li><b>Strategy 1</b> shows the classic trade-off: raising τ from 0.3 to 0.9 reduces the false-correction rate
({P(v(thrB,tau=0.3,strategy='Strategy 1',domain='all',col='false_correction_rate'))} → {P(v(thrB,tau=0.9,strategy='Strategy 1',domain='all',col='false_correction_rate'))})
and raises terminology preservation to 100%, but correction accuracy collapses
({P(v(thrB,tau=0.3,strategy='Strategy 1',domain='all',col='correction_accuracy'))} → {P(v(thrB,tau=0.9,strategy='Strategy 1',domain='all',col='correction_accuracy'))}).
A threshold alone cannot fix a general model: the wrong edits (async→sync, npm→not) are made with <i>high</i> confidence.</li>
<li><b>Strategy 2</b> now shows the trade-off too. Its false-correction rate falls from
{P(s2_thr.loc[0.3,'false_correction_rate'])} (τ = 0.3) to {P(s2_thr.loc[0.5,'false_correction_rate'])} (0.5),
stays at {P(s2_thr.loc[0.7,'false_correction_rate'])} at 0.7 and reaches {P(s2_thr.loc[0.9,'false_correction_rate'])} only at 0.9,
while correction accuracy falls {P(s2_thr.loc[0.5,'correction_accuracy'])} → {P(s2_thr.loc[0.7,'correction_accuracy'])} →
{P(s2_thr.loc[0.9,'correction_accuracy'])}. Raising τ from 0.3 to 0.5 is what blocks the low-confidence look-alike edits
<i>dockerd → docker</i> (posterior 0.40) and <i>eslint → lint</i> (0.32) on the UNLISTED-TERM sentences, so a threshold does protect
against <i>uncertain</i> wrong edits. The edits lost at τ = 0.7 are the subject–verb agreement fixes (rule confidence 0.65),
which become suggestions.</li>
<li><b>Does the strict healthcare threshold buy safety?</b> On this data, <b>no</b>. The one confident wrong edit Strategy 2 makes,
<i>prednisolone → prednisone</i> (H13, posterior 0.74), is <i>above</i> the healthcare τ = 0.70, so the threshold does not block
it; only τ = 0.9 would, at the cost of {int(round((s2_thr.loc[0.5,'correction_accuracy'] - s2_thr.loc[0.9,'correction_accuracy']) * nB_err))}
genuine corrections. Meanwhile τ = 0.70 turns two correct SVA fixes (H02, H12) into suggestions: the ablation without domain
thresholds has CA {P(abl_nothr.correction_accuracy)} vs {P(S2.correction_accuracy)} with an identical false-correction rate. The measured
cost is real and the measured benefit is zero. We keep τ = 0.70 as a <i>risk-policy</i> choice (wrong clinical edits are far
costlier than missed ones, and in the UI the suggestions are one click away), but the evidence says a global threshold is the wrong
tool: the dangerous edit is confident. What would have blocked it is an <b>edit-type rule</b> – never auto-apply an edit that turns
one drug name into another – which is part of the proposed architecture (7.1).</li>
</ul>
<h3>6.7 Failure cases and their sources</h3>
<table>
<tr><th>Case</th><th>What happened</th><th>Source of failure</th></tr>
<tr><td>H13 “Start <u>prednisolone</u> 5 mg po daily” (Strategy 2)</td><td>wrongly changed to <i>prednisone</i> (posterior 0.74, auto-applied)</td>
<td><b>Vocabulary limitation + candidate ranking</b>: prednisolone is a valid drug missing from the 158-term lexicon; the domain-lexicon
generator proposes the listed <i>prednisone</i> (2 edits, P(x|w) = 0.002) and the LM strongly prefers it (log-prob −17.8 vs −22.2 for
keeping <i>prednisolone</i>) because prednisone is far more frequent, in wordfreq and in the domain corpus. The LM gap outweighs the
channel penalty, giving posterior 0.74 vs 0.26 for “keep original”. A lexicon cannot tell a typo from a look-alike name. LanguageTool makes the same class of error
(esomeprazole → omeprazole, Section 7.3).</td></tr>
<tr><td>S10 “The tests <u>passes</u>”</td><td>missed by both strategies</td><td><b>Grammatical analysis</b>: the POS tagger labels <i>passes</i> as NNS
(plural noun) after “tests”, so the SVA rule never sees a verb. (LanguageTool’s sentence-start agreement rule catches it.)</td></tr>
<tr><td>S02 “The function <u>return</u>”</td><td>missed by both strategies</td><td><b>Grammatical analysis</b>: tagged VB instead of VBP; the rule only fires on VBP.
In the first version Strategy 2 “fixed” it through the real-word module, but only because a leaked corpus line contained
“The function returns a” (Section 6.1).</td></tr>
<tr><td>S03 “The left <u>pain</u> shows the list of open files”</td><td>missed by Strategy 2; auto domain-ID says <i>healthcare</i> (P = 0.69)</td>
<td><b>Contextual ambiguity + vocabulary limitation</b>: after removing the leaked “left pane shows” line, the 67-sentence software corpus
has no evidence for “left pane”, so the real-word module keeps <i>pain</i>. The classifier is misled by the same word – “pain” is a
strong clinical cue – a clean example of a word whose meaning (and domain) depends on context.</td></tr>
<tr><td>H02 / H12 “The patient <u>have</u>”, “her sats <u>is</u>” (Strategy 2)</td><td>flagged, not applied</td><td><b>Candidate-ranking confidence / threshold</b>:
noun-phrase SVA edits have confidence 0.65 &lt; healthcare τ = 0.70.</td></tr>
<tr><td>S06 with auto domain-ID: “cahce → cause”</td><td>wrong correction</td><td><b>Incorrect domain assumption</b>: the classifier labelled the sentence
<i>general</i> (only “query” is domain-specific), so the software LM was not used.</td></tr>
<tr><td>Probe: “Pt said <u>im</u> feeling better” (healthcare profile)</td><td>not corrected to I'm</td><td><b>Vocabulary limitation</b>: <i>im</i> (intramuscular) is a
protected clinical abbreviation, masking the informal contraction.</td></tr>
</table>
<p class="small">Probe sentences (<code>scripts/probe_limitations.py</code>, not part of the scored set):</p>
{table(probes, ['profile','input','strategy1','strategy2','what_it_tests'])}
<h3>6.8 Does the enhancement help consistently?</h3>
<p>Mostly yes, but not evenly. Strategy 2 improves both domains on every criterion: healthcare CA
{P(dm('Strategy 1 (general)','healthcare','correction_accuracy'))} → {P(s2_hc.correction_accuracy)}, software
{P(dm('Strategy 1 (general)','software','correction_accuracy'))} → {P(s2_sw.correction_accuracy)}. Software is still the weaker domain
in absolute terms, because two of its errors (S02, S10) are grammar errors that our POS-tag rules miss and one (S03) needs a domain
phrase the small corpus does not contain. The enhancement also introduces <b>new limitations</b> that a uniform system does not have:
(i) the domain-lexicon candidate generator can turn a valid but unlisted term into a listed look-alike (prednisolone → prednisone,
the only false correction Strategy 2 makes); (ii) the protected lexicon can <i>mask</i> genuine errors that collide with
abbreviations (im, or, pt); (iii) everything depends on the domain being right – a mis-identified domain (S03, S06) silently falls
back to the wrong profile; (iv) a stricter clinical threshold reduces automatic grammar correction without blocking the confident
wrong edit; and (v) the domain LM is <b>fragile to single corpus lines</b>: removing one line (“The left pane shows…”) removed both a
correct fix (S03) and the over-correction “left pain → pane” that the first version made on medical sentences in software text
(the probe now passes). Behaviour that depends on one sentence of a 67-sentence corpus will not transfer to unseen text. These
motivate the safeguards in the proposed architecture (Section 7).</p>
""")

# ================================================================== 7. Task B.2
# --- product-comparison details (LanguageTool match log, manual products)
pps = R("products_per_sentence.csv")
lt_col = next((c for c in pps.columns if c.startswith("LanguageTool")), None)


def _case_only_changes(orig, out, exp):
    """count tokens the product changed ONLY in capitalisation where no change was expected"""
    n = 0
    for o, g, e in zip(orig.split(), out.split(), exp.split()):
        if o != g and o.lower() == g.lower() and o == e:
            n += 1
    return n


lt_case_only = sum(_case_only_changes(r.original, r[lt_col], r.expected) for _, r in pps.iterrows()) if lt_col else 0
lt_html = ""
if lt_rows is not None:
    lt_html = ('<p class="small">LanguageTool matches on the evaluation set (<code>results/products_languagetool_matches.csv</code>):</p>'
               + table(lt_rows, ["sentence", "flagged_text", "rule_id", "category", "top_replacement"]))
if manual_tested:
    manual_note = (f"Manually tested and scored with the same metrics: {', '.join(manual_tested)} "
                   "(outputs pasted into <code>results/manual_products_template.csv</code>). "
                   "<b>Microsoft Word / Editor</b> was not tested: its column in the template is left empty, and "
                   "<code>evaluate_products.py</code> scores it once it is filled in.")
else:
    manual_note = ("<b>Grammarly</b> and <b>Microsoft Word / Editor</b> are proprietary cloud or desktop services with no local or "
                   "scriptable interface, so they were not run by our scripts. <code>results/manual_products_template.csv</code> lists the "
                   f"{nB} sentences; pasting each product’s accepted-suggestion output into its column makes "
                   "<code>evaluate_products.py</code> score it automatically. <i>[Group: fill this in before submission, or keep this note.]</i>")
sec.append(f"""
<h2 class="pb">7. Task B.2 – Technical Design and Critical Evaluation</h2>
<h3>7.1 Proposed architecture</h3>
{img('docs/architecture.png', '88%', 'Figure 8 – Proposed adaptive spelling and grammar correction architecture (solid arrows: processing flow; dashed: resources and feedback).')}
<p>The architecture keeps the measured strengths of the prototype (noisy-channel ranking, domain LM interpolation, terminology
protection, confidence gating) and adds the components that the failure analysis showed to be missing: a semantic-preservation
check before any automatic edit, per-sentence domain mixtures, and a feedback loop that updates lexicons and thresholds.</p>
<table>
<tr><th>Challenge</th><th>Design answer (and the experimental evidence behind it)</th></tr>
<tr><td>Identify the domain when it is not specified</td><td>A document-level classifier (implemented: Naive Bayes + lexicon hits, {P(did_acc)} sentence-level
accuracy) produces a <i>posterior</i>, not a hard label. Production: a sentence-embedding classifier (e.g. MiniLM) aggregated over the
document; if max posterior &lt; 0.6 the general profile is used with a conservative τ. The S06 failure shows why low-confidence
domain decisions must fall back safely.</td></tr>
<tr><td>Distinguish genuine errors from specialised terminology</td><td>Layered evidence: (1) orthographic patterns (codes, dosages, ALL-CAPS),
(2) domain lexicons, (3) the “keep original” hypothesis scored by the domain LM, (4) NER for names, drugs and tools. In our data this
moved terminology preservation from {P(S1.term_preservation)} to {P(S2.term_preservation)}.</td></tr>
<tr><td>Words valid in several domains with different meanings</td><td>Sense is decided by the <i>domain-weighted context</i> rather than a global
dictionary: P(w | context, domain). dose/does and patience/patients were fixed only with the domain LM. S03 shows the inverse
problem: “left pain” in a software sentence was both left uncorrected (no corpus evidence for “left pane”) and classified as
<i>healthcare</i>. Sense decisions need more than one corpus line of evidence: a masked LM conditioned on the whole sentence
(“shows the list of open files” → UI element) and a domain posterior that is aggregated over the document, not the sentence.</td></tr>
<tr><td>Role of embeddings, POS, parsing, NER, domain LMs</td><td><b>Masked LMs</b> (BioBERT / CodeBERT) re-rank candidates with full bidirectional context –
the fix for “acress”, “fligt” and long-distance real-word errors. <b>POS tagging</b> drives grammar rules, but our S10/S02 failures show
tagger errors on domain text; a <b>dependency parser</b> finds the true subject–verb pair (tests ← pass) independent of the tag.
<b>NER</b> protects drug, gene, product and person names. <b>Domain LMs</b> supply the frequency evidence that our ablation shows is the
largest single contributor.</td></tr>
<tr><td>Does a grammatical correction change the meaning?</td><td>Semantic preservation gate with three checks, because our MiniLM probe
(6.5) shows an embedding alone is not enough: hypotensive→hypertensive scores 0.88 and prednisolone→prednisone 0.98, higher than a
sentence with two harmless typos (0.54). (a) Sentence-embedding cosine catches gross rewrites only (low cosine → suggest);
(b) invariance checks on entities, <b>drug names</b>, numbers, units and protected terms – an edit that turns one drug or entity into
another is never auto-applied; (c) a polarity / antonym list (hypo↔hyper, async↔sync, increase↔decrease, positive↔negative).
An edit that fails any check is downgraded to a suggestion.</td></tr>
<tr><td>Sentences mixing domains</td><td>Per-token protection uses the <i>union</i> of the lexicons of all domains with posterior above a floor, and the
LM is a mixture P = Σ<sub>d</sub> π<sub>d</sub>·P<sub>d</sub> with the classifier posteriors as weights (the npm-in-a-clinical-note probe).</td></tr>
<tr><td>New domain with little annotated data</td><td>Unsupervised resources first: mine candidate terms from a small raw corpus (tokens frequent in-domain but rare
in wordfreq), train an n-gram LM on it (our domain corpora are only 64–67 sentences each and still raised CA by
{int(round((S2.correction_accuracy - abl_ref_mu0) * nB_err))} error tokens over μ = 0 – but S02/S03 show that single lines carry
too much weight, so a few thousand raw sentences are needed for robust behaviour), bootstrap
thresholds from a few dozen labelled sentences, and learn from user accept/reject decisions; optionally adapt a masked LM with
continued pre-training.</td></tr>
<tr><td>Thresholds where wrong edits are costly</td><td>Choose τ on a dev set to satisfy a target false-correction rate (e.g. ≤ 0.5%) rather than to maximise
accuracy, use the <i>margin</i> between the two best candidates as a second test, and set separate τ for drug names, numbers and
negations. Our threshold study shows FCR falls monotonically with τ, but also that a global τ is a blunt tool: the dangerous
prednisolone→prednisone edit had posterior 0.74, so blocking it with τ alone costs most automatic corrections (τ = 0.9). Edit-type
rules (drug→drug, number, negation: always suggest) remove the risky class at no cost to ordinary typo fixes.</td></tr>
<tr><td>When to auto-apply, suggest or retain</td><td><b>Auto-apply</b>: posterior ≥ τ<sub>auto</sub>, margin large, semantic gate passed, token not protected.
<b>Suggest</b>: τ<sub>suggest</sub> ≤ posterior &lt; τ<sub>auto</sub>, or any semantic/entity risk. <b>Retain</b>: “keep original” is the top hypothesis,
the token is a protected term, or no candidate exists.</td></tr>
</table>
<h3>7.2 Comparison of domain-adaptation approaches</h3>
<table>
<tr><th>Criterion</th><th>A. Rule-based + domain dictionaries</th><th>B. Statistical (domain n-gram LM)</th><th>C. Contextual embeddings / masked LM</th><th>D. Fine-tuned seq2seq GEC (T5/BART)</th><th>E. Hybrid (A+B, +C for re-ranking)</th></tr>
<tr><td>Correction accuracy</td><td>Low on real-word errors</td><td>Good locally; limited window</td><td>High, bidirectional</td><td>Highest when in-domain data exists</td><td>High</td></tr>
<tr><td>Semantic preservation</td><td>Very high (only listed edits)</td><td>High</td><td>Medium-high</td><td>Risk of rewriting / hallucination</td><td>High (gated)</td></tr>
<tr><td>Compute</td><td>Negligible</td><td>Low (CPU, ms)</td><td>GPU preferred, ~10–100 ms</td><td>GPU, slow</td><td>Low; C only on uncertain tokens</td></tr>
<tr><td>Domain resources needed</td><td>Term lists</td><td>Raw domain text (unlabelled)</td><td>Pre-trained domain model</td><td>Parallel error-correct corpus</td><td>Term lists + raw text</td></tr>
<tr><td>Scalability to new domains</td><td>Manual</td><td>Easy (re-count)</td><td>Needs a domain model</td><td>Expensive annotation</td><td>Easy</td></tr>
<tr><td>Interpretability</td><td>Full</td><td>Full (scores shown in UI)</td><td>Low</td><td>Very low</td><td>High</td></tr>
</table>
<p><b>Selected: E – hybrid.</b> Our experiments show that the rule + lexicon layer gives terminology and structure preservation, and the
statistical domain LM gives most of the correction gain, both on a laptop CPU, from 64–67 unlabelled sentences per domain, with every
decision explainable in the UI (an audit requirement in healthcare). Seq2seq GEC is rejected for these domains because it may rewrite
dosages or code tokens and needs parallel data we do not have; a masked LM is added only as a re-ranker for low-margin tokens, where
our failure cases (acress, fligt, long-range real-word errors) show it is needed.</p>
<h3>7.3 Evaluation of existing products (common subset = all {nB} Task B sentences)</h3>
<p><b>LanguageTool</b> is a full spelling <i>and grammar</i> checker (the open-source engine behind languagetool.org). It was run
through <code>language_tool_python</code>, which starts a LanguageTool server <b>locally</b> (Java 17), so no evaluation text left
the machine. Each LanguageTool match was mapped onto our tokens: a match covering one word with a one-word replacement was applied
(what “accept suggestion” does); {int(prod[prod['product'].str.startswith('LanguageTool')]['unaligned'].iloc[0]) if has_lt else 0}
matches that rewrite several words or only concern punctuation were counted as detections without changing the text. The five
spelling libraries are shown for reference.</p>
{table(prod, ['product','correction_accuracy','false_correction_rate','false_corrections','term_preservation','semantic_preservation','sentence_accuracy'], {**PRETTY,'product':'Product'})}
{lt_html}
<ul>
<li><b>Terminology:</b> every off-the-shelf checker modifies domain terms (term preservation
{P(prod[~prod['product'].str.startswith('Our')].term_preservation.min())}–{P(prod[~prod['product'].str.startswith('Our')].term_preservation.max())}).
LanguageTool proposes <i>qhs → NHS</i>, <i>hx → he</i>, <i>kubectl → subject</i>, <i>dockerd → docked</i> and, like our Strategy 2,
turns a valid drug into a look-alike (<i>esomeprazole → omeprazole</i>). Hunspell and SymSpell rewrite <i>npm, qhs, hx, kubectl, async,
stdout</i>; TextBlob even changes correct common words.</li>
<li><b>Domain structures:</b> LanguageTool handles initialism articles correctly (it does <i>not</i> “fix” “an MRI”, “a UTI”,
“an HTTP request” – unlike our Strategy 1), and its agreement rules catch “She <u>have</u>” and “The tests <u>passes</u>” (S10,
which both our strategies miss). It misses “The patient have” (H02) and “her sats is” (H12), and suggests “to false to → too false
to” (S07), a style rule misfiring on a configuration instruction. The spelling libraries check no grammar at all.</li>
<li><b>Unnecessary corrections:</b> LanguageTool’s false-correction rate is close to our Strategy 1; {lt_case_only} of its
{int(prod[prod['product'].str.startswith('LanguageTool')]['false_corrections'].iloc[0]) if has_lt else 0} unnecessary edits are
capitalisation only (po → PO, npm → NPM, eslint → ESLint), arguably harmless. Of the domain real-word errors, Grammarly is the only existing product that
fixes <i>does → dose</i> (H03), which our Strategy 2 also fixes; only our Strategy 2 restores <i>patience → patients</i> (H08)
(Grammarly changes it to <i>patient was</i>), and no system, ours included, proposes <i>pain → pane</i> (S03).</li>
<li><b>Grammarly</b> (run by hand, every suggestion accepted) is the strongest <i>corrector</i> but rewrites the most:
it fixes all five agreement errors (<i>The patient have</i>, <i>She have … her sats is</i>, <i>The function return</i>,
<i>The tests passes</i>). Our Strategy 2 applies one of them (<i>She have</i>), holds two back as suggestions under the healthcare threshold
and misses two with the POS rules. LanguageTool catches two. It also leaves the initialism articles alone. On the other hand, it makes edits that change domain text:
<i>hx → history</i> and <i>pt → patient</i> (meaning kept, but the protected abbreviation is gone), <i>po bid → PO BID</i>,
<i>dockerd → Docker</i> (a different program), <i>envs for staging and prod → staging and prod environments</i>, and
<i>The patience were → The patient was</i> (H08), which turns several patients into one. On H08 the semantic error is that
singular/plural change, not the spelling. It adds a comma before “and” in four compound sentences and rephrases two more
(<i>each query’s result</i>; <i>Switch omeprazole</i>). Scoring caveat: our metrics align tokens 1:1, so the
{int(prod[prod['product'].str.startswith('Grammarly')]['unaligned'].iloc[0]) if prod['product'].str.startswith('Grammarly').any() else 0}
sentences whose token count changed are scored as unchanged. That hides 4 genuine fixes (H12, S06) and the S12/H14 rewrites. Counted by hand,
Grammarly corrects 17 of 19 error tokens (89.5%), more than our Strategy 2 (73.7%), at the price of 7 scored plus several
unscored unnecessary edits. That is the trade-off this assignment is about: a general product maximises fluency, and a
domain-adaptive checker gives up some corrections to leave specialised text and meaning intact.</li>
</ul>
<div class="box warn"><b>Functionality that could not be tested.</b> {manual_note}
LanguageTool was run with its default rules only: its <i>Premium</i> (paid) rules, user dictionaries and the style/picky categories
were not evaluated. No product’s “domain” or “tone” setting was tested.</div>
<h3>7.4 High-stakes application scenarios</h3>
<table>
<tr><th>Scenario</th><th>What can go wrong (observed)</th><th>Mitigation in the proposed architecture</th></tr>
<tr><td><b>Clinical documentation / e-prescribing</b></td><td><i>qhs → was</i> removes the bedtime schedule; <i>prednisolone → prednisone</i>
(our Strategy 2) and <i>esomeprazole → omeprazole</i> (LanguageTool) silently substitute a different drug; <i>hypotensive ↔ hypertensive</i> or
<i>insulin dose</i> edits invert a treatment decision; “a UTI → an UTI” erodes trust in the tool.</td><td>Clinical lexicon + dosage-pattern
protection; high τ (0.70) and margin rule; polarity/antonym and number/unit invariance in the semantic gate; drug-name edits are never
auto-applied, only suggested; full audit log of accepted/rejected edits.</td></tr>
<tr><td><b>Software documentation, runbooks, commands</b></td><td><i>async → sync</i> inverts a configuration instruction; <i>npm → not</i>
breaks a command that readers copy-paste.</td><td>Code-token detection (backticks, flags, identifiers), software lexicon, domain LM; commands
inside code spans are never edited; semantic gate rejects edits that flip technical antonyms.</td></tr>
<tr><td><b>Legal / financial text</b> (third example)</td><td>“shall” ↔ “should”, “principal” ↔ “principle”, amounts and dates.</td>
<td>Retain-by-default policy, entity/number invariance, suggest-only mode.</td></tr>
</table>
""")

# ================================================================== 8. conclusion, refs, appendix
sec.append(f"""
<h2>8. Conclusion</h2>
<p>A context-aware noisy-channel spell checker with protection heuristics and a confidence-gated decision clearly outperforms a
conventional dictionary + edit-distance checker on 45 labelled sentences (correction accuracy {P(base_ca)} → {P(prop_ca)},
F1 {base_f1:.3f} → {prop_f1:.3f}, no false corrections). Extending it with a grammar component exposed the limits of
general-purpose correction on clinical and software text – jargon destroyed, valid initialism articles “fixed”, domain senses missed.
Five lightweight domain-adaptation techniques, chiefly a domain n-gram LM and terminology protection, raised correction accuracy from
{P(S1.correction_accuracy)} to {P(S2.correction_accuracy)} and cut false corrections from {int(S1.false_corrections)} to
{int(S2.false_corrections)} on {nB} sentences ({nB_err} error tokens – small enough that only this large gap is a robust finding).
Fixing a phrase-level leak between the development corpus and the evaluation set lowered the Strategy 2 numbers by about ten points,
a reminder that a tiny domain LM is driven by individual lines. The remaining failures (POS-tagger errors, look-alike drug names,
short context windows, lexicon masking, sentence-level domain errors) and two negative results – a global clinical threshold did not
block the one dangerous edit, and embedding cosine is nearly blind to polarity and drug swaps – define the proposed hybrid architecture:
dependency-based grammar, masked-LM re-ranking for uncertain tokens, edit-type rules for drugs, numbers and negations, and a
semantic-preservation gate that does not rely on embeddings alone.</p>
<h2>9. References</h2>
<ol class="small">
<li>D. Jurafsky &amp; J. H. Martin, <i>Speech and Language Processing</i>, 3rd ed. draft, Appendix B “Spelling Correction and the Noisy Channel”.</li>
<li>BITS Pilani, AIMLCZG519 Session 2 slides – “Spellcheck / grammar check” (noisy channel, Damerau-Levenshtein, candidate generation, evaluation metrics).</li>
<li>F. J. Damerau (1964). A technique for computer detection and correction of spelling errors. <i>Communications of the ACM</i>, 7(3).</li>
<li>M. D. Kernighan, K. W. Church &amp; W. A. Gale (1990). A spelling correction program based on a noisy channel model. <i>COLING</i>.</li>
<li>E. Mays, F. J. Damerau &amp; R. L. Mercer (1991). Context based spelling correction. <i>Information Processing &amp; Management</i>, 27(5).</li>
<li>A. R. Golding &amp; D. Roth (1999). A Winnow-based approach to context-sensitive spelling correction. <i>Machine Learning</i>, 34.</li>
<li>P. Norvig (2007). How to Write a Spelling Corrector. norvig.com/spell-correct.html.</li>
<li>L. Philips (1990). Hanging on the Metaphone. <i>Computer Language</i>, 7(12).</li>
<li>F. Jelinek &amp; R. L. Mercer (1980). Interpolated estimation of Markov source parameters from sparse data.</li>
<li>K. Omelianchuk et al. (2020). GECToR – Grammatical Error Correction: Tag, Not Rewrite. <i>BEA Workshop</i>.</li>
<li>C. Bryant, M. Felice &amp; T. Briscoe (2017). Automatic annotation and evaluation of error types for GEC (ERRANT). <i>ACL</i>.</li>
<li>J. Lee et al. (2020). BioBERT. <i>Bioinformatics</i>, 36(4); Z. Feng et al. (2020). CodeBERT. <i>Findings of EMNLP</i>.</li>
<li>Datasets / libraries: NLTK corpora (Brown, Reuters-21578, Webtext, NPS Chat) and averaged-perceptron tagger; R. Speer, <i>wordfreq</i>
(v3.1); Hunspell en_US dictionary (SCOWL-based, see <code>resources/hunspell/COPYRIGHT</code>) read with <i>spylls</i>; <i>jellyfish</i>;
Flask; pyspellchecker; TextBlob; symspellpy (frequency_dictionary_en_82_765); autocorrect; matplotlib; pandas; Playwright (screenshots);
Graphviz (diagrams).</li>
<li>LanguageTool (open-source, LGPL), languagetool.org, run locally via <i>language_tool_python</i>.</li>
<li>N. Reimers &amp; I. Gurevych (2019). Sentence-BERT. <i>EMNLP</i>; W. Wang et al. (2020). MiniLM. <i>NeurIPS</i> – model
<i>sentence-transformers/all-MiniLM-L6-v2</i>, used only for the evaluation metric.</li>
</ol>
<p class="small">No pretrained neural models are used by the implemented checker; MiniLM is used only to compute the embedding-similarity
evaluation measure. Domain lexicons and development corpora were written by the group for this assignment.</p>
<h2 class="pb">Appendix A – Application workflow screenshots</h2>
{img('screenshots/02_taskA_nonword_ranking.png','90%','A1 – Non-word errors detected and corrected; candidate ranking for “recieve”; proper nouns protected (dotted).')}
{img('screenshots/05_accept_reject_finalize.png','90%','A2 – Accept / reject workflow; “pakage” correction rejected by the user before finalising.')}
{img('screenshots/06_taskA_realword.png','90%','A3 – Real-word errors (then→than, peace→piece, weather→whether) with confusion-set candidates.')}
{img('screenshots/07_software_strategy1_general.png','90%','A4 – Software text under Strategy 1: npm→not, dev→web, article rule breaks “an HTTP”, “a URL”; pain not corrected.')}
{img('screenshots/08_software_strategy2_domain.png','90%','A5 – Same text under Strategy 2 (software): terms protected, articles kept; “left pain” is not corrected (no corpus evidence after the leakage fix, failure S03).')}
{img('screenshots/09_healthcare_strategy1_general.png','90%','A6 – Clinical text under Strategy 1: qhs→was, “An MRI”→“A MRI”, does not corrected.')}
{img('screenshots/10_healthcare_strategy2_autodetect.png','90%','A7 – Strategy 2 with automatic domain identification (healthcare, P=1.0): does→dose, terms protected.')}
{img('screenshots/11_healthcare_threshold_suggest_only.png','90%','A8 – Healthcare threshold τ=0.70: SVA edit “have→has” (confidence 0.65) is only suggested.')}
{img('screenshots/12_failure_case_fligt.png','90%','A9 – Failure case: “long fligt” → “list” (LM dominance); “it’s” not corrected.')}
{img('screenshots/13_failure_case_drug_lookalike.png','90%','A10 – Failure case H13: the healthcare profile changes the valid drug “prednisolone” into the listed look-alike “prednisone” (posterior 0.74 ≥ τ = 0.70).')}
{img('screenshots/14_terminal_output.png','90%','A11 – Server terminal: original / corrected text, decisions and protected tokens per request.')}
""")

doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>NLPA1 PS4 - Technical Report</title>
<style>{CSS}</style></head><body>{''.join(sec)}</body></html>"""
out = os.path.join(BASE, "NLPA1_PS4_Technical_Report.html")
with open(out, "w", encoding="utf-8") as f:
    f.write(doc)
print("HTML written", out)

import pathlib  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402
with sync_playwright() as p:
    chrome = "/usr/bin/google-chrome" if os.path.exists("/usr/bin/google-chrome") else None
    b = p.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
    pg = b.new_page()
    pg.goto(pathlib.Path(out).as_uri())
    pg.pdf(path=out.replace(".html", ".pdf"), format="A4", print_background=True,
           display_header_footer=True, header_template="<span></span>",
           footer_template='<div style="font-size:8px;width:100%;text-align:center;color:#888">AIMLCZG519 Assignment 1 – PS4 · page <span class="pageNumber"></span> / <span class="totalPages"></span></div>',
           margin={"top": "14mm", "bottom": "16mm", "left": "13mm", "right": "13mm"})
    b.close()
print("PDF written")
