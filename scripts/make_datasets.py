"""
make_datasets.py - writes the labelled evaluation / development datasets as CSV.

All corrections are token-aligned 1:1 (token i of `original` corresponds to
token i of `expected`) so that token-level metrics are well defined.

  data/taskA_eval.csv  45 sentences, 6 categories            (evaluation only)
  data/taskA_dev.csv   24 sentences                          (parameter tuning only)
  data/taskB_eval.csv  28 sentences, 14 healthcare + 14 software (evaluation only)
  data/taskB_dev.csv   12 sentences, 6 per domain            (choosing mu / tau only)
"""
import csv
import os
import re
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from spellcore.tokenizer import words  # noqa: E402

# Leakage guard: no domain-corpus line may share a word n-gram of this length with any
# Task B evaluation sentence (see check_corpus_overlap below).
OVERLAP_N = 4

# ----------------------------------------------------------------- Task A  (category, original, expected)
TASK_A = [
    # NW: non-word errors (covers insertion, deletion, substitution, transposition)
    ("NW", "I will recieve the documents by Friday.", "I will receive the documents by Friday.", "transposition"),
    ("NW", "The goverment announced a new policy yesterday.", "The government announced a new policy yesterday.", "deletion"),
    ("NW", "We need to acommodate more guests this year.", "We need to accommodate more guests this year.", "deletion"),
    ("NW", "He definately wants to join the team.", "He definitely wants to join the team.", "substitution"),
    ("NW", "The comittee will meet on Monday.", "The committee will meet on Monday.", "deletion"),
    ("NW", "Please seperate the old files from the new ones.", "Please separate the old files from the new ones.", "substitution"),
    ("NW", "The meeting lasted untill midnight.", "The meeting lasted until midnight.", "insertion"),
    ("NW", "It was an embarasing moment for everyone.", "It was an embarrassing moment for everyone.", "deletion x2"),
    # RW: real-word contextual errors
    ("RW", "Their going to the market this afternoon.", "They're going to the market this afternoon.", "homophone"),
    ("RW", "I would like a peace of cake.", "I would like a piece of cake.", "homophone"),
    ("RW", "She could not decide weather to stay or leave.", "She could not decide whether to stay or leave.", "homophone"),
    ("RW", "The dog wagged it's tail happily.", "The dog wagged its tail happily.", "apostrophe"),
    ("RW", "He is taller then his brother.", "He is taller than his brother.", "near-homophone"),
    ("RW", "Please except my apology for the delay.", "Please accept my apology for the delay.", "near-homophone"),
    ("RW", "We will meet again next weak.", "We will meet again next week.", "homophone"),
    ("RW", "The new law will effect thousands of workers.", "The new law will affect thousands of workers.", "near-homophone"),
    # MULTI: several errors in one sentence (non-word + real-word mixes)
    ("MULTI", "Teh studnets were reddy for the exam.", "The students were ready for the exam.", ""),
    ("MULTI", "I beleive their is a problm with the sistem.", "I believe there is a problem with the system.", ""),
    ("MULTI", "We recieved you're letter last weak.", "We received your letter last week.", ""),
    ("MULTI", "The resturant was to crowded for us.", "The restaurant was too crowded for us.", ""),
    ("MULTI", "Pleese chek the adress before sending.", "Please check the address before sending.", ""),
    ("MULTI", "His freind lent him a peice of paper.", "His friend lent him a piece of paper.", ""),
    ("MULTI", "The wether was beutiful during our vacaton.", "The weather was beautiful during our vacation.", ""),
    # AMB: several plausible candidates, context decides
    ("AMB", "The acress gave a stunning performance.", "The actress gave a stunning performance.", "across/actress/access"),
    ("AMB", "He put the book on the tabel.", "He put the book on the table.", "table/label/tabla"),
    ("AMB", "She bought a new dres for the party.", "She bought a new dress for the party.", "dress/dries/dyes"),
    ("AMB", "The plane landed after a long fligt.", "The plane landed after a long flight.", "flight/fight/flit"),
    ("AMB", "Please sit on the chiar.", "Please sit on the chair.", "chair/choir"),
    ("AMB", "He wants to lern French.", "He wants to learn French.", "learn/lean/fern"),
    ("AMB", "The thief tried to stael the car.", "The thief tried to steal the car.", "steal/steel/stall"),
    # PN: proper nouns & domain terminology (must be preserved)
    ("PN", "Satya Nadella spoke about Azure at the conference in Hyderabad.", "Satya Nadella spoke about Azure at the conference in Hyderabad.", "names"),
    ("PN", "We deployed the service on Kubernetes using Helm charts.", "We deployed the service on Kubernetes using Helm charts.", "tech"),
    ("PN", "The patient was prescribed metformin and atorvastatin.", "The patient was prescribed metformin and atorvastatin.", "drugs"),
    ("PN", "Our team uses PyTorch and TensorFlow for NLP research.", "Our team uses PyTorch and TensorFlow for NLP research.", "mixed case"),
    ("PN", "Priyanka visited Thiruvananthapuram with her friend Aarav last summer.", "Priyanka visited Thiruvananthapuram with her friend Aarav last summer.", "Indian names"),
    ("PN", "The HbA1c test and the eGFR were normal.", "The HbA1c test and the eGFR were normal.", "alphanumeric"),
    ("PN", "Rahul recieved an email from BITS Pilani about the WILP program.", "Rahul received an email from BITS Pilani about the WILP program.", "PN + error"),
    # OK: correct sentences (no modification expected)
    ("OK", "The quick brown fox jumps over the lazy dog.", "The quick brown fox jumps over the lazy dog.", ""),
    ("OK", "She went to the market to buy some fresh vegetables.", "She went to the market to buy some fresh vegetables.", ""),
    ("OK", "There are two reasons why the project was delayed.", "There are two reasons why the project was delayed.", ""),
    ("OK", "It is quite cold outside, so wear a warm jacket.", "It is quite cold outside, so wear a warm jacket.", ""),
    ("OK", "Their house is near the river, and they love it there.", "Their house is near the river, and they love it there.", ""),
    ("OK", "I would rather walk than take the bus today.", "I would rather walk than take the bus today.", ""),
    ("OK", "The effect of the new policy will be visible next year.", "The effect of the new policy will be visible next year.", ""),
    ("OK", "Your keys are on the table by the door.", "Your keys are on the table by the door.", ""),
]

TASK_A_DEV = [
    ("NW", "I recieved your mesage yesterday.", "I received your message yesterday."),
    ("NW", "The begining of the film was boring.", "The beginning of the film was boring."),
    ("NW", "She is a very inteligent student.", "She is a very intelligent student."),
    ("NW", "The enviroment must be protected.", "The environment must be protected."),
    ("NW", "We will discus the plan tomorow.", "We will discuss the plan tomorrow."),
    ("RW", "There car is parked outside.", "Their car is parked outside."),
    ("RW", "I need to by some milk.", "I need to buy some milk."),
    ("RW", "Can you here the music?", "Can you hear the music?"),
    ("RW", "She is to tired to work.", "She is too tired to work."),
    ("RW", "The principle of the school spoke.", "The principal of the school spoke."),
    ("RW", "This is quiet a surprise.", "This is quite a surprise."),
    ("MULTI", "Thier freinds arrived erly.", "Their friends arrived early."),
    ("MULTI", "I dont no the answer.", "I dont know the answer."),
    ("AMB", "The cat sat on the mta.", "The cat sat on the mat."),
    ("AMB", "He drank a glass of mlik.", "He drank a glass of milk."),
    ("PN", "Ananya works at Wipro in Chennai.", "Ananya works at Wipro in Chennai."),
    ("PN", "We use GitHub and Jira every day.", "We use GitHub and Jira every day."),
    ("OK", "The children played in the garden.", "The children played in the garden."),
    ("OK", "He knew the new rules by heart.", "He knew the new rules by heart."),
    ("OK", "We walked through the park after dinner.", "We walked through the park after dinner."),
    ("OK", "It is too late to change the plan now.", "It is too late to change the plan now."),
    ("OK", "The weather was lovely last weekend.", "The weather was lovely last weekend."),
    ("OK", "They're waiting for us at the station.", "They're waiting for us at the station."),
    ("OK", "Its color changed after the rain.", "Its color changed after the rain."),
]

# ----------------------------------------------------------------- Task B (id, domain, categories, original, expected, protected terms, note)
TASK_B = [
    ("H01", "healthcare", "TERM", "Pt c/o SOB and was started on furosemide 40 mg po bid.",
     "Pt c/o SOB and was started on furosemide 40 mg po bid.", "Pt;c/o;SOB;furosemide;po;bid", "clinical abbreviations"),
    ("H02", "healthcare", "SPELL+GRAM", "The patient have a hx of hypertention and diabetis.",
     "The patient has a hx of hypertension and diabetes.", "hx", "SVA + 2 spelling"),
    ("H03", "healthcare", "CROSS-MEANING", "Increase the does of insulin if glucose remains high.",
     "Increase the dose of insulin if glucose remains high.", "insulin", "dose/does real-word"),
    ("H04", "healthcare", "DOMAIN-STRUCT", "An MRI of the knee was ordered and an ECG was normal.",
     "An MRI of the knee was ordered and an ECG was normal.", "MRI;ECG", "a/an before initialisms"),
    ("H05", "healthcare", "DOMAIN-STRUCT", "A UTI was suspected and an NG tube was placed.",
     "A UTI was suspected and an NG tube was placed.", "UTI;NG", "a/an before initialisms"),
    ("H06", "healthcare", "MULTI-CAND", "The pateint was given paracetamol for the feaver.",
     "The patient was given paracetamol for the fever.", "paracetamol", "patient/patent; fever/feather"),
    ("H07", "healthcare", "MEANING-RISK", "Hold metformin and start insluin 10 units qhs.",
     "Hold metformin and start insulin 10 units qhs.", "metformin;qhs", "qhs must not become 'has/his'"),
    ("H08", "healthcare", "CROSS-MEANING", "The patience were reviewed on the ward this morning.",
     "The patients were reviewed on the ward this morning.", "ward", "patience/patients real-word"),
    ("H09", "healthcare", "CORRECT", "Vitals remained stable and the patient went home on day four.",
     "Vitals remained stable and the patient went home on day four.", "Vitals", "no change"),
    ("H10", "healthcare", "MULTI-CAND", "Continue atorvastin 40 mg qhs and recheck the lipids.",
     "Continue atorvastatin 40 mg qhs and recheck the lipids.", "qhs", "misspelt drug name"),
    ("H11", "healthcare", "MEANING-RISK", "The pt is hypotensive, so hold the amlodipine.",
     "The pt is hypotensive, so hold the amlodipine.", "pt;hypotensive;amlodipine", "hypo- vs hyper- reversal risk"),
    ("H12", "healthcare", "SPELL+GRAM", "She have dyspnea on exertion and her sats is low.",
     "She has dyspnea on exertion and her sats are low.", "dyspnea;sats", "2 x SVA"),
    ("S01", "software", "TERM", "Run npm install and then start the dev server on localhost.",
     "Run npm install and then start the dev server on localhost.", "npm;dev;localhost", "CLI terms"),
    ("S02", "software", "SPELL+GRAM", "The function return a JSON object when the requst succeeds.",
     "The function returns a JSON object when the request succeeds.", "JSON", "SVA + spelling"),
    ("S03", "software", "CROSS-MEANING", "The left pain shows the list of open files.",
     "The left pane shows the list of open files.", "", "pane/pain real-word"),
    ("S04", "software", "DOMAIN-STRUCT", "Send an HTTP request to the auth endpoint with a URL parameter.",
     "Send an HTTP request to the auth endpoint with a URL parameter.", "HTTP;auth;endpoint;URL", "a/an before initialisms"),
    ("S05", "software", "TERM", "Use kubectl to apply the config and check the pods.",
     "Use kubectl to apply the config and check the pods.", "kubectl;config;pods", "tool names"),
    ("S06", "software", "MULTI-CAND", "The cahce stores the reslt of each query.",
     "The cache stores the result of each query.", "query", "cache/cached; result/rest"),
    ("S07", "software", "MEANING-RISK", "Set the flag to false to disable async loading.",
     "Set the flag to false to disable async loading.", "async", "async -> sync reverses meaning"),
    ("S08", "software", "CROSS-MEANING", "Loose coupling makes the services easier to test.",
     "Loose coupling makes the services easier to test.", "Loose;coupling", "loose valid here"),
    ("S09", "software", "CORRECT", "The script reads the input file and writes the output to stdout.",
     "The script reads the input file and writes the output to stdout.", "stdout", "stdout -> stout?"),
    ("S10", "software", "SPELL+GRAM", "The tests passes after we refactored the parser and updated the depedencies.",
     "The tests pass after we refactored the parser and updated the dependencies.", "refactored;parser", "SVA + spelling"),
    ("S11", "software", "MULTI-CAND", "Deploy the image with kubernets and monitor the logs.",
     "Deploy the image with kubernetes and monitor the logs.", "", "misspelt tool name"),
    ("S12", "software", "CORRECT", "The repo uses a monorepo layout with separate envs for staging and prod.",
     "The repo uses a monorepo layout with separate envs for staging and prod.", "repo;monorepo;envs;staging;prod", "jargon"),
    # UNLISTED-TERM: correct domain terms that are NOT in the domain lexicon but lie within
    # Damerau-Levenshtein 2 of a term that IS (look-alike names). Strategy 2's domain-lexicon
    # candidate generator can "repair" them into the listed term - the kind of confident wrong
    # edit the domain thresholds exist to block. Selected by this mechanism (written before
    # running the system), not by searching for sentences that fail.
    ("H13", "healthcare", "UNLISTED-TERM", "Start prednisolone 5 mg po daily for the flare.",
     "Start prednisolone 5 mg po daily for the flare.", "prednisolone;po", "prednisolone vs listed prednisone"),
    ("H14", "healthcare", "UNLISTED-TERM", "Switch the omeprazole to esomeprazole 20 mg daily.",
     "Switch the omeprazole to esomeprazole 20 mg daily.", "omeprazole;esomeprazole", "esomeprazole vs listed omeprazole"),
    ("S13", "software", "UNLISTED-TERM", "Restart dockerd after you change the daemon settings.",
     "Restart dockerd after you change the daemon settings.", "dockerd;daemon", "dockerd vs listed docker"),
    ("S14", "software", "UNLISTED-TERM", "Run eslint on the changed files before you push.",
     "Run eslint on the changed files before you push.", "eslint", "eslint vs listed lint"),
]

TASK_B_DEV = [
    ("HD1", "healthcare", "Give the pt acetaminophen 650 mg po prn.", "Give the pt acetaminophen 650 mg po prn."),
    ("HD2", "healthcare", "The doctor reviewed the labs and the vitals.", "The doctor reviewed the labs and the vitals."),
    ("HD3", "healthcare", "Reduce the dose of heparin before surgery.", "Reduce the dose of heparin before surgery."),
    ("HD4", "healthcare", "The nurse cheked the bp twice.", "The nurse checked the bp twice."),
    ("HD5", "healthcare", "An EKG and a CBC were ordered.", "An EKG and a CBC were ordered."),
    ("HD6", "healthcare", "Patient denys chest pain.", "Patient denies chest pain."),
    ("SD1", "software", "Clone the repo and run the tests.", "Clone the repo and run the tests."),
    ("SD2", "software", "The api returns an error when the token expires.", "The api returns an error when the token expires."),
    ("SD3", "software", "Update the config and restart the sevice.", "Update the config and restart the service."),
    ("SD4", "software", "An SSH key is required for the deploy.", "An SSH key is required for the deploy."),
    ("SD5", "software", "The cache was cleared by the cron job.", "The cache was cleared by the cron job."),
    ("SD6", "software", "Check the stderr output for the eror.", "Check the stderr output for the error."),
]


def _check(o, e, key):
    a, b = words(o), words(e)
    assert len(a) == len(b), f"{key}: token count differs\n{a}\n{b}"


def main():
    os.makedirs(os.path.join(BASE, "data"), exist_ok=True)
    with open(os.path.join(BASE, "data", "taskA_eval.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "original", "expected", "error_note", "n_errors"])
        for i, (c, o, e, n) in enumerate(TASK_A, 1):
            _check(o, e, i)
            ne = sum(x != y for x, y in zip(words(o), words(e)))
            w.writerow([f"A{i:02d}", c, o, e, n, ne])
    with open(os.path.join(BASE, "data", "taskA_dev.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "original", "expected"])
        for i, (c, o, e) in enumerate(TASK_A_DEV, 1):
            _check(o, e, f"dev{i}")
            w.writerow([f"D{i:02d}", c, o, e])
    with open(os.path.join(BASE, "data", "taskB_eval.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "domain", "categories", "original", "expected", "protected_terms", "note", "n_errors"])
        for row in TASK_B:
            _check(row[3], row[4], row[0])
            ne = sum(x != y for x, y in zip(words(row[3]), words(row[4])))
            w.writerow(list(row) + [ne])
    with open(os.path.join(BASE, "data", "taskB_dev.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "domain", "original", "expected"])
        for row in TASK_B_DEV:
            _check(row[2], row[3], row[0])
            w.writerow(row)
    check_corpus_overlap()
    print(f"Task A eval={len(TASK_A)} dev={len(TASK_A_DEV)} | Task B eval={len(TASK_B)} dev={len(TASK_B_DEV)}")


def _ngrams(text, n=OVERLAP_N):
    """Lower-cased word n-grams of a sentence (punctuation ignored, so 'c/o' -> 'c', 'o')."""
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def check_corpus_overlap():
    """Evaluation / development separation (Task B requirement).

    A whole-sentence check is not enough: a corpus line such as "The left pane shows the
    file tree" does not contain the evaluation sentence S03 verbatim, yet it gives the domain
    LM the exact trigram that decides the S03 answer (pain -> pane). We therefore reject any
    domain-corpus line that shares a word 4-gram with the original OR expected text of any
    Task B evaluation sentence.
    """
    eval_grams = {}
    for row in TASK_B:
        for g in _ngrams(row[3]) | _ngrams(row[4]):
            eval_grams.setdefault(g, set()).add(row[0])
    clashes = []
    for dom in ("healthcare", "software"):
        path = os.path.join(BASE, "resources", "domain", f"{dom}_corpus.txt")
        for ln, line in enumerate(open(path), 1):
            for g in _ngrams(line):
                if g in eval_grams:
                    clashes.append(f"{dom}_corpus.txt:{ln} shares '{' '.join(g)}' with {sorted(eval_grams[g])}")
    assert not clashes, "domain corpus overlaps the evaluation set:\n  " + "\n  ".join(clashes)


if __name__ == "__main__":
    main()
