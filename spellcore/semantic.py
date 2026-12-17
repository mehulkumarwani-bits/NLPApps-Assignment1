"""
semantic.py - OPTIONAL embedding-based semantic similarity (evaluation only).

Why this exists
---------------
The rule-based "semantic preservation" metric in metrics.py (a sentence is
meaning-preserving if it has no wrong / unnecessary edit) is reference-based and
strict, but it is close to the false-correction rate and is not an independent view.
As a second, model-based measure we compute the cosine similarity between sentence
embeddings of the EXPECTED sentence (the writer's intended meaning) and the
GENERATED sentence:

    sem_cos(s) = cos( E(expected_s), E(generated_s) )      E = all-MiniLM-L6-v2

and report its mean and minimum per strategy. The probe pairs in
evaluate_task_b.py show the main weakness of this measure: embeddings are almost
blind to single-token polarity / identity flips (hypotensive vs hypertensive,
async vs sync, prednisolone vs prednisone score ~0.9+), exactly the edits that
matter most in clinical and technical text. That is why the proposed architecture
combines an embedding check with explicit antonym / entity / number invariance rules.

The web app and the core checker never import this module; it needs
`pip install sentence-transformers` (pulls PyTorch) and downloads the model once
(~90 MB) from the Hugging Face hub. If unavailable, available() returns False and
the evaluation scripts skip the embedding columns.
"""
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model = None


def available():
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def cosine_pairs(pairs):
    """pairs: list of (a, b) sentences -> list of cosine similarities (floats in [-1, 1])."""
    if not pairs:
        return []
    model = _get_model()
    a = model.encode([p[0] for p in pairs], normalize_embeddings=True)
    b = model.encode([p[1] for p in pairs], normalize_embeddings=True)
    # rows are L2-normalised, so the dot product is the cosine
    return [float((x * y).sum()) for x, y in zip(a, b)]
