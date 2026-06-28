"""
embeddings.py
-------------
Phase A, Step 3 (and Phase B, Step 1) of the RAG pipeline:
Text -> Numerical Vector.

Why embeddings exist:
Computers can't compare meaning between two strings directly. Embeddings
solve this by converting text into a fixed-length list of numbers (a
vector) such that texts with SIMILAR MEANING end up CLOSE TOGETHER in
that numerical space. "The cat sat on the mat" and "A feline rested on
the rug" would have very similar vectors, even though they share almost
no words.

We use a Hugging Face sentence-transformers model
("all-MiniLM-L6-v2") because it:
- Runs fully locally (no API key, no cost, no internet call per request)
- Is small and fast (384-dimensional vectors, ~80MB model)
- Is a well-established industry default for semantic search tasks

Alternative: OpenAI's text-embedding-3-small (paid API, 1536 dimensions,
slightly higher quality but costs money and requires internet).
"""

from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding_model():
    """
    Loads and returns a Hugging Face embedding model instance.

    This model is used in TWO places in our pipeline:
    1. Once per document, to embed every chunk (indexing phase).
    2. Once per user question, to embed the question (query phase).

    Both MUST use the exact same model — otherwise the document vectors
    and the question vector live in different numerical "spaces" and
    similarity comparisons between them become meaningless.

    Returns:
        A LangChain-compatible embedding model object.
    """
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return embedding_model
