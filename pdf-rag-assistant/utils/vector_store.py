"""
vector_store.py
----------------
Phase A, Step 4 of the RAG pipeline: Embeddings -> Stored & Searchable Index.
Also handles Phase B, Step 2: Similarity Search.

Why FAISS:
FAISS (Facebook AI Similarity Search) is a library built specifically for
fast nearest-neighbor search over millions of vectors. A naive Python
loop comparing a query vector to every stored vector (brute force) works
fine for a few hundred chunks, but FAISS uses optimized indexing
structures so search stays fast even as the document collection grows.

Alternative vector databases: Pinecone, Weaviate, Chroma, Qdrant.
FAISS is chosen here because it:
- Runs fully in-memory / locally (no external service, no API key)
- Is free and open-source
- Is widely used in production RAG systems and is the most common
  "first vector store" taught in industry tutorials and interviews
"""

from langchain_community.vectorstores import FAISS


def create_vector_store(chunks: list[str], embedding_model):
    """
    Embeds a list of text chunks and stores them in a FAISS index.

    Args:
        chunks: List of text chunks (output of splitter.py).
        embedding_model: The embedding model from embeddings.py.

    Returns:
        A FAISS vector store object, ready for similarity search.
    """
    vector_store = FAISS.from_texts(texts=chunks, embedding=embedding_model)
    return vector_store


def save_vector_store(vector_store, path: str = "data/faiss_index"):
    """Persists the FAISS index to disk so we don't have to re-embed on every run."""
    vector_store.save_local(path)


def load_vector_store(embedding_model, path: str = "data/faiss_index"):
    """Loads a previously saved FAISS index from disk."""
    return FAISS.load_local(
        path, embedding_model, allow_dangerous_deserialization=True
    )


def similarity_search(vector_store, query: str, k: int = 3):
    """
    Finds the k most semantically similar chunks to the user's query.

    Args:
        vector_store: The FAISS vector store.
        query: The user's question (raw text — FAISS embeds it internally
               using the same embedding_model it was built with).
        k: Number of top matching chunks to retrieve.

    Returns:
        A list of LangChain Document objects, each containing the
        matched chunk's text and metadata.
    """
    results = vector_store.similarity_search(query, k=k)
    return results
