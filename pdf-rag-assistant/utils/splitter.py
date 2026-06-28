"""
splitter.py
-----------
Phase A, Step 2 of the RAG pipeline: Extracted Text -> Chunks.

Why chunking exists:
LLMs and embedding models have limited context windows, and retrieval
works better on small, focused pieces of text rather than giant blobs.
If we embedded an entire 10-page PDF as ONE vector, that vector would be
a blurry "average" of everything in the document, useless for finding
a specific fact.

We use LangChain's RecursiveCharacterTextSplitter, the industry-standard
default for general text. It tries to split on paragraph breaks first,
then sentences, then words, only falling back to raw character cuts if
it has no other choice. This keeps chunks semantically coherent instead
of slicing mid-sentence.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """
    Splits a long string of text into overlapping chunks.

    Args:
        text: The full extracted text from a PDF (output of loader.py).
        chunk_size: Max characters per chunk.
        chunk_overlap: Characters repeated between consecutive chunks,
                        so context isn't lost at chunk boundaries.

    Returns:
        A list of text chunks (strings).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_text(text)
    return chunks
