"""
loader.py
---------
Responsible for ONE job: turning a PDF file into raw text.
This is Phase A, Step 1 of the RAG pipeline: PDF -> Extracted Text.
"""

from pypdf import PdfReader


def load_pdf(file_path: str) -> str:
    """
    Extracts all text from a PDF file and returns it as a single string.

    Args:
        file_path: Path to the PDF file on disk.

    Returns:
        A single string containing the text of every page, concatenated.
        Returns an empty string if the PDF has no extractable text
        (e.g. a scanned/image-only PDF).
    """
    reader = PdfReader(file_path)

    full_text = ""
    for page_number, page in enumerate(reader.pages):
        page_text = page.extract_text()

        if page_text:
            full_text += page_text + "\n"
        else:
            print(f"Warning: page {page_number + 1} had no extractable text.")

    return full_text
