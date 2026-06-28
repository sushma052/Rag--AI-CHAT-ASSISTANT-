"""
rag.py
------
Phase B, Steps 3-5 of the RAG pipeline:
Retrieved Chunks -> Prompt -> LLM -> Final Answer.

This is the "Generation" half of Retrieval-Augmented Generation.
We take the chunks vector_store.py retrieved, stuff them into a prompt
template alongside the user's question, and send that to an LLM.

Why Groq:
Groq runs open-source models (like Llama 3) on custom hardware ("LPUs")
that are extremely fast and offer a free tier — good for learning
without needing a credit card. Swapping to OpenAI later is a one-line
change because LangChain wraps both behind the same interface.
"""

import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

PROMPT_TEMPLATE = """You are a helpful assistant that answers questions
based ONLY on the provided context from a PDF document.

If the answer is not contained in the context, say "I cannot find
that information in the document." Do not make up information.

Context:
{context}

Question:
{question}

Answer:"""


def build_prompt(context_chunks: list, question: str) -> str:
    """
    Combines retrieved chunks into a single context string and inserts
    it, along with the user's question, into our prompt template.

    Args:
        context_chunks: List of LangChain Document objects from
                         vector_store.similarity_search().
        question: The user's original question.

    Returns:
        A fully formatted prompt string ready to send to the LLM.
    """
    context_text = "\n\n---\n\n".join(doc.page_content for doc in context_chunks)

    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=question)
    return prompt


def get_llm():
    """
    Initializes and returns the Groq-hosted LLM client.
    Reads the API key from the environment (.env file).
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Did you create a .env file from .env.example?"
        )

    llm = ChatGroq(
        api_key=api_key,
        model="llama-3.1-8b-instant",
        temperature=0,
    )
    return llm


def generate_answer(vector_store, question: str, k: int = 3) -> dict:
    """
    The full Phase B pipeline, wired together end to end:
    1. Retrieve top-k relevant chunks for the question.
    2. Build a grounded prompt from those chunks.
    3. Send the prompt to the LLM.
    4. Return both the answer AND the source chunks (for citation).

    Args:
        vector_store: The FAISS vector store built from the uploaded PDF.
        question: The user's question.
        k: Number of chunks to retrieve.

    Returns:
        A dict: {"answer": str, "sources": list of Document objects}
    """
    retrieved_chunks = vector_store.similarity_search(question, k=k)

    prompt = build_prompt(retrieved_chunks, question)

    llm = get_llm()
    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "sources": retrieved_chunks,
    }
