"""
app.py
------
The Streamlit UI layer. This file's ONLY job is presentation and wiring:
it calls functions from utils/ in the right order and displays results.
No PDF parsing, chunking, or embedding logic should live here directly —
that separation is what "modular project structure" means in practice.

Run with: streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv

from utils.loader import load_pdf
from utils.splitter import split_text
from utils.embeddings import get_embedding_model
from utils.vector_store import create_vector_store, similarity_search
from utils.rag import generate_answer

load_dotenv()  # Reads .env file into environment variables (e.g. GROQ_API_KEY)

st.set_page_config(page_title="PDF Chat Assistant", page_icon="📄", layout="wide")

# --- Session state setup ---
# Streamlit reruns the ENTIRE script top-to-bottom on every interaction
# (every button click, every text input). Without session_state, our
# vector store and chat history would be wiped out every single time.
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = None


# --- Sidebar: PDF upload and indexing ---
with st.sidebar:
    st.header("📄 Upload your PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file is not None:
        if st.button("Process PDF"):
            with st.spinner("Reading PDF..."):
                os.makedirs("data", exist_ok=True)
                temp_path = os.path.join("data", uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                try:
                    raw_text = load_pdf(temp_path)

                    if not raw_text.strip():
                        st.error(
                            "No text could be extracted from this PDF. "
                            "It may be a scanned/image-only document."
                        )
                    else:
                        with st.spinner("Splitting into chunks..."):
                            chunks = split_text(raw_text)

                        with st.spinner("Loading embedding model..."):
                            if st.session_state.embedding_model is None:
                                st.session_state.embedding_model = get_embedding_model()

                        with st.spinner("Creating vector store..."):
                            st.session_state.vector_store = create_vector_store(
                                chunks, st.session_state.embedding_model
                            )

                        st.success(f"Processed! Created {len(chunks)} chunks.")
                        st.session_state.chat_history = []

                except Exception as e:
                    st.error(f"Something went wrong while processing the PDF: {e}")

    st.divider()
    st.caption(
        "This app extracts text from your PDF, splits it into chunks, "
        "embeds them, and lets you ask questions answered ONLY from "
        "that document's content."
    )


# --- Main area: chat interface ---
st.title("💬 Chat with your PDF")

if st.session_state.vector_store is None:
    st.info("Upload and process a PDF from the sidebar to get started.")
else:
    # Display past messages
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("📚 View sources"):
                    for i, doc in enumerate(message["sources"], start=1):
                        st.markdown(f"**Source {i}:**")
                        st.text(doc.page_content[:300] + "...")

    # New question input
    user_question = st.chat_input("Ask a question about your PDF...")

    if user_question:
        st.session_state.chat_history.append(
            {"role": "user", "content": user_question}
        )
        with st.chat_message("user"):
            st.write(user_question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking..."):
                    result = generate_answer(
                        st.session_state.vector_store, user_question
                    )
                st.write(result["answer"])

                with st.expander("📚 View sources"):
                    for i, doc in enumerate(result["sources"], start=1):
                        st.markdown(f"**Source {i}:**")
                        st.text(doc.page_content[:300] + "...")

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    }
                )
            except Exception as e:
                error_msg = f"Error generating answer: {e}"
                st.error(error_msg)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": error_msg}
                )
