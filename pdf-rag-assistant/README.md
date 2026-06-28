# 📄 PDF Chat Assistant (RAG)

Chat with any PDF using Retrieval-Augmented Generation. Upload a document,
ask questions in plain English, and get answers grounded in that document's
actual content — with source citations.

## How it works (architecture)

```
INDEXING (runs once, when you upload a PDF)
PDF → Extract Text → Split into Chunks → Create Embeddings → Store in FAISS

QUERYING (runs every time you ask a question)
Question → Embed Question → Search FAISS → Retrieve Top Chunks →
Build Prompt → Send to LLM → Display Answer + Sources
```

| File | Responsibility |
|---|---|
| `utils/loader.py` | Extracts raw text from the uploaded PDF |
| `utils/splitter.py` | Splits raw text into overlapping chunks |
| `utils/embeddings.py` | Loads the Hugging Face embedding model |
| `utils/vector_store.py` | Builds/saves/loads the FAISS index, runs similarity search |
| `utils/rag.py` | Builds the grounded prompt and calls the LLM (Groq) |
| `app.py` | Streamlit UI — wires everything together |

## Setup

**1. Clone/unzip this folder and move into it**
```bash
cd pdf-rag-assistant
```

**2. Create a virtual environment (recommended)**
```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Get a free Groq API key**
- Go to https://console.groq.com/keys
- Sign up (free) and create an API key

**5. Set up your environment file**
```bash
cp .env.example .env
```
Open `.env` and paste your key:
```
GROQ_API_KEY=gsk_your_actual_key_here
```

**6. Run the app**
```bash
streamlit run app.py
```
It will open in your browser at `http://localhost:8501`.

## Usage

1. Upload a PDF using the sidebar.
2. Click **Process PDF** — this extracts text, chunks it, embeds it, and
   builds a searchable FAISS index. (First run will download a small
   ~80MB embedding model — only happens once.)
3. Ask questions in the chat box. Answers are generated only from your
   PDF's content. Click **View sources** under any answer to see exactly
   which chunks of the document were used.

## Notes & limitations

- **Scanned/image-only PDFs won't work** — this app extracts text, not
  pixels. A scanned contract with no real text layer will show a warning
  and produce no usable chunks. (OCR, e.g. Tesseract, would be needed for
  that — not included here.)
- **Each PDF upload rebuilds the index from scratch** — there's no
  persistence across app restarts. To add persistence, see
  `save_vector_store()` / `load_vector_store()` in `vector_store.py`,
  already implemented but not yet wired into `app.py`.
- **The LLM only sees the top-k retrieved chunks**, not the whole
  document — if your question needs information spread across many
  distant parts of a long PDF, increase `k` in `generate_answer()`
  (in `rag.py`), but be aware larger k means a larger, slower, costlier
  prompt.

## Deployment

**Streamlit Community Cloud (free, easiest):**
1. Push this folder to a GitHub repo.
2. Go to https://share.streamlit.io, connect your repo, set `app.py` as
   the entry point.
3. In the app's "Secrets" settings, add:
   ```
   GROQ_API_KEY = "gsk_your_actual_key_here"
   ```
4. Deploy.

**Note:** never commit your real `.env` file to GitHub — it's already
listed in `.gitignore`.

## Tech stack

- **Streamlit** — UI
- **PyPDF** — PDF text extraction
- **LangChain** — chunking, prompt templating, vector store interface
- **Hugging Face (sentence-transformers)** — local embeddings (free, no API key)
- **FAISS** — vector similarity search
- **Groq (Llama 3.1)** — LLM for answer generation (free tier available)
