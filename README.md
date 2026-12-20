# 🎓 CampusGPT

**AI-powered question answering over PDFs using Retrieval-Augmented Generation (RAG), Gemini and FAISS.**

CampusGPT lets students upload textbooks, notes and question banks as PDFs and ask questions in plain language.
It finds the most relevant passages with FAISS similarity search and has **Gemini 2.5 Flash** answer *only* from
those passages, always showing the source file, page number and similarity score.

```
PDF Upload → Text Extraction → Chunking → Gemini Embeddings → FAISS Index
          → Similarity Search → Context Retrieval → Gemini Answer → Final Answer + Sources
```

---

## Features

| Faculty requirement | Where it lives |
|---|---|
| RAG chatbot | **Chatbot** page, `backend/rag_pipeline.py` |
| Professional frontend | Streamlit app with custom dark navy / purple / blue theme (`frontend/styles.css`) |
| Upload & process PDFs (multiple) | **Documents** page, `backend/pdf_processor.py` |
| Extract text and chunk | `load_pdf`, `chunk_pages` (150-word chunks, 30-word overlap, page-exact) |
| Gemini embeddings | `backend/embeddings.py` (`gemini-embedding-001`) |
| FAISS vector store + similarity search | `VectorStore` (`IndexFlatIP` over L2-normalised vectors = cosine similarity) |
| Answers with Gemini 2.5 Flash | `GeminiGenerator` |
| Similarity scores + retrieved context | Score bars and an expandable *Retrieved context* panel under every answer |
| Source names and page references | Citation chips + `(Source: file.pdf, Page: 3)` inside answers |
| Unique features | Document isolation, summaries, chat export, suggested questions, analytics (below) |
| GitHub + deployment ready | `.gitignore`, `.env.example`, `render.yaml`, Streamlit Cloud instructions |

**Extra features (all functional):** multiple-PDF upload · duplicate detection (by file content) · remove a document with
automatic index rebuild · **document scope selector** (search only the PDFs you pick, so unrelated documents never mix) ·
refusal when nothing relevant is found (“I couldn't find that information in the uploaded PDF(s).”) · AI-generated
suggested questions · per-document study summaries (download as `.md`) · chat history download (`.md` / `.json`) ·
analytics page (document stats, similarity distribution, retrieval usage, question log) · persistent index across restarts.

---

## Quick start (local)

**Requirements:** Python 3.10+ and a free Gemini API key from <https://aistudio.google.com/apikey>.

```bash
# 1. Extract CampusGPT_Minor_Project.zip, then open a terminal in the CampusGPT folder
cd CampusGPT

# 2. Create and activate a virtual environment
python -m venv .venv
#   Windows (PowerShell):  .venv\Scripts\Activate.ps1
#   Windows (cmd):         .venv\Scripts\activate.bat
#   macOS / Linux:         source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key
copy .env.example .env        # Windows      (macOS/Linux: cp .env.example .env)
#    open .env and set GEMINI_API_KEY=<your key>

# 5. Run
streamlit run app.py
```

The app opens at <http://localhost:8501>. Then:

1. Go to **Documents**, drop in one or more PDFs (try `sample_data/AI_data_sample.pdf`) and click **Process**.
2. Go to **Chatbot** and ask a question, e.g. *“What is the difference between AI and ML?”*
3. Open **Retrieved context** under the answer to see the chunks, pages and similarity scores.
4. Check **Analytics** for statistics. Use **Summarize** on the Documents page for study notes.

> You can also skip `.env` and paste the key into **Settings** in the sidebar. It is kept in memory for that browser
> session only and is never written to disk.

---

## Configuration

All settings are environment variables (in `.env` locally, or the host's dashboard when deployed). Only `GEMINI_API_KEY` is required.

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | – | Your Gemini API key (`GOOGLE_API_KEY` also works) |
| `GEN_MODEL_NAME` | `gemini-2.5-flash` | Answer-generation model |
| `EMBED_MODEL_NAME` | `gemini-embedding-001` | Embedding model |
| `EMBED_DIM` | `768` | Embedding size (the model supports up to 3072; vectors are re-normalised) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `150` / `30` | Words per chunk / overlap (same as the notebook) |
| `TOP_K` | `4` | Chunks retrieved per question (also adjustable in the sidebar) |
| `MIN_SCORE` | `0.30` | Minimum cosine similarity for a chunk to count as relevant (also in the sidebar) |
| `MAX_UPLOAD_MB` | `50` | Per-file upload limit |
| `PERSIST_INDEX` | `true` | Save the index to `data/` and PDFs to `uploads/`. Use `false` on a public demo |

If you change `EMBED_DIM` or the embedding model after indexing, delete the `data/` contents and re-upload your PDFs.

---

## Project structure

```
CampusGPT/
├── app.py                  # Streamlit entry point: layout, sidebar, routing
├── backend/
│   ├── config.py           # Environment-based configuration (no secrets in code)
│   ├── pdf_processor.py    # load_pdf, load_multiple_pdfs, chunk_pages  (notebook modules 1-2)
│   ├── embeddings.py       # Gemini embedding + generation clients with retry/error handling
│   └── rag_pipeline.py     # VectorStore (FAISS), retrieve, build_prompt, ask, summaries (modules 4-9)
├── frontend/
│   ├── styles.css          # Theme and component styling
│   ├── components.py       # Cards, chips, score bars, icons
│   ├── state.py            # Session state and pipeline construction
│   └── views.py            # Home, Chatbot, Documents, Analytics pages
├── tests/                  # Offline pytest suite (no API key needed)
├── sample_data/            # AI_data_sample.pdf for demos
├── notebooks/              # Your original notebook (API key removed)
├── uploads/  data/         # Runtime storage (git-ignored)
├── .streamlit/config.toml  # Theme and server settings
├── .env.example  .gitignore  requirements.txt  requirements-dev.txt  render.yaml
└── README.md
```

### What changed from the original notebook

The retrieval logic, prompt, chunk sizes and function names are preserved. Only genuine problems were changed:

| Notebook | Project | Why |
|---|---|---|
| `google.generativeai` | `google-genai` | The old package is deprecated (the notebook printed this warning) |
| API key typed in a cell | `.env` / environment variable | Secrets must never be in code or GitHub |
| One API call per chunk | Batched embeddings with retry on 429/5xx | Much faster; survives rate limits |
| Globals (`chat_history`, index) | `VectorStore` + per-session state | Needed for multi-user UI, removal and re-indexing |
| `\x7f` bullet characters in text | Cleaned in `clean_text` | They appeared in the retrieved chunks |
| `overlap >= chunk_size` loops forever | Validated | Prevents a hang |
| Always sent top-k to the model | Relevance threshold, then “not found” | Stops answers invented from unrelated text |
| Single document set | Duplicate detection, removal with index rebuild, document scope | Document-management requirements |

---

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The suite runs **offline** (no API key, no network): it uses a deterministic fake embedder and a fake Gemini SDK client,
so every line of CampusGPT's own code runs, including the real `EmbeddingClient`/`GeminiGenerator` classes, retry logic,
FAISS indexing and the Streamlit UI (driven headlessly with Streamlit's `AppTest`). It covers PDF extraction, chunking,
embeddings, FAISS search, multiple PDFs, duplicates, removal + re-indexing, persistence, document isolation, chat,
summaries, error handling, and secret scanning.

**What the offline tests cannot prove:** answer *quality* and the real Gemini service (key validity, quotas, model
availability). Do a quick live check with your own key using the steps in *Quick start*; the sample PDF is included for that.

---

## Deployment

### Option A: Streamlit Community Cloud (easiest)

1. Push the project to GitHub (see below).
2. Go to <https://share.streamlit.io> → **New app** → pick the repo, branch `main`, main file `app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   PERSIST_INDEX = "false"
   ```
4. Deploy. `PERSIST_INDEX = "false"` gives every visitor a private, temporary index (the free tier has no permanent disk).

### Option B: Render

1. Push to GitHub, then in Render choose **New → Blueprint** and select the repo (it reads `render.yaml`).
2. When prompted, enter `GEMINI_API_KEY`. The key is stored only in Render, not in Git.

### Push to GitHub

```bash
git init
git add .
git status                       # confirm .env is NOT listed
git commit -m "CampusGPT: RAG chatbot with Gemini and FAISS"
git branch -M main
git remote add origin https://github.com/<your-username>/CampusGPT.git
git push -u origin main
```

---

## Security

- The API key is read only from the environment (`.env` locally, platform secrets when deployed). It is not in the code,
  the frontend or the repository; `.env` is in `.gitignore` and `tests/test_security_and_structure.py` scans for leaked keys.
- **Your original notebook contained a real API key. Revoke it** at <https://aistudio.google.com/apikey> and create a new one,
  because anyone who has seen that notebook can use it. The copy in `notebooks/` has the key removed.
- Uploaded filenames are sanitised, PDF text is treated as data (the prompt tells Gemini to ignore instructions inside documents).

## Limitations and notes

- Only **text-based PDFs** are supported. Scanned/image-only PDFs have no extractable text and are rejected with a clear message (no OCR).
- Chat history and the question log live in the browser session (use the download buttons to keep them); documents and summaries persist when `PERSIST_INDEX=true`.
- With `PERSIST_INDEX=true` on a shared server, all visitors share one document set. That is intended for local use; use `false` for public demos.
- The free Gemini tier has rate limits. Large PDFs may take a while and the app retries automatically when it is throttled.
- The relevance threshold (`MIN_SCORE`) is a heuristic. If valid questions are refused, lower it in **Settings**; if off-topic questions get answers, raise it.

## Troubleshooting

| Problem | Fix |
|---|---|
| “No Gemini API key found” banner | Create `.env` from `.env.example` and set `GEMINI_API_KEY`, then restart |
| “API key was rejected” | The key is wrong/revoked, or the Gemini API is not enabled for it |
| “rate limit or quota reached” | Wait a minute and retry, or use a key with higher quota |
| “No extractable text” | The PDF is scanned images; use a text-based PDF |
| `faiss` fails to install | Use Python 3.10–3.12 and `pip install --upgrade pip` first |
| Old/odd results after changing `EMBED_DIM` | Empty the `data/` folder and re-upload your PDFs |

## Tech stack

Python · Streamlit · Google Gemini API (`gemini-2.5-flash`, `gemini-embedding-001`) · FAISS · PyPDF · NumPy · pandas · python-dotenv

Built as a college minor project.
