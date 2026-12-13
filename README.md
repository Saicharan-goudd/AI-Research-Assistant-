# AI Research Assistant Using RAG

A small, GitHub-ready Streamlit app for asking natural-language questions about research papers and other text-based PDFs. It extracts page text, splits it into overlapping chunks, creates embeddings, stores them in an in-memory Chroma collection, retrieves relevant passages, and asks an OpenAI chat model to answer with filename and page citations.

## What it does

- Accepts up to 10 PDFs at a time, up to 25 MB each.
- Extracts text page-by-page and preserves source filename and page metadata.
- Splits text into 1,000-character chunks with 150-character overlap.
- Embeds chunks with OpenAI embeddings and indexes them in Chroma.
- Retrieves up to 8 relevant passages for a question.
- Answers from retrieved text and shows the supporting excerpts.
- Keeps API keys in `.env`; `.gitignore` excludes that file.

## Requirements

- Python 3.11 or 3.12 (recommended)
- An OpenAI API key with access to the selected chat and embedding models
- Internet connection while installing dependencies and using the API

## Install and run on Windows

Open PowerShell in the extracted `ai-research-assistant-rag` folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
streamlit run app.py
```

In `.env`, replace `your_api_key_here` with your own key. Save the file, then in the browser upload PDFs in the sidebar and select **Build / replace knowledge base**. Ask a question in the chat box after indexing finishes.

If PowerShell cannot find Python 3.12, install Python 3.12 and enable the Python Launcher, or use `python -m venv .venv` with a Python 3.11 or 3.12 installation.

## Install and run on macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` to add your key, then run:

```bash
streamlit run app.py
```

## Configuration

```dotenv
OPENAI_API_KEY=your_api_key_here
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

Change the model names if your account uses different supported models. Never add a real key to source code or commit `.env`.

## Run the checks

Windows PowerShell:

```powershell
pip install -r requirements-dev.txt
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
python -m pytest -q
```

macOS or Linux:

```bash
pip install -r requirements-dev.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

The checks cover filename sanitization, source/page metadata, invalid file handling, and chunk splitting. They do not call OpenAI. A real answer requires a valid API key and API access.

## Push to GitHub

Create an empty repository on GitHub. From this project folder, replace the example URL and run:

```bash
git init
git add .
git commit -m "Add AI research assistant using RAG"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

## Limitations and privacy

- Scanned PDFs without a text layer need OCR before upload.
- The Chroma index is in memory for the current Streamlit session. Restarting the app clears it; upload and index the PDFs again.
- PDF text is sent to the configured embedding provider. Retrieved text excerpts are sent to the configured chat model. Do not upload confidential material unless you are authorized to share it with those providers.
- Model answers can be wrong. Open the cited page and verify important claims.
- No RAG accuracy score or evaluation result is claimed by this project.

## Project layout

```text
ai-research-assistant-rag/
├── app.py
├── rag_assistant/
│   ├── __init__.py
│   └── core.py
├── tests/
│   └── test_core.py
├── .streamlit/config.toml
├── .env.example
├── .gitignore
├── requirements.txt
└── requirements-dev.txt
```
