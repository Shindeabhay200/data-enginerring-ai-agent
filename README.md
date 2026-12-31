# Data Engineering AI Agent

A modular Python AI agent built with the **Google Gemini API (`google-genai` SDK)** and **Streamlit** to analyze:

- **PySpark code** — driver OOM risks (`.collect()`, `.toPandas()`), Python UDF overhead, `crossJoin`, `inferSchema=True`, shuffle/partition pitfalls, and repeated actions without caching.
- **SQL queries** — `SELECT *`, unsafe `UPDATE`/`DELETE` without `WHERE`, `CROSS JOIN`, leading wildcard `LIKE`, `NOT IN (SELECT ...)` NULL risks, non-SARGable predicates, and dialect-aware rewrites.
- **Pipeline logs** — Spark, Airflow, and ETL error parsing, level counts, timestamp ranges, signature matching (`OutOfMemoryError`, `FetchFailedException`, `AnalysisException`, etc.), smart truncation for large logs, and root-cause analysis.

Each analyzer runs **fast deterministic static checks** locally first, then passes the findings and input to Gemini for deeper, context-aware recommendations.

---

## Architecture

```text
DataEngineerAgent/
├── app.py                        # Streamlit web UI
├── agent.py                      # Orchestrator, validation, logging, report formatting
├── llm.py                        # Gemini API wrapper (google-genai SDK)
├── prompts.py                    # Centralized system instructions & prompt builders
├── analyzers/
│   ├── __init__.py               # StaticFinding & AnalysisResult dataclasses + exports
│   ├── pyspark_analyzer.py       # PySpark static heuristics + LLM review
│   ├── sql_analyzer.py           # SQL static heuristics + LLM review
│   └── log_analyzer.py           # Log parsing, smart truncation + LLM review
├── tests/
│   ├── __init__.py
│   ├── test_llm.py               # Mocked GeminiClient unit tests
│   ├── test_prompts.py           # Prompt builder tests
│   ├── test_analyzers.py         # Static check & analyzer tests
│   └── test_agent.py             # Orchestration & error handling tests
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template (no secrets)
├── .gitignore                    # Ignores .env, venv/, caches, logs
└── README.md                     # Documentation
```

---

## Prerequisites

- Python **3.10+** (tested with Python 3.13)
- A **Google Gemini API key** from Google AI Studio

---

## Setup (Windows PowerShell)

1. Activate the virtual environment:

   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

   *(If you need to create one from scratch: `python -m venv venv`)*

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Configure environment variables (never hardcode API keys):

   ```powershell
   Copy-Item .env.example .env
   ```

   Edit `.env` and set your real key:

   ```env
   GEMINI_API_KEY=your_real_gemini_api_key
   GEMINI_MODEL=gemini-3.6-flash
   LOG_LEVEL=INFO
   ```

### Changing the Gemini Model

`llm.py` reads `GEMINI_MODEL` from the environment and defaults to `gemini-3.6-flash` (currently supported Flash model; legacy `gemini-2.5-flash` and `gemini-3.5-flash` names are deprecated).

You can change the model in either of three ways without editing code:
- **`.env` file (recommended):** set `GEMINI_MODEL=<model-id>`
- **PowerShell session:** `$env:GEMINI_MODEL = "<model-id>"`
- **Streamlit UI:** edit the **Gemini Model** field in the sidebar

### Direct `generate_response(prompt)` Usage

```python
from llm import generate_response

reply = generate_response("Explain how to fix data skew in PySpark.")
print(reply)
```

---

## Running the Streamlit App

```powershell
streamlit run app.py
```

Features in the UI:
- Switch between **PySpark Code**, **SQL Query** (with dialect selector), and **Pipeline Logs**.
- Paste text directly, upload a `.py` / `.sql` / `.log` / `.txt` file, or click **Load Sample Input** to try an example.
- Add optional runtime context (e.g., Spark version, cluster size, table row counts).
- View results across **AI Analysis**, **Static Checks**, and **Metadata** tabs.
- Download the full analysis as a Markdown report (`.md`).
- API key status indicator (shows *Configured* or *Missing* without ever displaying the key).

---

## Running Unit Tests

All unit tests run offline using mocks — no live API calls or real API key are required:

```powershell
pytest -v
```

---

## Security Practices

- API keys are loaded strictly from the `GEMINI_API_KEY` environment variable (via `python-dotenv`).
- `.env` is excluded by `.gitignore`.
- Error messages and logs automatically redact the API key if it ever appears inside an exception string.

---

## Troubleshooting

- **`GEMINI_API_KEY is not set`**: Ensure `.env` exists in the project root and contains a valid `GEMINI_API_KEY=...` entry.
- **Model not found or deprecated**: Update `GEMINI_MODEL` in `.env` (or in the Streamlit sidebar) to an active model available in your Google AI Studio account.
- **Module import errors**: Verify your `venv` is active and `pip install -r requirements.txt` succeeded.
