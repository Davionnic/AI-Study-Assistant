# AI Study Assistant

A RAG study assistant that answers questions from your own notes, generates multiple-choice quizzes, and exposes both as a FastAPI API — with keyword checks, a refusal guardrail, and LLM-as-judge evals.

## Features

- **Ask over your notes** — retrieves the most relevant chunks and answers only from that context (or says it doesn't know)
- **Quiz agent** — generates multiple-choice questions with structured output (`question`, 4 choices, correct index, explanation)
- **FastAPI API** — `GET /`, `POST /ask`, and `POST /quiz`, with interactive docs at `/docs`
- **CLI tools** — interactive Q&A, a quiz session that keeps score, and an eval runner
- **Evals** — keyword checks, an LLM-as-judge grader, and a refusal test for off-notes questions
- **Tests** — a unit test suite that runs offline, with no Groq API key

## Architecture

```mermaid
flowchart TD
  pdfs["PDFs in data/"] --> ingest["ingest.py"]
  ingest --> embed["HuggingFace embeddings<br/>all-MiniLM-L6-v2"]
  embed --> chroma["Chroma<br/>persist_directory: chroma_db"]
  chroma --> retrieve["Retrieve top 4 chunks"]
  retrieve --> groq["ChatGroq<br/>openai/gpt-oss-20b, temperature 0"]
  groq --> answer["ask() / make_quiz()"]
  answer --> api["FastAPI<br/>POST /ask and POST /quiz"]
```

1. **Ingest** — PDFs in `study-assistant/data/` are split into 1000-character chunks (200-character overlap), embedded locally, and stored in Chroma.
2. **Retrieve** — each question or quiz topic pulls the top 4 chunks from `chroma_db/`.
3. **Generate** — Groq answers or writes a quiz strictly from that context. The quiz path uses `with_structured_output(Quiz)`.
4. **Serve** — `ask()` and `make_quiz()` are also available over FastAPI.

## Tech stack

- **Python**
- **LangChain** — `ChatPromptTemplate`, LCEL (`prompt | llm`), document loaders and splitters
- **HuggingFace embeddings** — `sentence-transformers/all-MiniLM-L6-v2` (runs locally)
- **Chroma** — persistent vector store (`chroma_db/`)
- **Groq** — `ChatGroq` with `openai/gpt-oss-20b`, temperature `0`
- **Pydantic** — quiz schema and API request models
- **FastAPI** + **uvicorn** — HTTP API and Swagger UI at `/docs`

## Setup

Requires Python 3.10+ and a free [Groq API key](https://console.groq.com/).

```powershell
cd study-assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

copy ..\.env.example .env
# Edit .env and set GROQ_API_KEY

mkdir data
# Put your PDF notes in study-assistant/data/
```

On macOS or Linux, use `python3 -m venv .venv`, `source .venv/bin/activate`, and `cp ../.env.example .env`.

The first run downloads the embedding model from Hugging Face into your local cache. After that, embeddings run offline. Chat still needs the Groq API.

## How to run

Run every command from `study-assistant/` (paths like `data/` and `chroma_db/` are relative to the working directory).

**1. Ingest your notes**

```powershell
python ingest.py
```

Re-running ingest rebuilds the index from the PDFs in `data/`, so chunks are not duplicated. If no PDF text is found, the existing index is left unchanged.

**2. Ask questions (CLI)**

```powershell
python ask.py
```

Type a question, or `exit` (or `quit`) to quit. Each answer lists its source file and page,
once per page. The CLI uses the same `rag.ask()` as the API: blank questions are skipped,
an empty index shows the "No notes have been indexed yet" message, and a Groq failure
(missing key, rate limit, connection error) prints a short explanation and returns to the
prompt instead of a traceback.

**3. API server**

```powershell
uvicorn api:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the interactive Swagger UI, or [http://127.0.0.1:8000/](http://127.0.0.1:8000/) for the health check.

**4. Quiz CLI**

```powershell
python quiz_cli.py
```

Enter a topic, choose how many questions (1–10, press Enter for 3), answer with A–D, and
see your score with a percentage plus each explanation.

- A blank topic, or a question count outside 1–10, is rejected with a short message.
- An answer that isn't A–D (including a blank line) is asked again instead of being counted wrong.
- If no questions come back (for example, nothing is indexed yet), it says so instead of printing `Score: 0/0`.
- A Groq failure prints a short explanation instead of a traceback, and ending input early (Ctrl+D) stops the quiz cleanly.

To generate and save a quiz for later study, then practice it immediately:

```powershell
python quiz_cli.py --save ../../my-practice-quiz.json
```

To repeat the same questions without contacting Groq, rebuilding an index, or
entering a topic:

```powershell
python quiz_cli.py --load ../../my-practice-quiz.json
```

A saved file uses the same `{"questions": [...]}` schema as the quiz API, so
an API response can also be loaded. Imported questions are checked using the
existing quiz schema and must contain 1-10 questions. Saving will never overwrite
a file. The file contains answer keys and generated explanations from your notes;
choose a private location outside version control if the material is sensitive.

**5. Evals**

```powershell
python eval.py --demo
```

## API endpoints

| Method | Path | Body | Response |
| ------ | ---- | ---- | -------- |
| `GET` | `/` | — | `{ "status": "ok" }` |
| `POST` | `/ask` | `{ "question": "..." }` | `{ "answer": "...", "sources": [{ "source": "...", "page": 1 }] }` |
| `POST` | `/quiz` | `{ "topic": "...", "n": 3 }` | `{ "questions": [{ "question": "...", "choices": ["..."], "answer_index": 0, "explanation": "..." }] }` |

`n` defaults to 3 if omitted.

Invalid input is rejected with `422 Unprocessable Entity` before any model call: a blank `question` or `topic`, a `question` longer than 1000 characters, a `topic` longer than 200 characters, or an `n` outside 1–10. Leading and trailing whitespace is stripped.

If no notes have been indexed yet, `/ask` returns `{"answer": "No notes have been indexed yet. ...", "sources": []}` and `/quiz` returns `{"questions": []}` without calling the model.

Problems talking to Groq return a JSON `detail` that says what to fix instead of a bare 500:

| Status | When |
| ------ | ---- |
| `503` | `GROQ_API_KEY` is not set |
| `503` | Groq rejected the API key |
| `503` | Groq rate limit reached |
| `503` | Groq could not be reached (connection error or timeout) |
| `502` | Any other error from the Groq API |

`sources` lists each file and page once, even when several retrieved chunks come from the same page.

The quiz schema also requires exactly 4 choices and an `answer_index` from 0 to 3.

## Evals

`eval.py` grades the assistant three ways:

- **Keyword checks** — the answer must contain the expected facts
- **LLM-as-judge** — the same Groq model returns a structured `{ correct, reason }` verdict
- **Refusal test** — an off-notes question (for example, a World Cup trivia item) should be answered with "I don't know"

The demo runs four repeatable checks against bundled fictional notes (three grounded questions with expected citations and one unsupported question). It creates and removes a separate, in-memory Chroma collection, never opening your existing notes index. It uses the normal embedding model, retrieval, answer prompt, and Groq judge. The first run may download the embedding model; a valid Groq API key is required.

To evaluate your own notes instead, edit the custom examples in `eval.py` and run `python eval.py` without `--demo` after ingestion. This uses your existing index.

**Results:** the CLI prints per-question pass/fail reasons and a score, and exits nonzero if any case fails. Demo scores are smoke-test results, not an accuracy estimate for your own PDFs.

## Tests

The test suite uses fakes for the retriever, the chat model, and embeddings, so it needs no Groq API key, no network, and no model download.

```bash
cd study-assistant
python -m unittest discover -s tests -v
```

It covers:

- importing `rag`, `api`, `eval`, and `ingest` without `GROQ_API_KEY`
- `ask()` returning the answer with 1-based source pages
- `sources` listing each page once, and `ask()`/`make_quiz()` skipping the model when nothing is indexed
- Groq failures (missing key, invalid key, rate limit, connection error, other API errors) mapped to `503`/`502` with a helpful `detail`
- `422` for questions and topics over the length limits
- the quiz schema rejecting the wrong number of choices or an `answer_index` outside 0–3
- API health check, whitespace stripping, default `n`, and `422` responses for blank or out-of-range input
- the eval refusal check, including answers that use a curly apostrophe
- the `ask.py` and `quiz_cli.py` command-line tools (`tests/test_cli.py`): sources listed once, blank input skipped, clean exit, empty index, Groq failures without a traceback, quiz scoring and percentage, invalid answers asked again, and bad question counts rejected
- ingest not duplicating chunks when re-run, and keeping the index when no PDFs are found

## Roadmap and limitations

- Answers are grounded in ingested PDFs only, by design. There is no open-web search.
- The default Groq model is `openai/gpt-oss-20b`. Groq sometimes retires models, so this may need to be updated.
- The vector store is local Chroma, not a hosted database.
- There is no live demo link yet.
- The demo eval is a small smoke test; no general accuracy numbers are published.
- Next: larger evaluation sets and a deployed API or UI.
