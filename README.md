# Fieldnotes RAG

Fieldnotes is a question-answering workbench for the fictional Beacon Bike Library. Ask about loans, branches, or repairs, then open the cited handbook section and inspect the search scores. The Benchmark view compares keyword overlap and BM25 on the same labeled questions.

## Run locally

Use Python 3.14. From this directory on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open [the app](http://127.0.0.1:8000), [API docs](http://127.0.0.1:8000/docs), or [the health endpoint](http://127.0.0.1:8000/health). On macOS and Linux, use `.venv/bin/python` in the last two commands.

Try **Can I renew my bike if someone is on the waitlist?** to see a source citation. Try **Can I extend my booking if nobody else needs the bicycle?** to see where keyword matching fails.

## How a question becomes an answer

```text
Markdown handbook → sections with stable IDs → in-memory index
Question → tokenize → rank passages → check evidence → excerpt or LLM → answer + citations
```

1. Each Markdown section becomes a passage. The indexing code in `app/retrieval.py` records the document, heading, and text.
2. Keyword overlap counts shared terms. BM25 also weights rare terms and accounts for passage length and repeated terms.
3. The app checks term coverage against a simple threshold. If evidence is too weak, it abstains. Otherwise, excerpt mode returns the first ranked passage verbatim.
4. In optional LLM mode, `app/generation.py` sends the top three passages and the question to an OpenAI-compatible chat server. It accepts a JSON answer or an abstention and verifies that every cited ID was retrieved. A real citation can still accompany an unsupported claim, so generated answers need their own evaluation.

### Enable LLM mode

Start a server that supports `/v1/chat/completions` with JSON Schema structured outputs. `LLM_MODEL` must match the model served by that endpoint. For example, with [Ollama's OpenAI-compatible endpoint](https://docs.ollama.com/api/openai-compatibility), first download a chat model with `ollama pull <model>` and start Ollama. Then set these variables in the same shell that starts Uvicorn:

```powershell
$env:LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:LLM_MODEL = "your-downloaded-model"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Set `LLM_API_KEY` through the environment or the host's secret settings when your provider requires authentication. With a remote provider, the question and retrieved handbook text leave the app. The public demo configuration uses source excerpts, so it needs no model key or per-request model spend.

## Benchmark

`data/eval.json` contains 22 answerable and 6 unanswerable questions against four fictional documents with 18 sections. Answerable cases label one or more expected sections. The benchmark is a small development set for inspecting failure cases.

| Retrieval method | Recall@3 | MRR@3 | Abstention on unanswerable questions |
| --- | ---: | ---: | ---: |
| Keyword overlap | 86.4% | 0.84 | 5/6 |
| BM25 | 86.4% | 0.83 | 5/6 |

Recall@3 averages the fraction of expected passages found in the first three results. MRR@3 rewards finding the first relevant passage earlier. The abstention result measures the excerpt heuristic. Use **Show missed cases only** in the app to inspect the paraphrases both methods miss and the unsupported dog-policy question both answer. Generated answer quality and model latency are separate measurements.

A local smoke test with Qwen2.5-0.5B-Instruct through llama.cpp reproduced the $25 lock-replacement fee. The model also gave an incorrect “yes” to the waitlist renewal question while citing a retrieved passage that says the opposite. Keep excerpt mode as the public default and grade factual support before choosing a model for deployment.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m app.evaluate
```

## Deploy

GitHub stores the source and runs the tests and container smoke check on a push or pull request. Render hosts the running FastAPI service. From a new public GitHub repository, add its clone URL as `origin` and push `main`:

```powershell
git remote add origin <repository-clone-url>
git push -u origin main
```

In Render, create a Blueprint from that repository and apply the checked-in `render.yaml`. The service uses the free Docker plan, binds to Render's `PORT`, and reports readiness at `/health`. Once deployed, open the service URL and run an example question. [GitHub's source import guide](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github) · [Render Blueprint reference](https://render.com/docs/blueprint-spec).

To use a local container instead:

```powershell
docker build -t fieldnotes-rag .
docker run --rm -p 127.0.0.1:8000:8000 fieldnotes-rag
```
