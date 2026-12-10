import logging
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app.evaluate import DATA, TOP_K, benchmark
from app.generation import ChatModel, GenerationError
from app.retrieval import Method, SearchIndex, load_handbook

STATIC = Path(__file__).resolve().parent / "static"
LOG = logging.getLogger("uvicorn.error")
NO_EVIDENCE = "I couldn't find enough evidence in the handbook to answer that question."


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    method: Method = "bm25"
    generate: bool = False

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Enter a question.")
        return value.strip()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.index = SearchIndex(load_handbook(DATA / "handbook"))
    app.state.evaluation = benchmark(app.state.index)
    app.state.model = ChatModel.from_env()
    with httpx.Client(timeout=httpx.Timeout(30.0, connect=5.0)) as client:
        app.state.http = client
        yield


app = FastAPI(title="Fieldnotes RAG", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health", tags=["service"])
def health(request: Request):
    return {"status": "ok", "passage_count": len(request.app.state.index.passages)}


@app.get("/api/handbook", tags=["handbook"])
def handbook(request: Request):
    return {
        "passages": [asdict(p) for p in request.app.state.index.passages],
        "generation_available": request.app.state.model is not None,
    }


@app.get("/api/evaluation", tags=["evaluation"])
def evaluation(request: Request):
    return request.app.state.evaluation


@app.post("/api/ask", tags=["retrieval"])
def ask(query: Question, request: Request):
    started = time.perf_counter()
    index: SearchIndex = request.app.state.index
    model: ChatModel | None = request.app.state.model
    if query.generate and model is None:
        raise HTTPException(status_code=503, detail="LLM mode requires a configured chat model.")

    hits = index.search(query.question, query.method, TOP_K)
    citations = []
    answer = NO_EVIDENCE
    if hits and index.has_evidence(query.question, hits[0]):
        answer = hits[0].passage.text
        citations = [hits[0].passage.id]
        if query.generate and model is not None:
            try:
                draft = model.answer(query.question, [hit.passage for hit in hits], request.app.state.http)
            except GenerationError as exc:
                LOG.warning("LLM request failed or returned invalid citations.")
                raise HTTPException(status_code=502, detail="The LLM response could not be validated. Try source excerpt mode.") from exc
            answer, citations = draft.answer or NO_EVIDENCE, draft.citations

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    LOG.info("ask method=%s generate=%s evidence=%s elapsed_ms=%.2f", query.method, query.generate, bool(citations), latency_ms)
    return {
        "answer": answer,
        "citations": citations,
        "abstained": not citations,
        "mode": "llm" if query.generate else "excerpt",
        "latency_ms": latency_ms,
        "retrieved": [{"id": h.passage.id, "score": round(h.score, 3), "terms": h.terms} for h in hits],
    }
