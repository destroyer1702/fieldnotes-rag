import json
from pathlib import Path

from app.retrieval import Method, SearchIndex, load_handbook

DATA = Path(__file__).resolve().parents[1] / "data"
TOP_K = 3


def evaluate(index: SearchIndex, cases: list[dict], method: Method) -> dict:
    recalls, reciprocal_ranks, abstentions, rows = [], [], [], []
    valid_sources = {passage.id for passage in index.passages}
    for case in cases:
        expected = set(case["sources"])
        if expected - valid_sources:
            raise ValueError(f"Unknown source IDs in evaluation case: {case['question']}")
        hits = index.search(case["question"], method, TOP_K)
        retrieved = [hit.passage.id for hit in hits]
        abstained = not hits or not index.has_evidence(case["question"], hits[0])
        if expected:
            recall = len(expected.intersection(retrieved)) / len(expected)
            first_rank = next((rank for rank, source in enumerate(retrieved, 1) if source in expected), None)
            recalls.append(recall)
            reciprocal_ranks.append(1 / first_rank if first_rank else 0)
        else:
            recall = None
            abstentions.append(abstained)
        rows.append({**case, "retrieved": retrieved, "abstained": abstained, "recall": recall})

    return {
        "method": method,
        "recall_at_3": sum(recalls) / len(recalls),
        "mrr_at_3": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "abstention_rate": sum(abstentions) / len(abstentions),
        "answerable_count": len(recalls),
        "unanswerable_count": len(abstentions),
        "cases": rows,
    }


def benchmark(index: SearchIndex) -> dict:
    cases = json.loads((DATA / "eval.json").read_text(encoding="utf-8"))
    return {"results": [evaluate(index, cases, "overlap"), evaluate(index, cases, "bm25")]}


if __name__ == "__main__":
    results = benchmark(SearchIndex(load_handbook(DATA / "handbook")))
    print(json.dumps(results, indent=2))
