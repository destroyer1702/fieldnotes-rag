import json
import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app.generation import ChatModel, GenerationError
from app.main import app
from app.retrieval import Passage


class AppTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"LLM_MODEL": "", "LLM_BASE_URL": ""}))
        self.client = self.enterContext(TestClient(app))

    def test_home_and_handbook(self):
        self.assertIn("Ask the handbook", self.client.get("/").text)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        health = self.client.get("/health").json()
        handbook = self.client.get("/api/handbook").json()
        self.assertEqual(health["passage_count"], len(handbook["passages"]))
        self.assertFalse(handbook["generation_available"])

    def test_source_citations_and_trace(self):
        for method in ("overlap", "bm25"):
            response = self.client.post("/api/ask", json={
                "question": "Can I renew my bike if someone is on the waitlist?", "method": method,
            })
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["citations"], ["loans/renewals"])
            self.assertEqual(body["retrieved"][0]["id"], body["citations"][0])
            self.assertIn("once for seven more days", body["answer"])

    def test_abstains_on_insufficient_evidence(self):
        body = self.client.post("/api/ask", json={"question": "Can I pay with cryptocurrency?"}).json()
        self.assertTrue(body["abstained"])
        self.assertEqual(body["citations"], [])

    def test_validates_input_and_model_configuration(self):
        for payload in ({"question": "  "}, {"question": "a" * 501}, {"question": "Bike", "method": "unknown"}):
            self.assertEqual(self.client.post("/api/ask", json=payload).status_code, 422)
        response = self.client.post("/api/ask", json={"question": "Can I renew?", "generate": True})
        self.assertEqual(response.status_code, 503)

    def test_evaluation_uses_same_cases_for_both_methods(self):
        overlap, bm25 = self.client.get("/api/evaluation").json()["results"]
        self.assertEqual([overlap["method"], bm25["method"]], ["overlap", "bm25"])
        self.assertEqual([c["question"] for c in overlap["cases"]], [c["question"] for c in bm25["cases"]])
        for result in (overlap, bm25):
            self.assertGreater(result["answerable_count"], 0)
            self.assertGreater(result["unanswerable_count"], 0)
            self.assertTrue(all(len(c["retrieved"]) <= 3 for c in result["cases"]))


class ChatModelTests(unittest.TestCase):
    def complete(self, content):
        def provider(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            data = json.loads(request.content)
            user_message = json.loads(data["messages"][1]["content"])
            self.assertEqual(user_message["passages"][0]["id"], "doc/one")
            schema = data["response_format"]["json_schema"]["schema"]
            self.assertEqual(schema["properties"]["citations"]["items"]["enum"], ["doc/one"])
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        model = ChatModel("https://model.example/v1", "test-model", "")
        with httpx.Client(transport=httpx.MockTransport(provider)) as client:
            return model.answer("Loan length?", [Passage("doc/one", "Loan rules", "Loan length", "Seven days.")], client)

    def test_accepts_cited_answer_and_model_abstention(self):
        answer = self.complete('{"answer": "Seven days.", "citations": ["doc/one"]}')
        self.assertEqual(answer.answer, "Seven days.")
        self.assertEqual(answer.citations, ["doc/one"])
        self.assertIsNone(self.complete('{"answer": null, "citations": []}').answer)

    def test_rejects_malformed_and_invented_citations(self):
        for content in ('not json', '{"answer": "Seven days.", "citations": ["doc/missing"]}'):
            with self.subTest(content=content), self.assertRaises(GenerationError):
                self.complete(content)
