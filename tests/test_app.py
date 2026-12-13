from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

import app as app_module
import backend


client = TestClient(app_module.app)


def test_get_model_requires_valid_api_key(monkeypatch):
    backend.get_model.cache_clear()
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(backend.ConfigurationError):
        backend.get_model()

    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key_here")
    with pytest.raises(backend.ConfigurationError):
        backend.get_model()
    backend.get_model.cache_clear()


def test_env_parsers_reject_invalid_values(monkeypatch):
    monkeypatch.setenv("MAX_REVISIONS", "-1")
    with pytest.raises(backend.ConfigurationError):
        backend._parse_non_negative_int("MAX_REVISIONS", 2)

    monkeypatch.setenv("GROQ_TIMEOUT", "0")
    with pytest.raises(backend.ConfigurationError):
        backend._parse_positive_float("GROQ_TIMEOUT", 30.0)


def test_route_after_review():
    assert backend.route_after_review({"decision": "PASS", "revision_count": 0}) == "done"
    assert backend.route_after_review({"decision": "REVISE", "revision_count": 0}) == "revise"
    assert (
        backend.route_after_review(
            {"decision": "REVISE", "revision_count": backend.MAX_REVISIONS}
        )
        == "done"
    )


def test_run_workflow_revises_then_passes():
    model_responses = iter(
        [
            SimpleNamespace(content="Initial draft"),
            SimpleNamespace(content="Revised draft"),
        ]
    )
    review_responses = iter(
        [
            backend.Review(decision="REVISE", feedback="Add a concrete example."),
            backend.Review(decision="PASS", feedback=""),
        ]
    )

    class FakeModel:
        def invoke(self, _messages):
            return next(model_responses)

    class FakeReviewerModel:
        def invoke(self, _messages):
            return next(review_responses)

    backend.get_graph.cache_clear()
    with (
        patch("backend.get_model", return_value=FakeModel()),
        patch("backend.get_reviewer_model", return_value=FakeReviewerModel()),
    ):
        result = backend.run_workflow("What is caching?")

    assert result["final_answer"] == "Revised draft"
    assert result["final_decision"] == "PASS"
    assert result["revision_count"] == 1
    assert [event["agent"] for event in result["events"]] == [
        "writer",
        "reviewer",
        "reviser",
        "reviewer",
    ]


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_home_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert "What is an AI agent?" in response.text


def test_api_run_rejects_whitespace_short_topic():
    response = client.post("/api/run", json={"topic": " a "})
    assert response.status_code == 422

    response_blank = client.post("/api/run", json={"topic": "   "})
    assert response_blank.status_code == 422


def test_api_run_handles_configuration_timeout_and_unexpected_errors():
    with patch(
        "app.run_workflow", side_effect=backend.ConfigurationError("Missing key")
    ):
        res_503 = client.post("/api/run", json={"topic": "Neural networks"})
    assert res_503.status_code == 503
    assert res_503.json()["detail"] == "Missing key"

    with patch("app.run_workflow", side_effect=TimeoutError("timed out")):
        res_504 = client.post("/api/run", json={"topic": "Neural networks"})
    assert res_504.status_code == 504

    with patch("app.run_workflow", side_effect=RuntimeError("secret internal detail")):
        res_502 = client.post("/api/run", json={"topic": "Neural networks"})
    assert res_502.status_code == 502
    assert "secret internal detail" not in res_502.json()["detail"]


def test_api_run_success_strips_topic():
    expected = {
        "topic": "AI agents",
        "events": [],
        "final_answer": "Answer",
        "final_decision": "PASS",
        "revision_count": 0,
        "provider": "Groq",
        "model": backend.MODEL,
    }
    with patch("app.run_workflow", return_value=expected) as mock_run:
        response = client.post("/api/run", json={"topic": "  AI agents  "})

    assert response.status_code == 200
    assert response.json() == expected
    mock_run.assert_called_once_with("AI agents")
