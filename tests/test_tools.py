"""Unit tests for web_search, web_reader, and calculator tools."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import requests

from tools.calculator import run_calculator
from tools.web_reader import run_web_reader, validate_public_web_url
from tools.web_search import FailureInjector, run_web_search


def test_calculator_valid_and_invalid_expressions() -> None:
    ok = run_calculator("(150 - 100) / 100 * 100")
    assert ok.success is True
    assert ok.data["result"] == 50.0

    div_zero = run_calculator("10 / 0")
    assert div_zero.success is False
    assert div_zero.error_type == "math_error"

    unsafe = run_calculator("__import__('os').system('echo hi')")
    assert unsafe.success is False
    assert unsafe.error_type == "evaluation_error"


def test_web_search_with_mock_client_and_empty_results() -> None:
    mock_client = MagicMock()
    mock_client.search.return_value = {
        "results": [
            {
                "title": "Example AI Report",
                "url": "https://example.com/ai-report",
                "content": "AI adoption grew significantly.",
                "score": 0.95,
            }
        ]
    }
    res = run_web_search(query="AI adoption 2024", client=mock_client)
    assert res.success is True
    assert res.metadata["result_count"] == 1
    assert res.data["results"][0]["url"] == "https://example.com/ai-report"

    mock_client.search.return_value = {"results": []}
    empty_res = run_web_search(query="nonexistent xyzzy query", client=mock_client)
    assert empty_res.success is False
    assert empty_res.error_type == "empty_result"


def test_web_search_failure_injection() -> None:
    mock_client = MagicMock()
    mock_client.search.return_value = {
        "results": [{"title": "Recovered", "url": "https://example.com/ok", "content": "OK"}]
    }
    injector = FailureInjector(fail_first_n=1, error_type="timeout")

    first = run_web_search(query="test query", client=mock_client, failure_injector=injector)
    assert first.success is False
    assert first.error_type == "timeout"
    assert first.metadata["simulated_failure"] is True

    second = run_web_search(query="test query", client=mock_client, failure_injector=injector)
    assert second.success is True
    assert second.data["results"][0]["title"] == "Recovered"


def test_web_reader_success_and_error_detection() -> None:
    invalid = run_web_reader("not-a-url")
    assert invalid.success is False
    assert invalid.error_type == "validation_error"

    fake_resp = MagicMock()
    fake_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
    fake_resp.text = "<html><head><title>Test Page</title></head><body><p>Hello world</p><script>bad()</script></body></html>"
    fake_resp.raise_for_status.return_value = None

    with patch("tools.web_reader.requests.get", return_value=fake_resp):
        ok = run_web_reader("https://example.com/article")
        assert ok.success is True
        assert ok.data["title"] == "Test Page"
        assert "Hello world" in ok.data["content"]
        assert "bad()" not in ok.data["content"]

    with patch("tools.web_reader.requests.get", side_effect=requests.Timeout("timed out")):
        timed_out = run_web_reader("https://example.com/slow")
        assert timed_out.success is False
        assert timed_out.error_type == "timeout"


def test_web_reader_rejects_private_and_redirect_targets() -> None:
    assert validate_public_web_url("http://127.0.0.1/admin") is not None
    assert validate_public_web_url("http://10.0.0.1/admin") is not None
    assert validate_public_web_url("http://localhost/admin") is not None
    assert validate_public_web_url("http://[::1]/admin") is not None
    assert validate_public_web_url("ftp://example.com/report") is not None
