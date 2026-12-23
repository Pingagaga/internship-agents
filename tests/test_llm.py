"""Usage metadata tests with synthetic Gemini responses and no network calls."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.genai import errors, types
from httpx import ConnectTimeout, Headers

from common import llm


@pytest.fixture
def generate(monkeypatch):
    generate = Mock()
    monkeypatch.setattr(llm, "BACKEND", "aistudio")
    monkeypatch.setattr(llm, "_client", SimpleNamespace(
        models=SimpleNamespace(generate_content=generate),
    ))
    monkeypatch.setattr(llm, "CALLS", [])
    monkeypatch.setattr(llm, "FAILED_ATTEMPTS", [])
    monkeypatch.setattr(llm, "MAX_CALLS", 300)
    return generate


def response(reason, usage=None):
    return types.GenerateContentResponse(
        usage_metadata=usage,
        candidates=[types.Candidate(
            finish_reason=reason,
            content=types.Content(parts=[types.Part(text=' {"ok": true} ')]),
        )],
    )


@pytest.mark.parametrize("reason", [types.FinishReason.STOP, types.FinishReason.MAX_TOKENS])
def test_records_provider_total_and_first_candidate_reason(generate, reason):
    result = response(reason, types.GenerateContentResponseUsageMetadata(
        prompt_token_count=20,
        candidates_token_count=5,
        thoughts_token_count=7,
        total_token_count=35,
    ))
    result.candidates.append(types.Candidate(finish_reason=types.FinishReason.OTHER))
    generate.return_value = result

    assert llm.llm("synthetic prompt", kind="check", max_new_tokens=64) == '{"ok": true}'
    generate.assert_called_once()
    assert generate.call_args.kwargs["config"].max_output_tokens == 64
    assert len(llm.CALLS) == 1
    entry = llm.CALLS[0]
    elapsed = entry["sec"]
    assert isinstance(elapsed, float) and elapsed >= 0
    assert entry == {
        "kind": "check", "in": 20, "out": 5, "sec": elapsed,
        "total_tokens": 35, "thoughts_tokens": 7,
        "finish_reason": reason.value, "max_output_tokens": 64,
    }
    assert type(entry["finish_reason"]) is str


def test_missing_usage_metadata_preserves_legacy_counts(generate):
    generate.return_value = response(types.FinishReason.STOP)

    llm.llm("synthetic prompt")

    entry, = llm.CALLS
    assert (entry["in"], entry["out"]) == (0, 0)
    assert entry["total_tokens"] is None
    assert entry["thoughts_tokens"] is None
    assert entry["finish_reason"] == "STOP"
    assert entry["max_output_tokens"] == 1024


@pytest.mark.parametrize("candidates", [None, []])
def test_missing_candidates_and_partial_usage(generate, candidates):
    generate.return_value = types.GenerateContentResponse(
        candidates=candidates,
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=11, candidates_token_count=0, thoughts_token_count=0,
        ),
    )

    assert llm.llm("synthetic prompt") == ""

    entry, = llm.CALLS
    assert (entry["in"], entry["out"]) == (11, 0)
    assert entry["total_tokens"] is None
    assert entry["thoughts_tokens"] == 0
    assert entry["finish_reason"] is None


def test_legacy_entries_coexist_with_new_success_and_failure(generate):
    legacy = {"kind": "legacy", "in": 2, "out": 1, "sec": 0.5}
    llm.CALLS.append(legacy)
    generate.side_effect = [
        response(types.FinishReason.STOP),
        RuntimeError("simulated provider failure"),
    ]

    assert llm.llm_json("synthetic prompt", "json", 123) == {"ok": True}
    with pytest.raises(RuntimeError, match="simulated provider failure"):
        llm.llm("synthetic prompt")

    assert generate.call_count == 2
    assert len(llm.CALLS) == 2
    assert llm.CALLS[0] == {"kind": "legacy", "in": 2, "out": 1, "sec": 0.5}
    assert llm.CALLS[1]["max_output_tokens"] == 123
    llm.reset_calls()
    assert llm.CALLS == []


def api_error(code, *, retry_after=None, details=None):
    headers = Headers({"Retry-After": retry_after} if retry_after is not None else {})
    error = errors.ServerError if code >= 500 else errors.ClientError
    return error(code, {"error": {"details": details or []}}, SimpleNamespace(headers=headers))


@pytest.mark.parametrize("failure", [api_error(502), api_error(503), api_error(504), ConnectTimeout("test")])
def test_transient_failure_retries_same_request(generate, monkeypatch, failure):
    sleep = Mock()
    monkeypatch.setattr(llm.time, "sleep", sleep)
    generate.side_effect = [failure, response(types.FinishReason.STOP)]

    assert llm.llm("synthetic prompt") == '{"ok": true}'
    assert generate.call_count == 2
    assert generate.call_args_list[0] == generate.call_args_list[1]
    low, high = (2, 3) if getattr(failure, "code", None) == 503 else (1, 1.25)
    assert low <= sleep.call_args.args[0] <= high
    assert len(llm.CALLS) == 1
    failed, = llm.FAILED_ATTEMPTS
    assert failed["status_code"] == getattr(failure, "code", None)
    assert failed["retry"] == 0 and failed["sec"] >= 0
    assert failed["total_tokens"] is None and failed["thoughts_tokens"] is None
    assert "synthetic prompt" not in str(failed)


def test_busy_model_gets_longer_retries_without_using_request_budget(generate, monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(llm.time, "sleep", sleep)
    generate.side_effect = [api_error(503)] * 5 + [response(types.FinishReason.STOP)]
    budget = llm.AttemptBudget(1)

    with llm.attempt_budget(budget):
        assert llm.llm("synthetic prompt") == '{"ok": true}'

    assert (budget.attempts, budget.busy) == (1, 5)
    waits = [call.args[0] for call in sleep.call_args_list]
    assert waits == sorted(waits) and 50 <= sum(waits) <= 55
    assert len(llm.FAILED_ATTEMPTS) == 5


def test_busy_model_stops_after_bounded_attempts(generate, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", Mock())
    generate.side_effect = api_error(503)
    with pytest.raises(errors.ServerError):
        llm.llm("synthetic prompt")
    assert generate.call_count == 6

    generate.reset_mock()
    with llm.attempt_budget(llm.AttemptBudget(2)):
        with pytest.raises(errors.ServerError):
            llm.llm("synthetic prompt")
        with pytest.raises(llm.Budget, match="模型忙線"):
            llm.llm("synthetic prompt")
    assert generate.call_count == 6


def test_three_failures_exhaust_transport_retries(generate, monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(llm.time, "sleep", sleep)
    generate.side_effect = api_error(504)

    with pytest.raises(errors.ServerError):
        llm.llm("synthetic prompt")

    assert generate.call_count == 3
    assert sleep.call_count == 2
    assert [row["retry"] for row in llm.FAILED_ATTEMPTS] == [0, 1, 2]
    assert not llm.CALLS


@pytest.mark.parametrize("failure", [
    api_error(400), api_error(401), api_error(403), api_error(429),
    api_error(429, retry_after="21"),
    api_error(429, retry_after="4", details=[{"quotaId": "RequestsPerDay"}]),
])
def test_permanent_or_unbounded_errors_are_not_retried(generate, monkeypatch, failure):
    sleep = Mock()
    monkeypatch.setattr(llm.time, "sleep", sleep)
    generate.side_effect = failure

    with pytest.raises(errors.ClientError):
        llm.llm("synthetic prompt")

    generate.assert_called_once()
    sleep.assert_not_called()


def test_short_throttle_honors_retry_after(generate, monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(llm.time, "sleep", sleep)
    generate.side_effect = [api_error(429, retry_after="4"), response(types.FinishReason.STOP)]

    llm.llm("synthetic prompt")

    assert generate.call_count == 2
    sleep.assert_called_once_with(4)


def test_json_truncation_does_not_trigger_format_retry(generate):
    generate.return_value = response(types.FinishReason.MAX_TOKENS)

    with pytest.raises(llm.TruncatedOutput):
        llm.llm_json("synthetic prompt")

    generate.assert_called_once()
    assert llm.CALLS[0]["finish_reason"] == "MAX_TOKENS"
