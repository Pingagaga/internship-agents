"""Usage metadata tests with synthetic Gemini responses and no network calls."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.genai import types

from common import llm


@pytest.fixture
def generate(monkeypatch):
    generate = Mock()
    monkeypatch.setattr(llm, "BACKEND", "aistudio")
    monkeypatch.setattr(llm, "_client", SimpleNamespace(
        models=SimpleNamespace(generate_content=generate),
    ))
    monkeypatch.setattr(llm, "CALLS", [])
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
