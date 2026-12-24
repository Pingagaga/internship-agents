"""LLM 呼叫介面（改寫自 HW2 的 llm()）。全組只透過這裡呼叫模型。

預設後端：Gemini（AI Studio 免費層），每人用自己的金鑰。
  Colab：左側 🔑 新增密鑰，名稱 GOOGLE_API_KEY，打開「筆記本存取權」。
  本機：設定環境變數 GOOGLE_API_KEY。
  金鑰絕對不要寫進程式碼或 commit 進 repo。

本機基準線：設定環境變數 LLM_BACKEND=local，改用 Qwen2.5-3B（需 GPU，結果可重現）。
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from email.utils import parsedate_to_datetime
import json
import random
import os
import re
import time

BACKEND = os.environ.get("LLM_BACKEND", "aistudio")      # "aistudio" | "local"
# 型號會變動。跑不動時用 list_models() 查目前可用的，再設環境變數 LLM_MODEL。
MODEL_ID = os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite")
MAX_CALLS = int(os.environ.get("LLM_MAX_CALLS", "300"))  # 預算斷路器

CALLS: list[dict] = []   # 呼叫類型、耗時、token 用量與停止原因
REPLIES: list[dict] = []  # 模型回答原文，只供 runs/ 的執行紀錄使用；含案件內容，不可寫進一般日誌


FAILED_ATTEMPTS: list[dict] = []
_MAX_ATTEMPTS = 3
# 503 是供應商立即拒絕：不耗 token，但尖峰會持續數十秒，因此多等幾次。
# 504 與連線逾時每次要等到上限（90 秒），維持原本的 3 次。
_BUSY_MAX_ATTEMPTS = 6
_BUSY_DELAYS = (2.0, 4.0, 8.0, 16.0, 20.0)
_MAX_RETRY_AFTER = 20.0


class Budget(Exception):
    pass


class TruncatedOutput(ValueError):
    pass


class AttemptBudget:
    def __init__(self, limit: int):
        self.limit = limit
        self.attempts = 0
        self.busy = 0        # 遭 503 立即拒絕的請求，另計上限，避免無止盡重試
        self.busy_limit = max(_BUSY_MAX_ATTEMPTS, limit * 2)

    def check(self) -> None:
        if self.attempts >= self.limit:
            raise Budget(f"已達本案模型請求上限 {self.limit} 次。")
        if self.busy >= self.busy_limit:
            raise Budget(f"模型忙線，本案遭拒已達 {self.busy_limit} 次。")

    def release_busy(self) -> None:
        """503 沒有執行也沒有 token，改記在 busy，不佔用請求上限。"""
        self.attempts -= 1
        self.busy += 1


_attempt_budget: ContextVar[AttemptBudget | None] = ContextVar("llm_attempt_budget", default=None)
_require_complete: ContextVar[bool] = ContextVar("llm_require_complete", default=False)


@contextmanager
def attempt_budget(budget: AttemptBudget):
    token = _attempt_budget.set(budget)
    try:
        yield
    finally:
        _attempt_budget.reset(token)


def _check_budget() -> AttemptBudget | None:
    if len(CALLS) >= MAX_CALLS:
        raise Budget(f"已達呼叫上限 {MAX_CALLS} 次。")
    budget = _attempt_budget.get()
    if budget is not None:
        budget.check()
    return budget


def _begin_attempt() -> AttemptBudget | None:
    budget = _check_budget()
    if budget is not None:
        budget.attempts += 1
    return budget


def _retry_delay(exc: Exception, code: int | None, retry: int) -> float | None:
    from httpx import NetworkError, RemoteProtocolError, TimeoutException

    if code == 503:
        return _BUSY_DELAYS[min(retry, len(_BUSY_DELAYS) - 1)] + random.uniform(0, 1)
    if code in (502, 504) or (
        code is None and isinstance(exc, (NetworkError, RemoteProtocolError, TimeoutException,
                                          ConnectionError, TimeoutError))
    ):
        return 2 ** retry + random.uniform(0, 0.25)
    if code != 429:
        return None

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    after = headers.get("Retry-After") if headers is not None else None
    if not after:
        return None
    # Quota identifiers/structured details can distinguish daily exhaustion from short throttling.
    details = getattr(exc, "details", {})
    text = re.sub(r"[^a-z0-9]", "", json.dumps(details, default=str).lower())
    if any(marker in text for marker in ("perday", "dailyquota", "quotaexceeded", "quotaexhausted",
                                         "billingdisabled", "insufficientquota", "limit0")):
        return None
    try:
        delay = float(after)
    except ValueError:
        try:
            delay = parsedate_to_datetime(after).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError, OSError):
            return None
    if delay > _MAX_RETRY_AFTER or delay != delay:
        return None
    return max(1.0, delay)


def _generate(prompt: str, kind: str, cfg):
    for retry in range(_BUSY_MAX_ATTEMPTS):
        budget = _begin_attempt()
        started = time.perf_counter()
        try:
            return _client.models.generate_content(model=MODEL_ID, contents=prompt, config=cfg)
        except Exception as exc:
            code = getattr(exc, "code", None)
            code = code if isinstance(code, int) else None
            FAILED_ATTEMPTS.append({
                "kind": kind, "status_code": code, "error_type": type(exc).__name__,
                "sec": time.perf_counter() - started, "retry": retry,
                "in": None, "out": None, "total_tokens": None, "thoughts_tokens": None,
            })
            if code == 503 and budget is not None:
                budget.release_busy()
            if retry >= (_BUSY_MAX_ATTEMPTS if code == 503 else _MAX_ATTEMPTS) - 1:
                raise
            delay = _retry_delay(exc, code, retry)
            if delay is None:
                raise
            _check_budget()
            time.sleep(delay)


def _record(
    kind: str,
    n_in: int,
    n_out: int,
    sec: float,
    *,
    total_tokens: int | None = None,
    thoughts_tokens: int | None = None,
    finish_reason: str | None = None,
    max_output_tokens: int | None = None,
) -> None:
    if len(CALLS) >= MAX_CALLS:
        raise Budget(f"已達呼叫上限 {MAX_CALLS} 次，請檢查是否有迴圈，或調高 LLM_MAX_CALLS。")
    CALLS.append({
        "kind": kind,
        "in": n_in,
        "out": n_out,
        "sec": sec,
        "total_tokens": total_tokens,
        "thoughts_tokens": thoughts_tokens,
        "finish_reason": finish_reason,
        "max_output_tokens": max_output_tokens,
    })


def _get_key() -> str:
    key = os.environ.get("GOOGLE_API_KEY", "")
    if not key:
        try:
            from google.colab import userdata  # type: ignore
            key = userdata.get("GOOGLE_API_KEY") or ""
        except Exception:
            pass
    if len(key) < 20:
        raise ValueError("找不到 GOOGLE_API_KEY。Colab 請放在 🔑 密鑰面板；本機請設環境變數。")
    return key


_client = None
_tok = _model = None


def _init():
    global _client, _tok, _model
    if BACKEND == "aistudio" and _client is None:
        from google import genai
        from google.genai import types
        _client = genai.Client(
            api_key=_get_key(),
            http_options=types.HttpOptions(
                timeout=90_000, retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
    elif BACKEND == "local" and _model is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        mid = "Qwen/Qwen2.5-3B-Instruct"
        _tok = AutoTokenizer.from_pretrained(mid)
        _model = AutoModelForCausalLM.from_pretrained(mid, device_map="auto", torch_dtype=torch.float16)
        _model.eval()


def list_models() -> list[str]:
    _init()
    return [m.name for m in _client.models.list()]


def llm(prompt: str, kind: str = "其他", max_new_tokens: int = 1024, json_mode: bool = False) -> str:
    """呼叫模型，回傳文字。temperature 固定為 0，方便重現與診斷。"""
    _check_budget()
    _init()
    t0 = time.time()
    if BACKEND == "aistudio":
        from google.genai import types
        cfg = types.GenerateContentConfig(
            temperature=0, max_output_tokens=max_new_tokens,
            response_mime_type="application/json" if json_mode else "text/plain")
        r = _generate(prompt, kind, cfg)
        u = getattr(r, "usage_metadata", None)
        candidates = getattr(r, "candidates", None)
        reason = getattr(candidates[0], "finish_reason", None) if candidates else None
        reason = str(getattr(reason, "value", reason)) if reason is not None else None
        _record(
            kind,
            getattr(u, "prompt_token_count", 0) or 0,
            getattr(u, "candidates_token_count", 0) or 0,
            time.time() - t0,
            total_tokens=getattr(u, "total_token_count", None),
            thoughts_tokens=getattr(u, "thoughts_token_count", None),
            finish_reason=reason,
            max_output_tokens=max_new_tokens,
        )
        if reason == "MAX_TOKENS" and _require_complete.get():
            raise TruncatedOutput("模型達到輸出上限，JSON 回應可能不完整。")
        text = (r.text or "").strip()
        REPLIES.append({"kind": kind, "text": text})
        return text
    import torch
    msgs = [{"role": "user", "content": prompt}]
    text = _tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = _tok(text, return_tensors="pt").to(_model.device)
    _begin_attempt()
    with torch.no_grad():
        out = _model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                              pad_token_id=_tok.eos_token_id)
    n_in = enc["input_ids"].shape[1]
    _record(kind, n_in, len(out[0]) - n_in, time.time() - t0,
            max_output_tokens=max_new_tokens)
    text = _tok.decode(out[0][n_in:], skip_special_tokens=True).strip()
    REPLIES.append({"kind": kind, "text": text})
    return text


def llm_json(prompt: str, kind: str = "其他", max_new_tokens: int = 1024) -> dict | list:
    """要求模型輸出 JSON 並解析。解析失敗重試一次，再失敗就丟出錯誤（不要默默吞掉）。"""
    last = ""
    for attempt in range(2):
        token = _require_complete.set(True)
        try:
            raw = llm(prompt if attempt == 0 else prompt + "\n\n只輸出合法 JSON，不要有任何其他文字。",
                      kind=kind, max_new_tokens=max_new_tokens, json_mode=True)
        finally:
            _require_complete.reset(token)
        last = raw
        m = re.search(r"[\[{].*[\]}]", raw, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    raise ValueError(f"模型輸出不是合法 JSON：{last[:200]}")


def reset_calls() -> None:
    CALLS.clear()
    REPLIES.clear()
    FAILED_ATTEMPTS.clear()
