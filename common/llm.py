"""LLM 呼叫介面（改寫自 HW2 的 llm()）。全組只透過這裡呼叫模型。

預設後端：Gemini（AI Studio 免費層），每人用自己的金鑰。
  Colab：左側 🔑 新增密鑰，名稱 GOOGLE_API_KEY，打開「筆記本存取權」。
  本機：設定環境變數 GOOGLE_API_KEY。
  金鑰絕對不要寫進程式碼或 commit 進 repo。

本機基準線：設定環境變數 LLM_BACKEND=local，改用 Qwen2.5-3B（需 GPU，結果可重現）。
"""
from __future__ import annotations

import json
import os
import re
import time

BACKEND = os.environ.get("LLM_BACKEND", "aistudio")      # "aistudio" | "local"
# 型號會變動。跑不動時用 list_models() 查目前可用的，再設環境變數 LLM_MODEL。
MODEL_ID = os.environ.get("LLM_MODEL", "gemini-3.6-flash")
MAX_CALLS = int(os.environ.get("LLM_MAX_CALLS", "300"))  # 預算斷路器

CALLS: list[dict] = []   # 呼叫類型、耗時、token 用量與停止原因


class Budget(Exception):
    pass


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
        _client = genai.Client(api_key=_get_key())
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
    _init()
    t0 = time.time()
    if BACKEND == "aistudio":
        from google.genai import types
        cfg = types.GenerateContentConfig(
            temperature=0, max_output_tokens=max_new_tokens,
            response_mime_type="application/json" if json_mode else "text/plain")
        r = _client.models.generate_content(model=MODEL_ID, contents=prompt, config=cfg)
        u = getattr(r, "usage_metadata", None)
        candidates = getattr(r, "candidates", None)
        reason = getattr(candidates[0], "finish_reason", None) if candidates else None
        _record(
            kind,
            getattr(u, "prompt_token_count", 0) or 0,
            getattr(u, "candidates_token_count", 0) or 0,
            time.time() - t0,
            total_tokens=getattr(u, "total_token_count", None),
            thoughts_tokens=getattr(u, "thoughts_token_count", None),
            finish_reason=str(getattr(reason, "value", reason)) if reason is not None else None,
            max_output_tokens=max_new_tokens,
        )
        return (r.text or "").strip()
    import torch
    msgs = [{"role": "user", "content": prompt}]
    text = _tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = _tok(text, return_tensors="pt").to(_model.device)
    with torch.no_grad():
        out = _model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                              pad_token_id=_tok.eos_token_id)
    n_in = enc["input_ids"].shape[1]
    _record(kind, n_in, len(out[0]) - n_in, time.time() - t0,
            max_output_tokens=max_new_tokens)
    return _tok.decode(out[0][n_in:], skip_special_tokens=True).strip()


def llm_json(prompt: str, kind: str = "其他", max_new_tokens: int = 1024) -> dict | list:
    """要求模型輸出 JSON 並解析。解析失敗重試一次，再失敗就丟出錯誤（不要默默吞掉）。"""
    last = ""
    for attempt in range(2):
        raw = llm(prompt if attempt == 0 else prompt + "\n\n只輸出合法 JSON，不要有任何其他文字。",
                  kind=kind, max_new_tokens=max_new_tokens, json_mode=True)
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
