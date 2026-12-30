"""Token usage normalization, pricing lookup, cost estimation, and telemetry aggregation."""
from __future__ import annotations

import math
from typing import Any

# Curated USD pricing per 1,000,000 tokens (input_per_1m, output_per_1m).
# Exact match is tried first, then longest prefix match with a separator boundary.
MODEL_PRICING: dict[str, dict[str, float]] = {
    # OpenAI
    "gpt-5": {"input_per_1m": 1.25, "output_per_1m": 10.00},
    "gpt-5-mini": {"input_per_1m": 0.25, "output_per_1m": 2.00},
    "gpt-5-nano": {"input_per_1m": 0.05, "output_per_1m": 0.40},
    "gpt-4.1": {"input_per_1m": 2.00, "output_per_1m": 8.00},
    "gpt-4.1-mini": {"input_per_1m": 0.40, "output_per_1m": 1.60},
    "gpt-4.1-nano": {"input_per_1m": 0.10, "output_per_1m": 0.40},
    "gpt-4o": {"input_per_1m": 2.50, "output_per_1m": 10.00},
    "gpt-4o-mini": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "gpt-4-turbo": {"input_per_1m": 10.00, "output_per_1m": 30.00},
    "o1": {"input_per_1m": 15.00, "output_per_1m": 60.00},
    "o1-mini": {"input_per_1m": 1.10, "output_per_1m": 4.40},
    "o3": {"input_per_1m": 2.00, "output_per_1m": 8.00},
    "o3-mini": {"input_per_1m": 1.10, "output_per_1m": 4.40},
    "o4-mini": {"input_per_1m": 1.10, "output_per_1m": 4.40},
    # Anthropic
    "claude-opus-4": {"input_per_1m": 15.00, "output_per_1m": 75.00},
    "claude-sonnet-4": {"input_per_1m": 3.00, "output_per_1m": 15.00},
    "claude-haiku-4": {"input_per_1m": 1.00, "output_per_1m": 5.00},
    "claude-3-7-sonnet": {"input_per_1m": 3.00, "output_per_1m": 15.00},
    "claude-3-5-sonnet": {"input_per_1m": 3.00, "output_per_1m": 15.00},
    "claude-3-5-haiku": {"input_per_1m": 0.80, "output_per_1m": 4.00},
    "claude-3-opus": {"input_per_1m": 15.00, "output_per_1m": 75.00},
    "claude-3-haiku": {"input_per_1m": 0.25, "output_per_1m": 1.25},
    # Google Gemini
    "gemini-2.5-pro": {"input_per_1m": 1.25, "output_per_1m": 10.00},
    "gemini-2.5-flash-lite": {"input_per_1m": 0.10, "output_per_1m": 0.40},
    "gemini-2.5-flash": {"input_per_1m": 0.30, "output_per_1m": 2.50},
    "gemini-2.0-flash-lite": {"input_per_1m": 0.075, "output_per_1m": 0.30},
    "gemini-2.0-flash": {"input_per_1m": 0.10, "output_per_1m": 0.40},
    "gemini-1.5-pro": {"input_per_1m": 1.25, "output_per_1m": 5.00},
    "gemini-1.5-flash": {"input_per_1m": 0.075, "output_per_1m": 0.30},
}

_LOCAL_PROVIDERS = frozenset({"ollama", "mock"})
_PREFIX_DELIMITERS = ("-", ".", ":", "@")
_PRICING_KEYS_SORTED = tuple(sorted(MODEL_PRICING.keys(), key=len, reverse=True))


def _to_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, float):
        if not math.isfinite(val) or val < 0:
            return None
        return int(val)
    if isinstance(val, str):
        try:
            n = int(val.strip())
            return n if n >= 0 else None
        except ValueError:
            return None
    return None


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def normalize_usage(usage: dict | None) -> dict[str, int | None]:
    """Normalize provider-specific token usage dicts into canonical form.

    Supports OpenAI, Anthropic, Gemini (including ``thoughtsTokenCount`` in
    output and total tokens), Ollama, and empty/CLI/mock usage dicts.
    """
    if not isinstance(usage, dict) or not usage:
        return {"input_tokens": None, "output_tokens": None, "total_tokens": None}

    in_tok: int | None = None
    out_tok: int | None = None
    tot_tok: int | None = None

    # Gemini usageMetadata
    if any(k in usage for k in ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount", "totalTokenCount")):
        in_tok = _to_int(usage.get("promptTokenCount"))
        cands = _to_int(usage.get("candidatesTokenCount"))
        thoughts = _to_int(usage.get("thoughtsTokenCount"))
        if cands is not None or thoughts is not None:
            out_tok = (cands or 0) + (thoughts or 0)
        if in_tok is not None and out_tok is not None:
            tot_tok = in_tok + out_tok
        else:
            tot_tok = _to_int(usage.get("totalTokenCount"))
        return {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": tot_tok}

    # OpenAI / Anthropic / Ollama
    if "prompt_tokens" in usage or "completion_tokens" in usage:
        in_tok = _to_int(usage.get("prompt_tokens"))
        out_tok = _to_int(usage.get("completion_tokens"))
    elif "input_tokens" in usage or "output_tokens" in usage:
        in_tok = _to_int(usage.get("input_tokens"))
        out_tok = _to_int(usage.get("output_tokens"))
    elif "prompt_eval_count" in usage or "eval_count" in usage:
        in_tok = _to_int(usage.get("prompt_eval_count"))
        out_tok = _to_int(usage.get("eval_count"))

    tot_tok = _to_int(usage.get("total_tokens"))
    if tot_tok is None and in_tok is not None and out_tok is not None:
        tot_tok = in_tok + out_tok

    return {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": tot_tok}


def lookup_pricing(provider: str | None, model: str | None, options: dict | None = None) -> dict[str, float] | None:
    """Resolve USD pricing per 1M input/output tokens for a provider and model.

    Honors user overrides at ``options["pricing"] = {"input_per_1m": ..., "output_per_1m": ...}``.
    Returns ``{"input_per_1m": 0.0, "output_per_1m": 0.0}`` for local ``ollama`` / ``mock`` providers.
    Returns ``None`` when no pricing entry matches.
    """
    if isinstance(options, dict) and isinstance(options.get("pricing"), dict):
        p = options["pricing"]
        inp = _to_float(p.get("input_per_1m"))
        out = _to_float(p.get("output_per_1m"))
        if inp is not None and out is not None and inp >= 0.0 and out >= 0.0:
            return {"input_per_1m": inp, "output_per_1m": out}

    prov = (provider or "").strip().lower()
    if prov in _LOCAL_PROVIDERS:
        return {"input_per_1m": 0.0, "output_per_1m": 0.0}

    m = (model or "").strip().lower()
    if not m:
        return None
    if "/" in m:
        m = m.rsplit("/", 1)[1].strip()

    if m in MODEL_PRICING:
        return dict(MODEL_PRICING[m])

    for prefix in _PRICING_KEYS_SORTED:
        if m.startswith(prefix) and len(m) > len(prefix) and m[len(prefix)] in _PREFIX_DELIMITERS:
            return dict(MODEL_PRICING[prefix])

    return None


def estimate_cost_usd(
    provider: str | None,
    model: str | None,
    input_tokens: int | None,
    output_tokens: int | None,
    options: dict | None = None,
) -> float | None:
    """Estimate USD cost when both token counts and pricing are known; else ``None``."""
    if input_tokens is None or output_tokens is None:
        return None
    pricing = lookup_pricing(provider, model, options=options)
    if pricing is None:
        return None
    cost = (input_tokens * pricing["input_per_1m"] + output_tokens * pricing["output_per_1m"]) / 1_000_000.0
    return round(cost, 8)


def extract_cell_telemetry(rec: dict, options: dict | None = None) -> dict[str, Any]:
    """Extract normalized per-cell telemetry from a ``cell.json`` record.

    Falls back to ``sum(attempt.latency_s) + sum(attempt.exec.duration_s)`` when
    ``wall_time_s`` is absent so legacy ``cell.json`` files remain supported.
    """
    attempts_list = rec.get("attempts") or []
    tok_in_vals: list[int] = []
    tok_out_vals: list[int] = []
    tok_tot_vals: list[int] = []
    llm_latency_s = 0.0
    exec_duration_s = 0.0

    for att in attempts_list:
        if not isinstance(att, dict):
            continue
        norm = normalize_usage(att.get("usage"))
        if norm["input_tokens"] is not None:
            tok_in_vals.append(norm["input_tokens"])
        if norm["output_tokens"] is not None:
            tok_out_vals.append(norm["output_tokens"])
        if norm["total_tokens"] is not None:
            tok_tot_vals.append(norm["total_tokens"])
        llm_latency_s += _to_float(att.get("latency_s")) or 0.0
        ex = att.get("exec")
        if isinstance(ex, dict):
            exec_duration_s += _to_float(ex.get("duration_s")) or 0.0

    tokens_in = sum(tok_in_vals) if tok_in_vals else None
    tokens_out = sum(tok_out_vals) if tok_out_vals else None
    if tok_tot_vals:
        tokens_total = sum(tok_tot_vals)
    elif tokens_in is not None and tokens_out is not None:
        tokens_total = tokens_in + tokens_out
    else:
        tokens_total = None

    stored_wall = _to_float(rec.get("wall_time_s"))
    if stored_wall is None and isinstance(rec.get("telemetry"), dict):
        stored_wall = _to_float(rec["telemetry"].get("wall_time_s"))
    wall_time_s = stored_wall if stored_wall is not None else (llm_latency_s + exec_duration_s)

    n_attempts_raw = rec.get("n_attempts")
    attempts = int(n_attempts_raw) if n_attempts_raw is not None else len(attempts_list)
    repair_attempts = max(0, attempts - 1)

    est_cost = estimate_cost_usd(rec.get("provider"), rec.get("model"), tokens_in, tokens_out, options=options)

    return {
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "tokens_total": tokens_total,
        "llm_latency_s": round(llm_latency_s, 4),
        "exec_duration_s": round(exec_duration_s, 4),
        "wall_time_s": round(wall_time_s, 4),
        "attempts": attempts,
        "repair_attempts": repair_attempts,
        "estimated_cost_usd": est_cost,
    }


def _sum_and_avg_int(vals: list[int | None]) -> tuple[int | None, float | None]:
    known = [v for v in vals if v is not None]
    if not known:
        return None, None
    total = int(sum(known))
    return total, round(total / len(known), 2)


def _sum_and_avg_float(vals: list[float | None], digits: int = 4) -> tuple[float | None, float | None]:
    known = [v for v in vals if v is not None and math.isfinite(v)]
    if not known:
        return None, None
    total = float(sum(known))
    return round(total, digits), round(total / len(known), digits)


def aggregate_contestant_telemetry(
    cell_recs: list[dict],
    options: dict | None = None,
    total_score_mean: float | None = None,
) -> dict[str, Any]:
    """Aggregate token, time, attempt, cost, and efficiency metrics across cells."""
    items = [extract_cell_telemetry(r, options=options) for r in cell_recs]

    tok_in_tot, tok_in_avg = _sum_and_avg_int([t["tokens_in"] for t in items])
    tok_out_tot, tok_out_avg = _sum_and_avg_int([t["tokens_out"] for t in items])
    tok_tot_tot, tok_tot_avg = _sum_and_avg_int([t["tokens_total"] for t in items])

    wall_tot, wall_avg = _sum_and_avg_float([t["wall_time_s"] for t in items], digits=4)
    llm_tot, llm_avg = _sum_and_avg_float([t["llm_latency_s"] for t in items], digits=4)
    exec_tot, exec_avg = _sum_and_avg_float([t["exec_duration_s"] for t in items], digits=4)

    att_tot, att_avg = _sum_and_avg_int([t["attempts"] for t in items])
    rep_tot, rep_avg = _sum_and_avg_int([t["repair_attempts"] for t in items])

    cost_tot, cost_avg = _sum_and_avg_float([t["estimated_cost_usd"] for t in items], digits=8)
    pricing_known = cost_tot is not None

    score_per_1k_tokens = None
    score_per_usd = None
    score_per_wall_s = None
    if total_score_mean is not None and math.isfinite(total_score_mean):
        if tok_tot_avg is not None and tok_tot_avg > 0:
            score_per_1k_tokens = round(total_score_mean / (tok_tot_avg / 1000.0), 4)
        if cost_avg is not None and cost_avg > 0:
            score_per_usd = round(total_score_mean / cost_avg, 4)
        if wall_avg is not None and wall_avg > 0:
            score_per_wall_s = round(total_score_mean / wall_avg, 4)

    return {
        "tokens": {
            "in": tok_in_tot,
            "out": tok_out_tot,
            "total": tok_tot_tot,
            "avg_in": tok_in_avg,
            "avg_out": tok_out_avg,
            "avg_total": tok_tot_avg,
        },
        "time": {
            "total_wall_s": wall_tot,
            "avg_wall_s": wall_avg,
            "total_llm_s": llm_tot,
            "avg_llm_s": llm_avg,
            "total_exec_s": exec_tot,
            "avg_exec_s": exec_avg,
        },
        "attempts": {
            "total": att_tot if att_tot is not None else 0,
            "avg": att_avg,
            "repair_total": rep_tot if rep_tot is not None else 0,
            "avg_repair": rep_avg,
        },
        "cost": {
            "total_usd": cost_tot,
            "avg_usd": cost_avg,
            "pricing_known": pricing_known,
        },
        "efficiency": {
            "score_per_1k_tokens": score_per_1k_tokens,
            "score_per_usd": score_per_usd,
            "score_per_wall_s": score_per_wall_s,
        },
    }


def compute_paired_tradeoff(
    score_diff: float | None,
    a_recs: list[dict],
    b_recs: list[dict],
    a_options: dict | None = None,
    b_options: dict | None = None,
) -> dict[str, Any]:
    """Compute paired score-vs-cost/token/time tradeoff metrics for A vs B."""
    ta = aggregate_contestant_telemetry(a_recs, options=a_options)
    tb = aggregate_contestant_telemetry(b_recs, options=b_options)

    a_tok, b_tok = ta["tokens"]["total"], tb["tokens"]["total"]
    token_diff = (a_tok - b_tok) if (a_tok is not None and b_tok is not None) else None
    token_ratio = round(a_tok / b_tok, 4) if (a_tok is not None and b_tok is not None and b_tok > 0) else None

    a_wall, b_wall = ta["time"]["total_wall_s"], tb["time"]["total_wall_s"]
    time_diff_s = round(a_wall - b_wall, 4) if (a_wall is not None and b_wall is not None) else None
    time_ratio = round(a_wall / b_wall, 4) if (a_wall is not None and b_wall is not None and b_wall > 0) else None

    a_cost, b_cost = ta["cost"]["total_usd"], tb["cost"]["total_usd"]
    cost_diff_usd = round(a_cost - b_cost, 8) if (a_cost is not None and b_cost is not None) else None
    cost_ratio = round(a_cost / b_cost, 4) if (a_cost is not None and b_cost is not None and b_cost > 0) else None

    sdiff = round(float(score_diff), 4) if (score_diff is not None and math.isfinite(score_diff)) else None
    score_diff_per_usd = None
    if sdiff is not None and cost_diff_usd is not None and cost_diff_usd != 0:
        score_diff_per_usd = round(sdiff / cost_diff_usd, 4)

    a_att, b_att = ta["attempts"]["total"], tb["attempts"]["total"]
    a_rep, b_rep = ta["attempts"]["repair_total"], tb["attempts"]["repair_total"]

    return {
        "score_diff": sdiff,
        "token_diff": token_diff,
        "token_ratio": token_ratio,
        "time_diff_s": time_diff_s,
        "time_ratio": time_ratio,
        "cost_diff_usd": cost_diff_usd,
        "cost_ratio": cost_ratio,
        "attempt_diff": (a_att - b_att) if (a_recs and b_recs) else None,
        "repair_attempt_diff": (a_rep - b_rep) if (a_recs and b_recs) else None,
        "score_diff_per_usd": score_diff_per_usd,
    }
