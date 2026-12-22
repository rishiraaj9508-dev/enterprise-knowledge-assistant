from __future__ import annotations

from typing import Optional

# Verified per-1M-token USD pricing for known models (only populated when verified).
# Models absent from this table return None rather than fabricating cost.
VERIFIED_MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
}


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> Optional[float]:
    """Return estimated USD cost if verified pricing exists for the model, else None."""
    pricing = VERIFIED_MODEL_PRICING_PER_1M.get(model)
    if pricing is None:
        return None
    input_cost = (max(0, input_tokens) / 1_000_000.0) * pricing["input"]
    output_cost = (max(0, output_tokens) / 1_000_000.0) * pricing["output"]
    return round(input_cost + output_cost, 8)
