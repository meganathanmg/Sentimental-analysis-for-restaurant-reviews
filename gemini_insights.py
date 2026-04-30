from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BatchInsightsInput:
    restaurant_name: str
    row_count: int
    avg_compound: float
    pos_count: int
    neg_count: int
    neu_count: int
    top_positive: list[str]
    top_negative: list[str]
    aspect_avgs: dict[str, float]


def generate_gemini_summary(api_key: str, data: BatchInsightsInput) -> str:
    """
    Server-side Gemini summary.
    Keep prompt short, deterministic-ish, and safe for logs.
    """
    import google.generativeai as genai

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")

    prompt = f"""
You are an analytics assistant for a restaurant owner.
Write a concise, actionable summary in 6-10 bullet points.
Focus on what to keep doing, what to fix, and what to investigate next.

Restaurant: {data.restaurant_name}
Reviews in batch: {data.row_count}
Avg compound: {data.avg_compound:.3f}
Counts: positive={data.pos_count}, neutral={data.neu_count}, negative={data.neg_count}

Aspect avg compound (service/food/ambiance if present):
{data.aspect_avgs}

Top positive examples:
{data.top_positive}

Top negative examples:
{data.top_negative}
""".strip()

    resp = model.generate_content(prompt)
    text = getattr(resp, "text", None) or ""
    return text.strip() or "No summary returned."

