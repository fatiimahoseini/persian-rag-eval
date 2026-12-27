"""Shared HTTP retry helper for external LLM and reranker REST APIs."""

from __future__ import annotations

import time

import httpx


def post_json_with_retry(
    client: httpx.Client,
    url: str,
    payload: dict,
    max_retries: int = 5,
    initial_429_delay: float = 15.0,
) -> dict:
    """POST JSON with retry on transient transport errors, 429 rate limits, and 5xx."""
    delay = initial_429_delay
    for attempt in range(max_retries):
        try:
            resp = client.post(url, json=payload)
        except httpx.TransportError:
            if attempt < max_retries - 1:
                time.sleep(3.0)
                continue
            raise

        if resp.status_code == 429 and attempt < max_retries - 1:
            if "per day" in resp.text.lower():
                raise RuntimeError(f"Daily API quota exceeded for {url}: {resp.text[:300]}")
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if retry_after and retry_after.isdigit() else delay
            time.sleep(min(wait_s, 65.0))
            delay = min(delay * 2, 65.0)
            continue

        if resp.status_code in (500, 502, 503, 504) and attempt < max_retries - 1:
            time.sleep(4.0)
            continue

        resp.raise_for_status()
        return resp.json()

    raise RuntimeError(f"Exceeded max retries for {url}")
