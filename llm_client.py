"""Reliable client for the offline mock LLM and optional live API."""

import os
import time
import warnings

import mock_llm

BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
LIVE_URL = mock_llm.URL

# Number of HTTP 429 responses successfully recovered.
recovered_429_count = 0


def reset_recovered_429_count():
    """Reset the recovered rate-limit counter."""
    global recovered_429_count
    recovered_429_count = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send chat messages and retry rate-limited requests."""

    global recovered_429_count

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    headers = {
        "Content-Type": "application/json",
    }

    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"

    if live_mode:
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "LLM_MODE is live, but OPENROUTER_API_KEY is not set."
            )

        headers["Authorization"] = f"Bearer {api_key}"

        import requests
        post_function = requests.post
    else:
        headers["Authorization"] = "Bearer offline-test-token"
        post_function = mock_llm.post

    rate_limits_encountered = 0

    for retry_number in range(4):

        if live_mode:
            response = post_function(
                LIVE_URL,
                headers=headers,
                json=payload,
                timeout=30,
            )
        else:
            response = post_function(
                mock_llm.URL,
                headers=headers,
                json=payload,
            )

        if response.status_code == 200:
            if rate_limits_encountered:
                recovered_429_count += rate_limits_encountered

            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "The model response was truncated because max_tokens "
                    "was reached.",
                    RuntimeWarning,
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            rate_limits_encountered += 1

            if retry_number < 3:
                delay = BASE_DELAY * (2 ** retry_number)
                time.sleep(delay)
                continue

            raise RuntimeError(
                "LLM request failed: rate limit (429) continued "
                "after 3 retries."
            )

        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"LLM request failed with HTTP "
                f"{response.status_code}: {response.text}"
            )

        raise RuntimeError(
            f"LLM request failed with HTTP "
            f"{response.status_code}: {response.text}"
        )

    raise RuntimeError("LLM request failed after all retry attempts.")
