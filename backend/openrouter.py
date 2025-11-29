"""OpenRouter API client for making LLM requests."""

import logging
import time
import httpx
from uuid import uuid4
from typing import List, Dict, Any, Optional, Union
from .config import (
    OPENROUTER_API_KEY,
    OPENROUTER_API_URL,
    OPENROUTER_HTTP_REFERER,
    OPENROUTER_APP_TITLE,
    DEFAULT_WEB_SEARCH_OPTIONS,
)

logger = logging.getLogger(__name__)
_SLEEPER = None


async def _sleep(seconds: float) -> None:
    """Async-friendly sleep with lazy import to avoid event-loop issues at import time."""
    global _SLEEPER
    if _SLEEPER is None:
        import asyncio

        _SLEEPER = asyncio.sleep
    await _SLEEPER(seconds)


async def query_model(
    model: str,
    messages: List[Dict[str, str]],
    timeout: Union[float, httpx.Timeout] = 120.0,
    extra_headers: Optional[Dict[str, str]] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    retries: int = 2,
    backoff_base: float = 0.5,
    log_exceptions: bool = True,
    request_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Query a single model via OpenRouter API.

    Args:
        model: OpenRouter model identifier (e.g., "openai/gpt-4o")
        messages: List of message dicts with 'role' and 'content'
        timeout: Request timeout (float seconds or httpx.Timeout for granular control)
        extra_headers: Additional headers to send (e.g., Referer / X-Title)
        extra_body: Additional body fields supported by OpenRouter
        temperature: Optional temperature override
        max_tokens: Optional max_tokens override
        retries: Number of retry attempts on timeout/5xx/429
        backoff_base: Base seconds for exponential backoff
        log_exceptions: Whether to log exceptions (useful for observability)
        request_id: Optional request identifier for log correlation

    Returns:
        Response dict with 'content' and optional 'reasoning_details', or None if failed
    """
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    if OPENROUTER_HTTP_REFERER:
        headers["HTTP-Referer"] = OPENROUTER_HTTP_REFERER
    if OPENROUTER_APP_TITLE:
        headers["X-Title"] = OPENROUTER_APP_TITLE
    if extra_headers:
        headers.update(extra_headers)

    payload = {
        "model": model,
        "messages": messages,
    }
    if DEFAULT_WEB_SEARCH_OPTIONS and "web_search_options" not in payload:
        payload["web_search_options"] = DEFAULT_WEB_SEARCH_OPTIONS
    if extra_body:
        payload.update(extra_body)
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    attempt = 0
    req_id = request_id or f"req-{uuid4().hex[:8]}"
    while attempt <= retries:
        start_ts = time.monotonic()
        logger.info(
            "Request %s model %s start (attempt %s)",
            req_id,
            model,
            attempt + 1,
        )
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    OPENROUTER_API_URL,
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()

                try:
                    data = response.json()
                except ValueError:
                    body_preview = response.text[:500] if response.text else ""
                    logger.error(
                        "Request %s model %s invalid JSON (status=%s ct=%s) body=%r",
                        req_id,
                        model,
                        response.status_code,
                        response.headers.get("content-type"),
                        body_preview,
                    )
                    return None

                message = data["choices"][0]["message"]

                duration = time.monotonic() - start_ts
                logger.info(
                    "Request %s model %s succeeded in %.3fs (attempt %s)",
                    req_id,
                    model,
                    duration,
                    attempt + 1,
                )
                return {
                    "content": message.get("content"),
                    "reasoning_details": message.get("reasoning_details"),
                    "raw": data,
                }

        except httpx.TimeoutException as e:
            duration = time.monotonic() - start_ts
            if log_exceptions:
                logger.warning(
                    "Request %s timeout querying model %s in %.3fs (attempt %s): %s",
                    req_id,
                    model,
                    duration,
                    attempt + 1,
                    e,
                )
        except httpx.HTTPStatusError as e:
            duration = time.monotonic() - start_ts
            status = getattr(e.response, "status_code", None)
            if log_exceptions:
                logger.error(
                    "Request %s HTTP error from model %s: status=%s in %.3fs (attempt %s): %s",
                    req_id,
                    model,
                    status,
                    duration,
                    attempt + 1,
                    e,
                )
            # Retry on 429/5xx, otherwise break
            if status is None or (status not in (429,) and status < 500):
                return None
        except Exception as e:  # pragma: no cover - catch-all
            duration = time.monotonic() - start_ts
            if log_exceptions:
                logger.exception(
                    "Request %s error querying model %s in %.3fs (attempt %s)",
                    req_id,
                    model,
                    duration,
                    attempt + 1,
                )
            return None

        attempt += 1
        if attempt > retries:
            break
        backoff = backoff_base * (2 ** (attempt - 1))
        await _sleep(backoff)

    return None


async def query_models_parallel(
    models: List[str],
    messages: List[Dict[str, str]],
    timeout: Union[float, httpx.Timeout] = 120.0,
    extra_headers: Optional[Dict[str, str]] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    retries: int = 2,
    backoff_base: float = 0.5,
    log_exceptions: bool = True,
    request_id: Optional[str] = None,
    overall_timeout: Optional[float] = None,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    Query multiple models in parallel.

    Args:
        models: List of OpenRouter model identifiers
        messages: List of message dicts to send to each model
        timeout: Request timeout per request (float seconds or httpx.Timeout)
        extra_headers: Additional headers to send (e.g., Referer / X-Title)
        extra_body: Additional body fields supported by OpenRouter
        temperature: Optional temperature override
        max_tokens: Optional max_tokens override
        retries: Number of retry attempts on timeout/5xx/429
        backoff_base: Base seconds for exponential backoff
        log_exceptions: Whether to log exceptions
        request_id: Optional shared request identifier for log correlation
        overall_timeout: Optional overall timeout for all model calls in this batch (seconds)

    Returns:
        Dict mapping model identifier to response dict (or None if failed)
    """
    import asyncio

    base_req_id = request_id or f"req-{uuid4().hex[:8]}"
    logger.info(
        "Request %s starting parallel calls to %d models",
        base_req_id,
        len(models),
    )
    total_models = len(models)

    task_map: Dict[str, "asyncio.Task[Any]"] = {}

    def _log_progress(task: "asyncio.Task[Any]", model: str) -> None:
        """Log how many model calls are still running after one finishes."""
        remaining = [m for m, t in task_map.items() if not t.done()]
        completed = total_models - len(remaining)
        status = "cancelled" if task.cancelled() else "completed"
        logger.info(
            "Request %s model %s %s (%d/%d); remaining: %s",
            base_req_id,
            model,
            status,
            completed,
            total_models,
            ", ".join(remaining) if remaining else "none",
        )

    # Create tasks for all models
    for model in models:
        task_map[model] = asyncio.create_task(
            query_model(
                model,
                messages,
                timeout=timeout,
                extra_headers=extra_headers,
                extra_body=extra_body,
                temperature=temperature,
                max_tokens=max_tokens,
                retries=retries,
                backoff_base=backoff_base,
                log_exceptions=log_exceptions,
                request_id=f"{base_req_id}:{model}",
            )
        )
        task_map[model].add_done_callback(
            lambda t, model=model: _log_progress(t, model)
        )

    done, pending = await asyncio.wait(
        task_map.values(),
        timeout=overall_timeout,
        return_when=asyncio.ALL_COMPLETED,
    )

    # Cancel any stragglers only if an overall timeout was provided
    if overall_timeout is not None and pending:
        for task in pending:
            task.cancel()
        logger.warning(
            "Request %s overall timeout reached; cancelling %d pending model(s)",
            base_req_id,
            len(pending),
        )

    responses: Dict[str, Optional[Dict[str, Any]]] = {}
    for model, task in task_map.items():
        if task in done:
            try:
                resp = task.result()
                responses[model] = resp
            except Exception:
                if log_exceptions:
                    logger.exception(
                        "Request %s model %s raised unhandled exception",
                        base_req_id,
                        model,
                    )
                responses[model] = None
        else:
            responses[model] = None

    success_count = sum(1 for r in responses.values() if r is not None)
    failure_count = len(models) - success_count
    logger.info(
        "Request %s completed: %d success, %d failed",
        base_req_id,
        success_count,
        failure_count,
    )

    return responses
