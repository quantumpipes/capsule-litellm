# Copyright 2026 Quantum Pipes Technologies, LLC
# SPDX-License-Identifier: Apache-2.0

"""LiteLLM callback that creates sealed Capsules for every LLM call."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from litellm.integrations.custom_logger import CustomLogger
from qp_capsule import Capsule, Capsules, CapsuleType, ToolCall

if TYPE_CHECKING:
    from litellm import ModelResponse

logger = logging.getLogger(__name__)

_RESULT_TRUNCATE = 2000
_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-+/=]{8,}"),
    re.compile(r"(?i)\b(sk-[A-Za-z0-9_\-]{8,})\b"),
    re.compile(r"(?i)\b(api[_-]?key\s*[:=]\s*[\"']?)[^\"'\s,;]{6,}"),
    re.compile(r"(?i)\b(x-api-key\s*[:=]\s*[\"']?)[^\"'\s,;]{6,}"),
    re.compile(r"(?i)\b(authorization\s*[:=]\s*[\"']?)[^\"'\s,;]{6,}"),
    re.compile(r"(?i)\b(AIza[0-9A-Za-z_\-]{20,})\b"),
    re.compile(r"(?i)\b(gh[pousr]_[A-Za-z0-9]{20,})\b"),
)


def _redact_secrets(text: str) -> str:
    """Scrub likely API keys and bearer tokens from logged previews or errors."""
    redacted = text
    for pattern in _SECRET_PATTERNS:
        if pattern.groups == 1:
            if pattern.pattern.endswith(r"\b") and ("sk-" in pattern.pattern or "AIza" in pattern.pattern or "gh[" in pattern.pattern):
                redacted = pattern.sub("[REDACTED]", redacted)
            else:
                redacted = pattern.sub(r"\1[REDACTED]", redacted)
        else:
            redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


class CapsuleLogger(CustomLogger):
    """LiteLLM callback that seals every LLM call into a Capsule.

    Register with LiteLLM::

        import litellm
        from capsule_litellm import CapsuleLogger

        litellm.callbacks = [CapsuleLogger()]

    Every ``litellm.completion()`` / ``litellm.acompletion()`` call will
    automatically produce a sealed, hash-chained Capsule.

    Args:
        capsules: A ``Capsules`` instance for storage, chain, and seal.
                  Defaults to ``Capsules()`` (SQLite in ~/.quantumpipes/).
        agent_id: Identity recorded in each capsule's context section.
        domain: Business domain for filtering. Defaults to ``"chat"``.
        capsule_type: CapsuleType for the records. Defaults to ``CHAT``.
        swallow_errors: If True (default), capsule failures are logged
                        but do not interrupt the LLM call flow.
    """

    def __init__(
        self,
        capsules: Capsules | None = None,
        agent_id: str = "litellm",
        domain: str = "chat",
        capsule_type: CapsuleType = CapsuleType.CHAT,
        *,
        swallow_errors: bool = True,
        store_raw_prompts: bool = False,
    ):
        # Surface storage/config errors at startup at least once. ``Capsules()``
        # raises if the storage backend cannot be initialised (missing extra,
        # unreachable database). Swallowing per-call errors must NOT also hide a
        # broken configuration that means every capsule is silently dropped.
        self._capsules = capsules if capsules is not None else Capsules()
        self._agent_id = agent_id
        self._domain = domain
        self._capsule_type = capsule_type
        self._swallow = swallow_errors
        self._store_raw_prompts = store_raw_prompts
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        super().__init__()

    async def aclose(self) -> None:
        """Await all pending background persistence tasks scheduled from sync hooks."""
        if not self._pending_tasks:
            return
        tasks = tuple(self._pending_tasks)
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
                if self._swallow:
                    logger.error("capsule-litellm: background task failed", exc_info=result)
                else:
                    raise result

    # --- Sync callbacks ---

    def log_success_event(
        self,
        kwargs: dict[str, Any],
        response_obj: ModelResponse,
        start_time: datetime,
        end_time: datetime,
    ) -> None:
        self._record_sync(kwargs, response_obj, start_time, end_time, success=True)

    def log_failure_event(
        self,
        kwargs: dict[str, Any],
        response_obj: Any,
        start_time: datetime,
        end_time: datetime,
    ) -> None:
        self._record_sync(kwargs, response_obj, start_time, end_time, success=False)

    # --- Async callbacks ---

    async def async_log_success_event(
        self,
        kwargs: dict[str, Any],
        response_obj: ModelResponse,
        start_time: datetime,
        end_time: datetime,
    ) -> None:
        await self._record_async(kwargs, response_obj, start_time, end_time, success=True)

    async def async_log_failure_event(
        self,
        kwargs: dict[str, Any],
        response_obj: Any,
        start_time: datetime,
        end_time: datetime,
    ) -> None:
        await self._record_async(kwargs, response_obj, start_time, end_time, success=False)

    # --- Core ---

    async def _persist(self, capsule: Capsule) -> None:
        """Chain, seal, and store a capsule durably.

        Delegates to ``CapsuleChain.seal_and_store`` so the capsule is hash-chained,
        cryptographically sealed (Ed25519, plus ML-DSA-65 when available), and
        written to durable storage in one optimistic-retry transaction.

        Args:
            capsule: The fully-built, unsealed capsule to persist.

        Raises:
            Exception: Propagated from the chain/storage backend on failure.
        """
        await self._capsules.chain.seal_and_store(capsule, seal=self._capsules.seal)

    async def _record_async(
        self,
        kwargs: dict[str, Any],
        response_obj: Any,
        start_time: datetime,
        end_time: datetime,
        *,
        success: bool,
    ) -> None:
        """Build and durably persist a capsule from an async LiteLLM callback."""
        try:
            capsule = self._build(kwargs, response_obj, start_time, end_time, success=success)
            await self._persist(capsule)
        except Exception:
            if self._swallow:
                logger.exception("capsule-litellm: failed to record capsule")
            else:
                raise

    def _record_sync(
        self,
        kwargs: dict[str, Any],
        response_obj: Any,
        start_time: datetime,
        end_time: datetime,
        *,
        success: bool,
    ) -> None:
        """Build and durably persist a capsule from a sync LiteLLM callback.

        LiteLLM sync callbacks may fire with or without a running event loop.
        Mirrors ``qp_capsule.audit``'s sync wrapper: schedule on the running loop
        when present, otherwise drive the coroutine to completion with
        ``asyncio.run``.
        """
        try:
            capsule = self._build(kwargs, response_obj, start_time, end_time, success=success)
            coro = self._persist(capsule)

            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop is not None and loop.is_running():
                # Inside a running loop (e.g. LiteLLM invoked the sync hook from
                # async code): retain a strong task reference so GC cannot drop
                # the task before persistence completes.
                task = loop.create_task(coro)
                self._pending_tasks.add(task)
                task.add_done_callback(self._on_task_done)
            else:
                asyncio.run(coro)
        except Exception:
            if self._swallow:
                logger.exception("capsule-litellm: failed to record capsule")
            else:
                raise

    def _on_task_done(self, task: asyncio.Task[Any]) -> None:
        """Release completed task references and surface background failures."""
        self._pending_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("capsule-litellm: background capsule write failed", exc_info=exc)

    def _build(
        self,
        kwargs: dict[str, Any],
        response_obj: Any,
        start_time: datetime,
        end_time: datetime,
        *,
        success: bool,
    ) -> Capsule:
        messages: list[dict[str, str]] = kwargs.get("messages", [])
        model: str = kwargs.get("model", "unknown")
        call_type: str = kwargs.get("call_type", "completion")

        raw_request = _extract_request(messages)
        prompt_hash = _hash_messages(messages)
        duration_ms = _duration_ms(start_time, end_time)

        result_text, tokens_in, tokens_out, error_msg = _parse_response(
            response_obj, success
        )
        if error_msg is not None:
            error_msg = _redact_secrets(error_msg)
        if self._store_raw_prompts:
            request = raw_request
        elif raw_request:
            request = f"[redacted sha3:{prompt_hash[:16]} len:{len(raw_request)}]"
        else:
            request = ""
        stored_result = (
            result_text[:_RESULT_TRUNCATE]
            if (result_text and self._store_raw_prompts)
            else (
                f"[redacted len:{len(result_text)}]"
                if result_text
                else None
            )
        )

        capsule = Capsule(type=self._capsule_type, domain=self._domain)

        # Trigger
        capsule.trigger.type = "user_request"
        capsule.trigger.source = "litellm"
        capsule.trigger.timestamp = (
            start_time if isinstance(start_time, datetime) else datetime.now(UTC)
        )
        capsule.trigger.request = request

        # Context
        capsule.context.agent_id = self._agent_id
        capsule.context.environment = {
            "model": model,
            "call_type": call_type,
        }

        # Reasoning (pre-execution: what model and prompt were selected)
        capsule.reasoning.model = model
        capsule.reasoning.prompt_hash = prompt_hash
        capsule.reasoning.confidence = 0.0
        capsule.reasoning.analysis = f"LLM {call_type} via LiteLLM"
        capsule.reasoning.selected_option = call_type
        capsule.reasoning.reasoning = f"Routed to {model}"

        # Execution
        capsule.execution.tool_calls = [
            ToolCall(
                tool=f"litellm.{call_type}",
                arguments={"model": model, "message_count": len(messages)},
                result=stored_result,
                success=success,
                duration_ms=duration_ms,
                error=error_msg,
            )
        ]
        capsule.execution.duration_ms = duration_ms
        capsule.execution.resources_used = {
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
        }

        # Outcome
        capsule.outcome.status = "success" if success else "failure"
        capsule.outcome.result = stored_result
        capsule.outcome.summary = f"{'Completed' if success else 'Failed'}: {model}"
        capsule.outcome.error = error_msg
        capsule.outcome.metrics = {
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_ms": duration_ms,
        }

        return capsule


def _extract_request(messages: list[dict[str, str]]) -> str:
    """Pull the last user message as the trigger request."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            return str(content)
    return ""


def _hash_messages(messages: list[dict[str, str]]) -> str:
    """SHA3-256 of the canonical messages JSON (for prompt auditing)."""
    blob = json.dumps(messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha3_256(blob.encode("utf-8")).hexdigest()


def _duration_ms(start: datetime, end: datetime) -> int:
    try:
        return max(0, int((end - start).total_seconds() * 1000))
    except Exception:
        return 0


def _parse_response(
    response_obj: Any, success: bool
) -> tuple[str, int, int, str | None]:
    """Extract result text, token counts, and error from a LiteLLM response."""
    result_text = ""
    tokens_in = 0
    tokens_out = 0
    error_msg: str | None = None

    if success and response_obj is not None:
        try:
            result_text = response_obj.choices[0].message.content or ""
        except (AttributeError, IndexError, TypeError):
            result_text = str(response_obj)

        try:
            usage = response_obj.usage
            tokens_in = getattr(usage, "prompt_tokens", 0) or 0
            tokens_out = getattr(usage, "completion_tokens", 0) or 0
        except AttributeError:
            pass
    elif not success:
        error_msg = str(response_obj) if response_obj is not None else "Unknown error"

    return result_text, tokens_in, tokens_out, error_msg
