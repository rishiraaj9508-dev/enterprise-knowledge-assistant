from __future__ import annotations

from contextlib import contextmanager
import logging
from typing import Any, Iterator

from dotenv import load_dotenv
from langfuse import get_client, propagate_attributes

# Load environment variables from project .env
load_dotenv()

logger = logging.getLogger(__name__)

# Reuse one client throughout the application
langfuse = get_client()


class _NoOpObservation:
    """Fallback observation when Langfuse is unavailable or raises an error."""

    def update(self, **kwargs: Any) -> "_NoOpObservation":
        return self

    def end(self, **kwargs: Any) -> None:
        return None


def safe_update(observation: Any, **kwargs: Any) -> None:
    """Safely update a Langfuse observation without breaking the caller."""
    if observation is None:
        return
    try:
        observation.update(**kwargs)
    except Exception as exc:
        logger.warning("Langfuse observation update failed: %s", exc)


@contextmanager
def safe_observation(
    *,
    name: str,
    as_type: str = "span",
    **kwargs: Any,
) -> Iterator[Any]:
    """Start a Langfuse observation safely.

    If Langfuse fails to start or finish an observation, the core RAG
    pipeline continues uninterrupted. If the wrapped application code raises
    an exception, the observation is marked with ``level="ERROR"`` and
    ``status_message`` before re-raising.
    """
    cm = None
    obs: Any = None
    try:
        cm = langfuse.start_as_current_observation(
            as_type=as_type,
            name=name,
            **kwargs,
        )
        obs = cm.__enter__()
    except Exception as exc:
        logger.warning("Langfuse observation '%s' failed to start: %s", name, exc)
        cm = None
        obs = _NoOpObservation()

    try:
        yield obs
    except Exception as app_exc:
        safe_update(
            obs,
            level="ERROR",
            status_message=str(app_exc),
            metadata={"error_type": type(app_exc).__name__},
        )
        if cm is not None:
            try:
                cm.__exit__(type(app_exc), app_exc, app_exc.__traceback__)
            except Exception as trace_exc:
                logger.warning("Langfuse observation '%s' failed on error exit: %s", name, trace_exc)
        raise
    else:
        if cm is not None:
            try:
                cm.__exit__(None, None, None)
            except Exception as trace_exc:
                logger.warning("Langfuse observation '%s' failed on exit: %s", name, trace_exc)


@contextmanager
def safe_propagate_attributes(**kwargs: Any) -> Iterator[None]:
    """Safely propagate Langfuse trace attributes without breaking the caller."""
    cm = None
    try:
        cm = propagate_attributes(**kwargs)
        cm.__enter__()
    except Exception as exc:
        logger.warning("Langfuse attribute propagation failed: %s", exc)
        cm = None

    try:
        yield
    except Exception as app_exc:
        if cm is not None:
            try:
                cm.__exit__(type(app_exc), app_exc, app_exc.__traceback__)
            except Exception as trace_exc:
                logger.warning("Langfuse attribute propagation exit failed: %s", trace_exc)
        raise
    else:
        if cm is not None:
            try:
                cm.__exit__(None, None, None)
            except Exception as trace_exc:
                logger.warning("Langfuse attribute propagation exit failed: %s", trace_exc)


def check_langfuse_connection() -> bool:
    """Verify Langfuse credentials and connectivity."""
    try:
        return bool(langfuse.auth_check())
    except Exception as exc:
        logger.warning("Langfuse auth_check failed: %s", exc)
        return False


def flush_langfuse() -> None:
    """Flush pending telemetry events."""
    try:
        langfuse.flush()
    except Exception as exc:
        logger.warning("Langfuse flush failed: %s", exc)
