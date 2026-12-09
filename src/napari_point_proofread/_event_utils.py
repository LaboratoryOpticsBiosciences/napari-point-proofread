"""Helpers for layer-level proofreading activity events."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence, Set
from typing import Any

import numpy as np
from napari.layers import Points

PROOFREAD_EVENT_NAME = 'napari_point_proofread'


def ensure_proofread_event(layer: Points | None) -> None:
    """Ensure the custom proofreading event exists on a points layer."""
    if layer is None:
        return

    if not hasattr(layer.events, PROOFREAD_EVENT_NAME):
        layer.events.add(**{PROOFREAD_EVENT_NAME: None})


def _to_log_value(value: Any) -> Any:
    """Convert values to event-log-friendly Python primitives."""
    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, Set):
        return sorted(_to_log_value(item) for item in value)

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_to_log_value(item) for item in value]

    if isinstance(value, Mapping):
        return {str(key): _to_log_value(item) for key, item in value.items()}

    return value


def emit_proofread_event(
    layer: Points | None,
    *,
    action: str,
    **attributes: Any,
) -> None:
    """Emit a structured proofreading event on the provided points layer."""
    if layer is None:
        return

    ensure_proofread_event(layer)

    payload = {
        'plugin': 'napari-point-proofread',
        'layer_name': layer.name,
        'action': action,
    }
    payload.update(
        {
            key: _to_log_value(value)
            for key, value in attributes.items()
            if value is not None
        }
    )

    with contextlib.suppress(Exception):
        getattr(layer.events, PROOFREAD_EVENT_NAME)(**payload)
