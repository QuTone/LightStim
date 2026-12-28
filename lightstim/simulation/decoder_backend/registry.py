"""Decoder registry: name -> backend -> Decoder class."""
from __future__ import annotations

from contextvars import ContextVar
from typing import Any

# Registry: decoder_name -> { backend -> decoder_class }
_decoder_registry: dict[str, dict[str, type]] = {}

# Names registered as aliases (excluded from list_decoders output)
_ALIASES: set = set()

# A fresh interpreter has no runtime registrations. Capture only the factories
# resolved during validation, including nested chains and overridden aliases.
_Factories = dict[tuple[str, str], type]
_resolved: ContextVar[_Factories | None] = ContextVar("resolved_decoders", default=None)


def _worker_factories(name: str, backend: str, params: dict) -> _Factories:
    factories: _Factories = {}
    token = _resolved.set(factories)
    try:
        get_decoder(name, backend=backend, **params)
    finally:
        _resolved.reset(token)
    return factories


def _register_worker_factories(factories: _Factories) -> None:
    from . import decoders  # noqa: F401 — load built-ins before restoring overrides

    for (name, backend), factory in factories.items():
        register_decoder(name, factory, backend=backend)


def register_decoder(
    name: str,
    decoder_class: type,
    aliases: list[str] | None = None,
    backend: str = "cpu",
) -> None:
    """Register a decoder class under a name, backend, and optional aliases."""
    name = name.lower()
    _decoder_registry.setdefault(name, {})[backend] = decoder_class
    if aliases:
        for alias in aliases:
            a = alias.lower()
            _decoder_registry.setdefault(a, {})[backend] = decoder_class
            _ALIASES.add(a)


def get_decoder(
    name: str,
    backend: str = "cpu",
    **params,
) -> Any:
    """
    Get a decoder instance by name and backend.

    Args:
        name: Decoder name (e.g. 'pymatching', 'bposd').
        backend: 'cpu' or 'gpu'.
        **params: Decoder-specific parameters.

    Returns:
        A native LightStim decoder or a Sinter-compatible plugin.
    """
    from . import decoders  # noqa: F401 — registration happens on import

    name = name.lower()

    if name not in _decoder_registry:
        raise ValueError(f"Unknown decoder '{name}'. Available: {list_decoders()}")
    cls = _decoder_registry[name].get(backend)
    if cls is None:
        hint = {
            "gpu": " Install cudaq_qec for GPU support.",
            "cpu": " Install the optional dependencies with pip install 'lightstim[decoders]'.",
        }.get(backend, "")
        raise ImportError(f"Decoder '{name}' has no '{backend}' backend registered.{hint}")
    factories = _resolved.get()
    if factories is not None:
        factories[name, backend] = cls
    return cls(**params)


def list_decoders() -> list[str]:
    """Return sorted list of registered decoder primary names (aliases excluded)."""
    from . import decoders  # noqa: F401 — ensure decoders are loaded
    return sorted(n for n in _decoder_registry if n not in _ALIASES)


# Keep _unique_decoder_names as a private alias for back-compat
_unique_decoder_names = list_decoders
