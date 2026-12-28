"""Decoder registry: name -> backend -> Decoder class."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from .sector import SectorSolverFactory


@dataclass(frozen=True)
class _Registration:
    decoder: type
    sector_solver: SectorSolverFactory | None = None


# A registry entry can also be a bare class for existing native plugins.
_decoder_registry: dict[str, dict[str, _Registration | type]] = {}

# Names registered as aliases (excluded from list_decoders output)
_ALIASES: set = set()

# A fresh interpreter has no runtime registrations. Capture only the factories
# resolved during validation, including nested chains and overridden aliases.
_Factories = dict[tuple[str, str], _Registration]
_resolved: ContextVar[_Factories | None] = ContextVar("resolved_decoders", default=None)


def _worker_factories(
    name: str, backend: str, params: dict, *, sector: tuple[str, str] | None = None,
) -> _Factories:
    factories: _Factories = {}
    token = _resolved.set(factories)
    try:
        get_decoder(name, backend=backend, **params)
        if sector is not None:
            _sector_factory(*sector)
    finally:
        _resolved.reset(token)
    return factories


def _register_worker_factories(factories: _Factories) -> None:
    from . import decoders  # noqa: F401 — load built-ins before restoring overrides

    for (name, backend), factory in factories.items():
        register_decoder(name, factory.decoder, backend=backend, sector_solver=factory.sector_solver)


def register_decoder(
    name: str,
    decoder_class: type,
    aliases: list[str] | None = None,
    backend: str = "cpu",
    *,
    sector_solver: SectorSolverFactory | None = None,
) -> None:
    """Register recovery and an optional projected sector solver under the same aliases."""
    if sector_solver is not None and not callable(sector_solver):
        raise TypeError("sector_solver must be a callable factory")
    entry = _Registration(decoder_class, sector_solver)
    for key in (name, *(aliases or ())):
        _decoder_registry.setdefault(key.lower(), {})[backend] = entry
    _ALIASES.update(a.lower() for a in aliases or ())


def _lookup(name: str, backend: str) -> _Registration | None:
    from . import decoders  # noqa: F401 — registration happens on import

    name = name.lower()
    entry = _decoder_registry.get(name, {}).get(backend)
    if entry is None:
        return None
    if not isinstance(entry, _Registration):
        entry = _Registration(entry)
    factories = _resolved.get()
    if factories is not None:
        factories[name, backend] = entry
    return entry


def _sector_factory(name: str, backend: str) -> SectorSolverFactory:
    entry = _lookup(name, backend)
    if entry is None or entry.sector_solver is None:
        raise ValueError(
            f"Decoder {name!r} has no sector solver for {backend!r}. "
            f"Available: {list_sector_solvers(backend)}"
        )
    return entry.sector_solver


def list_sector_solvers(backend: str = "cpu") -> list[str]:
    """List installed primary decoder names that support both logical sectors."""
    return [
        name for name in list_decoders()
        if (entry := _lookup(name, backend)) is not None and entry.sector_solver is not None
    ]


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
    entry = _lookup(name, backend)
    if name.lower() not in _decoder_registry:
        raise ValueError(f"Unknown decoder '{name}'. Available: {list_decoders()}")
    if entry is None:
        hint = {
            "gpu": " Install cudaq_qec for GPU support.",
            "cpu": " Install the optional dependencies with pip install 'lightstim[decoders]'.",
        }.get(backend, "")
        raise ImportError(f"Decoder '{name}' has no '{backend}' backend registered.{hint}")
    return entry.decoder(**params)


def list_decoders() -> list[str]:
    """Return sorted list of registered decoder primary names (aliases excluded)."""
    from . import decoders  # noqa: F401 — ensure decoders are loaded
    return sorted(n for n in _decoder_registry if n not in _ALIASES)


# Keep _unique_decoder_names as a private alias for back-compat
_unique_decoder_names = list_decoders
