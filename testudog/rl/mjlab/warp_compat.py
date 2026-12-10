from __future__ import annotations

from types import SimpleNamespace


def install_warp_compat() -> None:
    """Install compatibility shims for mjlab against newer Warp releases."""
    import warp as wp

    if hasattr(wp, "context"):
        return

    class _RuntimeCompat:
        @property
        def driver_version(self) -> tuple[int, int] | None:
            return wp.get_cuda_driver_version()

    wp.context = SimpleNamespace(runtime=_RuntimeCompat())
