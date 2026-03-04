from __future__ import annotations


def maybe_set_mps_memory_fraction(fraction: float) -> None:
    try:
        frac = float(fraction)
    except Exception:
        return
    if not (0.0 < frac <= 1.0):
        return
    try:
        import torch

        fn = getattr(getattr(torch, "mps", None), "set_per_process_memory_fraction", None)
        if callable(fn):
            fn(frac)
    except Exception:
        return


def maybe_empty_torch_cache(device: str) -> None:
    d = (device or "").strip().lower()
    if not d:
        return
    try:
        import torch

        if d.startswith("cuda"):
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            return

        if d == "mps":
            try:
                if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
                    return
            except Exception:
                return
            try:
                torch.mps.synchronize()
            except Exception:
                pass
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
    except Exception:
        return

