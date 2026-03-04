from __future__ import annotations

import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess

from .config import AsrConfig
from .torch_mem import maybe_empty_torch_cache, maybe_set_mps_memory_fraction


def _resolve_hf_snapshot_dir(model_root: Path) -> Path:
    if (model_root / "config.yaml").exists() and (model_root / "model.pt").exists():
        return model_root

    snapshots = model_root / "snapshots"
    if snapshots.is_dir():
        cand = [p for p in snapshots.iterdir() if p.is_dir()]
        if not cand:
            raise FileNotFoundError(f"No snapshots found in: {snapshots}")
        cand.sort(key=lambda p: p.stat().st_mtime)
        chosen = cand[-1]
        if (chosen / "config.yaml").exists() and (chosen / "model.pt").exists():
            return chosen
        return chosen

    return model_root


class SenseVoiceSmallASR:
    def __init__(self, cfg: AsrConfig) -> None:
        model_dir = _resolve_hf_snapshot_dir(Path(cfg.model_path).expanduser())
        self.model_dir = model_dir
        device = (cfg.device or "cpu").strip().lower()
        if device in ("", "auto"):
            device = _pick_best_device()
        if device == "mps" and not _mps_available():
            device = "cpu"
        self.device = device
        if self.device == "mps":
            maybe_set_mps_memory_fraction(getattr(cfg, "mps_memory_fraction", 0.0))

        try:
            self.model = AutoModel(
                model=str(model_dir),
                hub="hf",
                device=device,
                disable_update=True,
                disable_pbar=True,
            )
        except Exception:
            if device != "cpu":
                self.device = "cpu"
                self.model = AutoModel(
                    model=str(model_dir),
                    hub="hf",
                    device="cpu",
                    disable_update=True,
                    disable_pbar=True,
                )
            else:
                raise
        self.language = cfg.language
        self.use_itn = cfg.use_itn
        # Reuse a single temp path to avoid per-utterance tempdir churn.
        self._tmpdir = tempfile.TemporaryDirectory(prefix="kimi_hear_you_asr_")
        self._wav_path = Path(self._tmpdir.name) / "utt.wav"

    def transcribe_pcm_s16le(self, pcm: bytes, sample_rate: int) -> str:
        _write_wav(self._wav_path, pcm, sample_rate)
        res = self.model.generate(
            input=str(self._wav_path),
            cache={},
            language=self.language,
            use_itn=self.use_itn,
            batch_size_s=60,
            merge_vad=False,
        )
        text = ""
        try:
            text = res[0].get("text", "") if res else ""
        except Exception:
            text = str(res)
        out = rich_transcription_postprocess(text).strip()
        maybe_empty_torch_cache(self.device)
        return out


def _write_wav(path: Path, pcm_s16le: bytes, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_s16le)


def _mps_available() -> bool:
    try:
        import torch

        return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:
        return False


def _pick_best_device() -> str:
    if _mps_available():
        return "mps"
    return "cpu"
