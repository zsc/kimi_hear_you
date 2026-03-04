from __future__ import annotations

import os
import threading
from dataclasses import dataclass

import numpy as np
from funasr import AutoModel

from .config import SdConfig
from .torch_mem import maybe_empty_torch_cache, maybe_set_mps_memory_fraction


@dataclass
class SpeakerAssignment:
    label: str
    speaker_index: int
    similarity: float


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


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n <= 0:
        return v.astype(np.float32, copy=False)
    return (v / n).astype(np.float32, copy=False)


class FunASRSpeakerEmbedder:
    def __init__(self, cfg: SdConfig) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._model: AutoModel | None = None
        self._device = ""

    @property
    def device(self) -> str:
        if not self._device:
            d = (self.cfg.device or "cpu").strip().lower()
            if d in ("", "auto"):
                d = _pick_best_device()
            if d == "mps" and not _mps_available():
                d = "cpu"
            self._device = d
            if self._device == "mps":
                maybe_set_mps_memory_fraction(getattr(self.cfg, "mps_memory_fraction", 0.0))
        return self._device

    def _ensure_model(self) -> AutoModel:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            self._model = AutoModel(
                model=str(self.cfg.model),
                hub=str(self.cfg.hub or "hf"),
                device=self.device,
                disable_update=True,
                disable_pbar=True,
            )
            return self._model

    def embed_pcm_s16le(
        self,
        pcm_s16le: bytes,
        *,
        sample_rate: int,
        vad_start_ms: int | None = None,
        vad_end_ms: int | None = None,
    ) -> np.ndarray | None:
        if not pcm_s16le:
            return None
        sr = int(sample_rate or 0)
        if sr <= 0:
            return None

        wav_i16 = np.frombuffer(pcm_s16le, dtype=np.int16)
        if wav_i16.size <= 0:
            return None

        if self.cfg.use_vad_crop and vad_start_ms is not None and vad_end_ms is not None:
            if int(vad_end_ms) > int(vad_start_ms) >= 0:
                st = int(sr * int(vad_start_ms) / 1000)
                ed = int(sr * int(vad_end_ms) / 1000)
                if 0 <= st < ed <= wav_i16.shape[0]:
                    wav_i16 = wav_i16[st:ed]
                    if wav_i16.size <= 0:
                        return None

        dur_ms = int(round((wav_i16.shape[0] / sr) * 1000))
        if int(self.cfg.min_duration_ms or 0) > 0 and dur_ms < int(self.cfg.min_duration_ms):
            return None

        wav = (wav_i16.astype(np.float32) / 32768.0).reshape(-1)
        model = self._ensure_model()
        # Pass input fs so models can resample when needed.
        with self._lock:
            res = model.generate(input=wav, fs=sr)
        maybe_empty_torch_cache(self.device)
        if not isinstance(res, list) or not res:
            return None
        item = res[0] if isinstance(res[0], dict) else {}
        emb_t = item.get("spk_embedding")
        if emb_t is None:
            return None
        try:
            emb = emb_t.detach().cpu().numpy()
        except Exception:
            emb = np.array(emb_t)
        emb = np.squeeze(emb)
        if emb.ndim != 1 or emb.size <= 0:
            return None
        return emb.astype(np.float32, copy=False)


class OnlineSpeakerClusterer:
    def __init__(self, cfg: SdConfig) -> None:
        self.cfg = cfg
        self._centroids: list[np.ndarray] = []
        self._counts: list[int] = []

    def speaker_count(self) -> int:
        return len(self._centroids)

    def assign(self, embedding: np.ndarray) -> SpeakerAssignment:
        v = _l2_normalize(np.asarray(embedding, dtype=np.float32).reshape(-1))
        if v.size <= 0:
            return SpeakerAssignment(label="spk?", speaker_index=-1, similarity=0.0)

        if not self._centroids:
            self._centroids = [v]
            self._counts = [1]
            return SpeakerAssignment(label="spk0", speaker_index=0, similarity=1.0)

        sims = [float(np.dot(c, v)) for c in self._centroids]
        best_i = int(np.argmax(sims))
        best_sim = float(sims[best_i])

        thr = float(self.cfg.cosine_threshold)
        max_spk = max(1, int(self.cfg.max_speakers))
        if best_sim >= thr or len(self._centroids) >= max_spk:
            alpha = float(self.cfg.ema_alpha)
            if not (0.0 < alpha <= 1.0):
                alpha = 1.0 / float(self._counts[best_i] + 1)
            c = self._centroids[best_i]
            new_c = _l2_normalize((1.0 - alpha) * c + alpha * v)
            self._centroids[best_i] = new_c
            self._counts[best_i] += 1
            return SpeakerAssignment(label=f"spk{best_i}", speaker_index=best_i, similarity=best_sim)

        idx = len(self._centroids)
        self._centroids.append(v)
        self._counts.append(1)
        return SpeakerAssignment(label=f"spk{idx}", speaker_index=idx, similarity=best_sim)
