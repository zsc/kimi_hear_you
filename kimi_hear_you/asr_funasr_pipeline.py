from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess

from .config import AsrConfig
from .torch_mem import maybe_empty_torch_cache, maybe_set_mps_memory_fraction


@dataclass
class PipelineAsrOutput:
    text: str
    extra: dict[str, str]


def _normalize_spk(s: object) -> str:
    if s is None:
        return ""
    if isinstance(s, str):
        t = s.strip()
        return t
    if isinstance(s, int):
        return f"spk{s}"
    try:
        i = int(s)
        return f"spk{i}"
    except Exception:
        return ""


class FunASRPipelineASR:
    def __init__(self, cfg: AsrConfig) -> None:
        device = (cfg.device or "cpu").strip().lower()
        if device in ("", "auto"):
            try:
                import torch

                device = "mps" if torch.backends.mps.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self.device = device
        self.cfg = cfg
        if self.device == "mps":
            maybe_set_mps_memory_fraction(getattr(cfg, "mps_memory_fraction", 0.0))

        self.model = AutoModel(
            model=str(cfg.funasr_model),
            vad_model=str(cfg.vad_model),
            punc_model=str(cfg.punc_model),
            spk_model=str(cfg.spk_model),
            spk_mode=str(cfg.spk_mode or "punc_segment"),
            hub=str(cfg.funasr_hub or "hf"),
            device=self.device,
            disable_update=True,
            disable_pbar=True,
        )

    def transcribe_pcm_s16le(self, pcm: bytes, sample_rate: int) -> PipelineAsrOutput:
        wav_i16 = np.frombuffer(pcm or b"", dtype=np.int16)
        if wav_i16.size <= 0:
            return PipelineAsrOutput(text="", extra={})
        wav = (wav_i16.astype(np.float32) / 32768.0).reshape(-1)

        res = self.model.generate(
            input=wav,
            cache={},
            language=self.cfg.language,
            use_itn=self.cfg.use_itn,
            merge_vad=False,
            fs=int(sample_rate or 16000),
            return_spk_res=True,
        )
        maybe_empty_torch_cache(self.device)

        text = ""
        extra: dict[str, str] = {}

        if isinstance(res, list) and res:
            item = res[0] if isinstance(res[0], dict) else {}
            try:
                text = str(item.get("text") or "")
            except Exception:
                text = ""

            sentence_info = item.get("sentence_info")
            if isinstance(sentence_info, list) and sentence_info:
                lines: list[str] = []
                spks: list[str] = []
                for seg in sentence_info:
                    if not isinstance(seg, dict):
                        continue
                    sent = (seg.get("sentence") or seg.get("text") or "").strip()
                    if not sent:
                        continue
                    spk = _normalize_spk(seg.get("spk"))
                    if spk:
                        spks.append(spk)
                        lines.append(f"{spk}: {sent}")
                    else:
                        lines.append(sent)

                uniq = sorted({s for s in spks if s})
                if len(uniq) == 1:
                    extra["speaker"] = uniq[0]
                elif len(uniq) > 1:
                    extra["speakers"] = ",".join(uniq)

                joined = "\n".join([ln for ln in lines if ln.strip()]).strip()
                if joined:
                    text = joined

        text = rich_transcription_postprocess(text).strip()
        return PipelineAsrOutput(text=text, extra=extra)
