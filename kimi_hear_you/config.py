from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    device: str = "default"
    frame_ms: int = 30


@dataclass
class VadConfig:
    backend: str = "webrtcvad"
    webrtcvad_mode: int = 2  # 0-3 (more aggressive = 3)
    speech_start_threshold: float = 0.6
    speech_end_silence_ms: int = 650
    min_utterance_ms: int = 400
    max_utterance_ms: int = 20000
    start_window_ms: int = 300
    pre_roll_ms: int = 120
    post_roll_ms: int = 120


@dataclass
class AsrConfig:
    engine: str = "sensevoice-small"
    model_path: str = "~/.cache/huggingface/hub/models--FunAudioLLM--SenseVoiceSmall/"
    device: str = "cpu"  # auto | cpu | cuda:0 | mps
    # When using Apple Silicon / CUDA, this can cap how much memory the backend is allowed
    # to allocate. 0 disables (recommended unless you see runaway memory).
    mps_memory_fraction: float = 0.0
    workers: int = 1
    timeout_ms: int = 15000
    language: str = "auto"
    use_itn: bool = True
    # Defensive backpressure / ordering safety
    utterance_queue_maxsize: int = 32  # 0 = unbounded
    asr_out_queue_maxsize: int = 128  # 0 = unbounded
    writer_gap_timeout_ms: int = 5000  # skip missing seq after this time (0 disables)
    writer_max_pending: int = 512  # flush/skip if pending grows beyond this (0 disables)
    # FunASR pipeline models (used when engine=paraformer-vad-punc-spk)
    funasr_model: str = "paraformer-zh"
    funasr_hub: str = "hf"  # hf | ms
    vad_model: str = "fsmn-vad"
    punc_model: str = "ct-punc"
    spk_model: str = "cam++"
    spk_mode: str = "punc_segment"  # default | vad_segment | punc_segment


@dataclass
class SdConfig:
    # Speaker Diarization (online clustering on speaker embeddings)
    enabled: bool = False
    # FunASR speaker embedding model (HF alias: "cam++" -> funasr/campplus)
    model: str = "cam++"
    hub: str = "hf"  # hf | ms
    device: str = "auto"  # auto | cpu | cuda:0 | mps
    # Optional cap for Apple Silicon MPS memory usage. 0 disables.
    mps_memory_fraction: float = 0.0
    # Cosine similarity threshold for "same speaker"
    cosine_threshold: float = 0.75
    # Limit number of speaker clusters
    max_speakers: int = 6
    # Centroid update EMA factor (0 -> auto by counts)
    ema_alpha: float = 0.15
    # Skip embedding for too-short utterances
    min_duration_ms: int = 900
    # Crop to VAD speech region before embedding
    use_vad_crop: bool = True


@dataclass
class FilterConfig:
    enabled: bool = True
    blacklist_regex_path: str = "./filters/asr_blacklist_regex.txt"
    drop_punct_only: bool = True
    drop_single_hangul: bool = True
    drop_hangul_only_max_chars: int = 2
    # Drop short "token soup" outputs containing Hangul mixed with other scripts,
    # e.g. VAD false positives like: "응 에天 Aq ..."
    drop_hangul_mixed_gibberish: bool = True
    hangul_mixed_max_meaningful_chars: int = 24
    hangul_mixed_min_han_run: int = 2
    hangul_mixed_min_latin_run: int = 3


@dataclass
class StorageConfig:
    data_dir: str = "./data"
    transcript_path: str = "./data/transcript.md"
    events_path: str = "./data/events.jsonl"
    kimi_raw_dir: str = "./data/kimi_raw"


@dataclass
class KimiConfig:
    mode: str = "cli"
    command: str = "kimi"
    timeout_ms: int = 20000
    prompt_template_path: str = "./prompts/kimi.md"
    context_last_n_utterances: int = 10
    debounce_ms: int = 800
    buffer_ms: int = 1200
    throttle_ms: int = 10000
    min_trigger_chars: int = 3
    # Linear backoff for Kimi rate limits (HTTP 429)
    rate_limit_backoff_step_ms: int = 10000
    rate_limit_backoff_max_ms: int = 120000
    # Context management (prompt-side; avoids huge/noisy prompts)
    context_summary_path: str = "./data/context_summary.md"
    context_summary_max_lines: int = 30
    context_summary_line_chars: int = 72
    context_compact_every_calls: int = 12
    context_recent_n_when_summary: int = 6


@dataclass
class OverlayConfig:
    enabled: bool = True
    always_on_top: bool = True
    width_px: int = 520
    height_px: int = 90
    position: str = "top_right"  # top | top_right
    margin_px: int = 16
    marquee: bool = True
    font_size: int = 16


@dataclass
class UiConfig:
    web_host: str = "127.0.0.1"
    web_port: int = 17890
    overlay: OverlayConfig = field(default_factory=OverlayConfig)


@dataclass
class AppSectionConfig:
    timezone: str = "America/Los_Angeles"
    poll_interval_ms: int = 200


@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    asr: AsrConfig = field(default_factory=AsrConfig)
    sd: SdConfig = field(default_factory=SdConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    kimi: KimiConfig = field(default_factory=KimiConfig)
    ui: UiConfig = field(default_factory=UiConfig)
    app: AppSectionConfig = field(default_factory=AppSectionConfig)


def _merge_dataclass(obj: Any, updates: dict[str, Any]) -> None:
    for f in fields(obj):
        name = f.name
        if name not in updates:
            continue
        cur = getattr(obj, name)
        val = updates[name]
        if is_dataclass(cur) and isinstance(val, dict):
            _merge_dataclass(cur, val)
        else:
            setattr(obj, name, val)


def load_config(config_path: str | Path) -> tuple[AppConfig, Path]:
    path = Path(config_path)
    base_dir = path.parent.resolve()
    cfg = AppConfig()
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Config root must be a mapping, got: {type(data)}")
        _merge_dataclass(cfg, data)
    finalize_config(cfg, base_dir)
    return cfg, base_dir


def _resolve_path(base_dir: Path, p: str) -> Path:
    pp = Path(p).expanduser()
    if pp.is_absolute():
        return pp
    return (base_dir / pp).resolve()


def finalize_config(cfg: AppConfig, base_dir: Path) -> None:
    cfg.storage.data_dir = str(_resolve_path(base_dir, cfg.storage.data_dir))
    cfg.storage.transcript_path = str(_resolve_path(base_dir, cfg.storage.transcript_path))
    cfg.storage.events_path = str(_resolve_path(base_dir, cfg.storage.events_path))
    cfg.storage.kimi_raw_dir = str(_resolve_path(base_dir, cfg.storage.kimi_raw_dir))
    cfg.kimi.prompt_template_path = str(_resolve_path(base_dir, cfg.kimi.prompt_template_path))
    cfg.kimi.context_summary_path = str(_resolve_path(base_dir, cfg.kimi.context_summary_path))
    cfg.filters.blacklist_regex_path = str(
        _resolve_path(base_dir, cfg.filters.blacklist_regex_path)
    )
    cfg.asr.model_path = str(Path(cfg.asr.model_path).expanduser())
    cfg.sd.model = str(Path(cfg.sd.model).expanduser()) if "~" in str(cfg.sd.model) else cfg.sd.model


def ensure_storage_dirs(cfg: AppConfig) -> None:
    Path(cfg.storage.data_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.storage.kimi_raw_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.storage.transcript_path).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.storage.events_path).parent.mkdir(parents=True, exist_ok=True)
