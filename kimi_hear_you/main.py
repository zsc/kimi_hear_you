from __future__ import annotations

import argparse
import queue
import re
import signal
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import uvicorn
from zoneinfo import ZoneInfo

from .audio_listener import AudioListener, Utterance
from .asr_sensevoice import SenseVoiceSmallASR
from .asr_funasr_pipeline import FunASRPipelineASR, PipelineAsrOutput
from .config import AppConfig, ensure_storage_dirs, load_config
from .file_watcher import NewTranscript, TranscriptFileWatcher
from .kimi_output_parser import parse_kimi_output
from .kimi_runner_pty import KimiRunnerPTY
from .overlay_ui import OverlayConfigView, OverlayWindow
from .storage import EventsWriter, make_event_id
from .transcript_writer import TranscriptMeta, TranscriptWriter
from .utils import now_iso, read_text, write_text
from .web_server import create_app
from .speaker_diarization import FunASRSpeakerEmbedder, OnlineSpeakerClusterer
from .asr_text_filter import (
    load_blacklist_regexes,
    meaningful_char_count,
    normalize_asr_text,
    should_drop_asr_text,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kimi_hear_you")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run listener + watcher + UI")
    run_p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    run_p.add_argument("--no-ui", action="store_true", help="Disable overlay window")
    run_p.add_argument("--no-web", action="store_true", help="Disable local web UI server")
    run_p.add_argument("--no-kimi", action="store_true", help="Disable Kimi trigger (ASR only)")
    run_p.add_argument("--no-sd", action="store_true", help="Disable speaker diarization/embedding")

    args = parser.parse_args(argv)

    if args.cmd == "run":
        return _cmd_run(args)

    return 1


def _cmd_run(args: Any) -> int:
    cfg, base_dir = load_config(args.config)
    ensure_storage_dirs(cfg)

    tz = ZoneInfo(cfg.app.timezone)

    stop_event = threading.Event()

    status_q: "queue.Queue[str]" = queue.Queue()
    overlay_q: "queue.Queue[str]" = queue.Queue()
    utter_q_max = max(0, int(getattr(cfg.asr, "utterance_queue_maxsize", 0) or 0))
    utter_q: "queue.Queue[Utterance]" = (
        queue.Queue(maxsize=utter_q_max) if utter_q_max > 0 else queue.Queue()
    )
    watch_q: "queue.Queue[NewTranscript]" = queue.Queue()

    overlay_enabled = (not args.no_ui) and bool(cfg.ui.overlay.enabled)
    show_asr_in_overlay = bool(args.no_kimi)

    transcript_writer = TranscriptWriter(cfg.storage.transcript_path)
    events_writer = EventsWriter(cfg.storage.events_path)

    sd_embedder: FunASRSpeakerEmbedder | None = None
    sd_clusterer: OnlineSpeakerClusterer | None = None
    sd_error_logged = False
    if getattr(cfg, "sd", None) is not None and bool(cfg.sd.enabled) and (not args.no_sd):
        try:
            sd_embedder = FunASRSpeakerEmbedder(cfg.sd)
            sd_clusterer = OnlineSpeakerClusterer(cfg.sd)
            status_q.put(f"SD: enabled (model={cfg.sd.model}, device={sd_embedder.device})")
        except Exception as e:
            status_q.put(f"SD: disabled (error: {e})")
            sd_embedder = None
            sd_clusterer = None

    def status_forwarder() -> None:
        while not stop_event.is_set():
            try:
                msg = status_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if overlay_enabled:
                if "error" in msg.lower():
                    overlay_q.put(msg)
            else:
                print(msg, flush=True)

    threading.Thread(target=status_forwarder, name="status", daemon=True).start()

    def overlay_forwarder() -> None:
        # When overlay is disabled, still surface overlay updates (mainly Kimi summaries)
        # to stdout so users can see them in the terminal.
        while not stop_event.is_set():
            try:
                msg = overlay_q.get(timeout=0.2)
            except queue.Empty:
                continue
            s = (msg or "").strip()
            if not s:
                continue
            low = s.lower()
            if low.startswith("listening"):
                print(s, flush=True)
            elif low.startswith("asr:"):
                print(s, flush=True)
            elif low.startswith("kimi:"):
                print(s, flush=True)
            else:
                print(f"Kimi: {s}", flush=True)

    if not overlay_enabled:
        threading.Thread(target=overlay_forwarder, name="overlay_stdout", daemon=True).start()

    def emit_kimi_overlay(msg: str) -> None:
        overlay_q.put(msg)
        # When overlay is enabled, also print to stdout so users still see Kimi replies
        # in the terminal (useful when the overlay is hidden/off-screen).
        if overlay_enabled:
            s = (msg or "").strip()
            if not s:
                return
            if s.lower().startswith("kimi:"):
                print(s, flush=True)
            else:
                print(f"Kimi: {s}", flush=True)

    # Web server
    server = None
    server_thread = None
    web_url = f"http://{cfg.ui.web_host}:{cfg.ui.web_port}/"
    if not args.no_web:
        app = create_app(
            events_path=cfg.storage.events_path, web_port=cfg.ui.web_port, filters_cfg=cfg.filters
        )
        server = uvicorn.Server(
            uvicorn.Config(app, host=cfg.ui.web_host, port=cfg.ui.web_port, log_level="warning")
        )
        server_thread = threading.Thread(target=server.run, name="web", daemon=True)
        server_thread.start()

    # Audio listener thread
    listener = AudioListener(
        cfg,
        timezone=tz,
        out_queue=utter_q,
        status_queue=status_q,
        stop_event=stop_event,
    )
    listener_thread = threading.Thread(target=listener.run_forever, name="mic", daemon=True)
    listener_thread.start()

    # ASR workers (optionally concurrent), with ordered writer
    asr_workers = max(1, int(getattr(cfg.asr, "workers", 1)))
    if asr_workers > 1 and str(cfg.asr.device).lower().strip().startswith(("mps", "cuda")):
        status_q.put(f"ASR: forcing workers=1 for device={cfg.asr.device}")
        asr_workers = 1

    asr_out_q_max = max(0, int(getattr(cfg.asr, "asr_out_queue_maxsize", 0) or 0))
    asr_out_q: "queue.Queue[dict[str, Any]]" = (
        queue.Queue(maxsize=asr_out_q_max) if asr_out_q_max > 0 else queue.Queue()
    )

    def asr_worker(worker_id: int) -> None:
        nonlocal sd_error_logged
        blacklist_path = Path(cfg.filters.blacklist_regex_path)
        blacklist_mtime = blacklist_path.stat().st_mtime if blacklist_path.exists() else 0.0
        blacklist = load_blacklist_regexes(blacklist_path)

        def maybe_reload_blacklist() -> None:
            nonlocal blacklist_mtime, blacklist
            try:
                mtime = blacklist_path.stat().st_mtime
            except FileNotFoundError:
                if blacklist_mtime != 0.0:
                    blacklist_mtime = 0.0
                    blacklist = []
                return
            if mtime != blacklist_mtime:
                blacklist_mtime = mtime
                blacklist = load_blacklist_regexes(blacklist_path)

        engine = str(getattr(cfg.asr, "engine", "sensevoice-small") or "sensevoice-small").strip()
        if engine == "sensevoice-small":
            model: Any = SenseVoiceSmallASR(cfg.asr)
        elif engine == "paraformer-vad-punc-spk":
            model = FunASRPipelineASR(cfg.asr)
        else:
            status_q.put(f"ASR error: unsupported engine={engine}")
            return

        while not stop_event.is_set():
            try:
                utt = utter_q.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                maybe_reload_blacklist()
                t0 = time.time()
                asr_meta: dict[str, str] = {}
                raw = model.transcribe_pcm_s16le(utt.audio.pcm_s16le, sample_rate=utt.audio.sample_rate)
                if isinstance(raw, PipelineAsrOutput):
                    text = raw.text
                    asr_meta = dict(raw.extra or {})
                else:
                    text = str(raw or "")
                latency_ms = int((time.time() - t0) * 1000)

                normalized = normalize_asr_text(text)
                decision = should_drop_asr_text(normalized, cfg=cfg.filters, blacklist=blacklist)
                speaker_embedding = None
                if sd_embedder is not None and not decision.drop:
                    try:
                        speaker_embedding = sd_embedder.embed_pcm_s16le(
                            utt.audio.pcm_s16le,
                            sample_rate=utt.audio.sample_rate,
                            vad_start_ms=utt.audio.vad_start_ms,
                            vad_end_ms=utt.audio.vad_end_ms,
                        )
                    except Exception as e:
                        if not sd_error_logged:
                            status_q.put(f"SD error: {e}")
                            sd_error_logged = True

                asr_out_q.put(
                    {
                        "seq": utt.seq,
                        "time_local": utt.time_local,
                        "text": normalized,
                        "asr_meta": asr_meta,
                        "duration_ms": utt.audio.duration_ms,
                        "vad_start_ms": utt.audio.vad_start_ms,
                        "vad_end_ms": utt.audio.vad_end_ms,
                        "latency_ms": latency_ms,
                        "filtered": decision.drop,
                        "filter_reason": decision.reason,
                        "speaker_embedding": speaker_embedding,
                        "status": "ok",
                        "worker_id": worker_id,
                        "error": None,
                    }
                )
            except Exception as e:
                asr_out_q.put(
                    {
                        "seq": getattr(utt, "seq", 0),
                        "time_local": getattr(utt, "time_local", datetime.now(tz)),
                        "text": "",
                        "duration_ms": getattr(getattr(utt, "audio", None), "duration_ms", 0),
                        "vad_start_ms": getattr(getattr(utt, "audio", None), "vad_start_ms", 0),
                        "vad_end_ms": getattr(getattr(utt, "audio", None), "vad_end_ms", 0),
                        "latency_ms": 0,
                        "filtered": True,
                        "filter_reason": "asr_error",
                        "status": f"error: {e}",
                        "worker_id": worker_id,
                        "error": str(e),
                    }
                )

    def asr_writer() -> None:
        pending: dict[int, dict[str, Any]] = {}
        next_seq = 1
        gap_since_ts: float | None = None
        gap_timeout_s = max(0.0, float(getattr(cfg.asr, "writer_gap_timeout_ms", 0) or 0) / 1000.0)
        max_pending = max(0, int(getattr(cfg.asr, "writer_max_pending", 0) or 0))
        while not stop_event.is_set():
            try:
                r = asr_out_q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                seq = int(r.get("seq") or 0)
            except Exception:
                seq = 0
            if seq <= 0:
                continue
            pending[seq] = r

            # Defensive: drop stale results if seq ever goes backwards
            if pending:
                stale = [s for s in pending.keys() if s < next_seq]
                for s in stale:
                    pending.pop(s, None)
                if stale:
                    status_q.put(f"ASR warning: dropped stale seq (<{next_seq}) x{len(stale)}")

            while True:
                if next_seq not in pending:
                    if not pending:
                        gap_since_ts = None
                        break
                    if gap_since_ts is None:
                        gap_since_ts = time.time()
                        break
                    if (max_pending > 0 and len(pending) > max_pending) or (
                        gap_timeout_s > 0 and (time.time() - gap_since_ts) >= gap_timeout_s
                    ):
                        min_seq = min(pending.keys())
                        if min_seq > next_seq:
                            status_q.put(
                                f"ASR warning: missing seq {next_seq}..{min_seq-1}; skipping ahead"
                            )
                        next_seq = min_seq
                        gap_since_ts = None
                        continue
                    break

                gap_since_ts = None
                res = pending.pop(next_seq)
                next_seq += 1

                text_out = (res.get("text") or "").strip()
                filtered = bool(res.get("filtered"))
                filter_reason = res.get("filter_reason")
                status = str(res.get("status") or "ok")
                latency_ms = int(res.get("latency_ms") or 0)

                extra: dict[str, str] = {}
                if filtered:
                    extra["kimi"] = "skip"
                    if filter_reason:
                        extra["filter_reason"] = str(filter_reason)

                asr_meta = res.get("asr_meta") or {}
                asr_speaker = ""
                if isinstance(asr_meta, dict):
                    asr_speaker = str(asr_meta.get("speaker") or "").strip()

                speaker = ""
                speaker_sim = 0.0
                speaker_from_sd = False
                if sd_clusterer is not None:
                    emb = res.get("speaker_embedding")
                    if emb is not None:
                        try:
                            assign = sd_clusterer.assign(emb)
                            speaker = assign.label
                            speaker_sim = float(assign.similarity)
                            if speaker and speaker != "spk?":
                                extra["speaker"] = speaker
                                speaker_from_sd = True
                        except Exception:
                            speaker = ""
                            speaker_sim = 0.0
                if (not speaker) and asr_speaker and "speaker" not in extra:
                    speaker = asr_speaker
                    extra["speaker"] = speaker

                if isinstance(asr_meta, dict):
                    for k, v in asr_meta.items():
                        if k == "speaker":
                            continue
                        if k in extra:
                            continue
                        if v is None:
                            continue
                        extra[str(k)] = str(v)

                t_local = res.get("time_local") or datetime.now(tz)
                transcript_writer.append_utterance(
                    t_local,
                    text_out,
                    TranscriptMeta(
                        source="mic",
                        lang=cfg.asr.language,
                        duration_ms=int(res.get("duration_ms") or 0),
                        vad_start_ms=int(res.get("vad_start_ms") or 0),
                        vad_end_ms=int(res.get("vad_end_ms") or 0),
                        extra=extra,
                    ),
                )

                events_writer.append(
                    {
                        "type": "asr_transcript",
                        "time": now_iso(datetime.now(tz)),
                        "utterance_time": now_iso(t_local),
                        "text": text_out,
                        "duration_ms": int(res.get("duration_ms") or 0),
                        "meta": {
                            "latency_ms": latency_ms,
                            "status": status,
                            "filtered": filtered,
                            "filter_reason": filter_reason,
                            "speaker": speaker or None,
                            "speaker_sim": round(speaker_sim, 3) if speaker_from_sd else None,
                            "speaker_count": sd_clusterer.speaker_count()
                            if (speaker_from_sd and sd_clusterer)
                            else None,
                            "worker_id": int(res.get("worker_id") or 0),
                        },
                    }
                )

                if show_asr_in_overlay and (not filtered) and text_out:
                    shown = text_out.strip()
                    if len(shown) > 220:
                        shown = shown[:219].rstrip() + "…"
                    if speaker:
                        overlay_q.put(f"ASR: {speaker}: {shown}")
                    else:
                        overlay_q.put(f"ASR: {shown}")

                if filtered:
                    status_q.put(f"ASR filtered ({filter_reason or 'unknown'}): {text_out[:60]}")
                if status != "ok" and res.get("error"):
                    status_q.put(f"ASR error: {res.get('error')}")

    for wid in range(asr_workers):
        threading.Thread(target=asr_worker, args=(wid + 1,), name=f"asr{wid+1}", daemon=True).start()
    threading.Thread(target=asr_writer, name="asr_write", daemon=True).start()

    # Watcher + Kimi worker
    kimi_runner = KimiRunnerPTY(command=cfg.kimi.command, timeout_ms=cfg.kimi.timeout_ms)

    watcher_thread = None
    kimi_thread = None

    if not args.no_kimi:
        watcher = TranscriptFileWatcher(
            cfg, transcript_path=cfg.storage.transcript_path, out_queue=watch_q, stop_event=stop_event
        )
        watcher.start_at_end()
        watcher_thread = threading.Thread(target=watcher.run_forever, name="watch", daemon=True)
        watcher_thread.start()

        prompt_template = read_text(cfg.kimi.prompt_template_path)

        id_prefix = ""
        id_counter = 0

        def kimi_worker() -> None:
            nonlocal id_prefix, id_counter
            pending: list[NewTranscript] = []
            pending_last_add_ts = 0.0
            last_sent_ts = 0.0
            kimi_calls = 0
            backoff_until_ts = 0.0
            rate_limit_backoff_s = 0.0
            logged_rate_limit = False

            buffer_s = max(0.0, cfg.kimi.buffer_ms / 1000.0)
            throttle_s = max(0.0, cfg.kimi.throttle_ms / 1000.0)
            min_chars = max(0, int(cfg.kimi.min_trigger_chars))
            rl_step_s = max(0.0, float(getattr(cfg.kimi, "rate_limit_backoff_step_ms", 0)) / 1000.0)
            rl_max_s = max(0.0, float(getattr(cfg.kimi, "rate_limit_backoff_max_ms", 0)) / 1000.0)
            if rl_step_s <= 0:
                rl_step_s = max(10.0, throttle_s)
            if rl_max_s <= 0:
                rl_max_s = 120.0

            def classify_kimi_output(output: str) -> str | None:
                t = (output or "").strip()
                if not t:
                    return "empty_output"
                low = t.lower()
                if "rate_limit" in low or "rate limit" in low:
                    return "rate_limited"
                m = re.search(r"error\\s*code\\s*:\\s*(\\d+)", t, flags=re.IGNORECASE)
                if m:
                    code = m.group(1)
                    if code == "429":
                        return "rate_limited"
                    return f"error_code_{code}"
                return None

            def maybe_flush() -> None:
                nonlocal pending, pending_last_add_ts, last_sent_ts, id_prefix, id_counter, kimi_calls
                nonlocal backoff_until_ts, rate_limit_backoff_s, logged_rate_limit
                if not pending:
                    return
                now_ts = time.time()
                if backoff_until_ts and now_ts < backoff_until_ts:
                    return
                if buffer_s > 0 and (now_ts - pending_last_add_ts) < buffer_s:
                    return
                if throttle_s > 0 and (now_ts - last_sent_ts) < throttle_s:
                    return

                raw_texts: list[str] = []
                prompt_lines: list[str] = []
                speakers: list[str] = []
                for p in pending:
                    t = p.block.text.strip()
                    if not t:
                        continue
                    raw_texts.append(t)
                    spk = (p.block.meta.get("speaker") or "").strip()
                    if spk:
                        speakers.append(spk)
                        prompt_lines.append(f"{spk}: {t}")
                    else:
                        prompt_lines.append(t)
                if not raw_texts:
                    pending = []
                    return
                combined = "\n".join(raw_texts).strip()
                if min_chars > 0 and meaningful_char_count(combined) < min_chars:
                    pending = []
                    return
                combined_for_kimi = "\n".join(prompt_lines).strip()
                trigger_speakers = sorted({s for s in speakers if s})

                last_item = pending[-1]
                trigger = last_item.block
                summary_md = _read_context_summary(cfg)
                recent_n = int(cfg.kimi.context_last_n_utterances)
                if summary_md.strip():
                    recent_n = max(0, min(recent_n, int(cfg.kimi.context_recent_n_when_summary)))
                recent = last_item.recent_context[-recent_n:] if recent_n > 0 else []
                trigger_dt = _parse_transcript_time(trigger.time_local_str, tz) or datetime.now(tz)

                def _fmt_ctx(b: TranscriptBlock) -> str:
                    txt = b.text.strip()
                    if not txt:
                        return ""
                    spk = (b.meta.get("speaker") or "").strip()
                    if spk:
                        return f"[{b.time_local_str} {spk}] {txt}"
                    return f"[{b.time_local_str}] {txt}"

                recent_text = "\n\n".join([_fmt_ctx(b) for b in recent if b.text.strip()]).strip()
                if summary_md.strip():
                    recent_text = f"(context summary)\n{summary_md.strip()}\n\n(recent)\n{recent_text}".strip()

                prompt = (
                    prompt_template.replace("{{recent_transcripts}}", recent_text)
                    .replace("{{last_utterance}}", combined_for_kimi or combined)
                    .strip()
                )

                now = datetime.now(tz)
                prefix = now.strftime("%Y%m%d-%H%M%S")
                if prefix != id_prefix:
                    id_prefix = prefix
                    id_counter = 0
                id_counter += 1
                event_id = make_event_id(now, id_counter)

                last_sent_ts = time.time()
                kimi_calls += 1

                try:
                    run = kimi_runner.run_prompt(prompt)
                except Exception as e:
                    _save_kimi_raw(cfg, event_id, f"[runner_error] {e}\n\n{prompt}")
                    events_writer.append(
                        {
                            "type": "kimi_response",
                            "id": event_id,
                            "time": now_iso(now),
                            "trigger": {
                                "utterance_time": now_iso(trigger_dt),
                                "text": combined,
                                "speakers": trigger_speakers,
                            },
                            "summary": "Kimi: runner error",
                            "keywords": [],
                            "full_markdown": "```text\n" + str(e) + "\n```",
                            "search_links": [
                                {
                                    "label": "Google",
                                    "url": "https://www.google.com/search?q="
                                    + quote_plus(combined),
                                }
                            ],
                            "meta": {
                                "model": "kimi",
                                "latency_ms": 0,
                                "status": f"runner_error: {e}",
                                "buffered_count": len(pending),
                            },
                        }
                    )
                    emit_kimi_overlay("Kimi: runner error")
                    pending = []
                    return

                if run.status == "ok":
                    classified = classify_kimi_output(run.output_text)
                    if classified:
                        if classified == "rate_limited":
                            # linear backoff: +step each time, clamp to max
                            rate_limit_backoff_s = min(rl_max_s, rate_limit_backoff_s + rl_step_s)
                            backoff_until_ts = time.time() + rate_limit_backoff_s
                        if classified == "rate_limited" and logged_rate_limit:
                            emit_kimi_overlay(f"Kimi: rate_limited (backoff {int(rate_limit_backoff_s)}s)")
                            return
                        logged_rate_limit = classified == "rate_limited"
                        _save_kimi_raw(cfg, event_id, run.output_text)
                        msg = run.output_text.strip()
                        first = ""
                        for ln in msg.splitlines():
                            ln = ln.strip()
                            if ln:
                                first = ln
                                break
                        summary = first[:30] if first else f"Kimi: {classified}"
                        events_writer.append(
                            {
                                "type": "kimi_response",
                                "id": event_id,
                                "time": now_iso(now),
                                "trigger": {
                                    "utterance_time": now_iso(trigger_dt),
                                    "text": combined,
                                    "speakers": trigger_speakers,
                                },
                                "summary": summary,
                                "keywords": [],
                                "full_markdown": "```text\n" + msg + "\n```" if msg else "",
                                "search_links": [
                                    {
                                        "label": "Google",
                                        "url": "https://www.google.com/search?q="
                                        + quote_plus(combined),
                                    }
                                ],
                                "meta": {
                                    "model": "kimi",
                                    "latency_ms": run.latency_ms,
                                    "status": classified,
                                    "buffered_count": len(pending),
                                    "backoff_s": int(rate_limit_backoff_s) if classified == "rate_limited" else 0,
                                },
                            }
                        )
                        if classified == "rate_limited":
                            emit_kimi_overlay(f"Kimi: rate_limited (backoff {int(rate_limit_backoff_s)}s)")
                        else:
                            emit_kimi_overlay(f"Kimi: {classified}")
                        if classified != "rate_limited":
                            pending = []
                        return

                    try:
                        parsed = parse_kimi_output(run.output_text)
                        q = (parsed.queries[0] if parsed.queries else "") or " ".join(parsed.keywords)
                        if not q:
                            q = combined
                        google = "https://www.google.com/search?q=" + quote_plus(q)
                        follow = f"{web_url}?q=" + quote_plus(q)

                        event = {
                            "type": "kimi_response",
                            "id": event_id,
                            "time": now_iso(now),
                            "trigger": {
                                "utterance_time": now_iso(trigger_dt),
                                "text": combined,
                                "speakers": trigger_speakers,
                            },
                            "summary": parsed.summary,
                            "keywords": parsed.keywords,
                            "full_markdown": parsed.full_markdown,
                            "search_links": [
                                {"label": "Google", "url": google},
                                {"label": "Kimi follow-up", "url": follow},
                            ],
                            "meta": {
                                "model": "kimi",
                                "latency_ms": run.latency_ms,
                                "status": "ok",
                                "buffered_count": len(pending),
                            },
                        }
                        events_writer.append(event)
                        emit_kimi_overlay(parsed.summary)
                        _append_context_summary(cfg, trigger_dt, combined, parsed.summary, parsed.keywords)
                        rate_limit_backoff_s = 0.0
                        backoff_until_ts = 0.0
                        logged_rate_limit = False
                    except Exception as e:
                        _save_kimi_raw(cfg, event_id, run.output_text)
                        events_writer.append(
                            {
                                "type": "kimi_response",
                                "id": event_id,
                                "time": now_iso(now),
                                "trigger": {
                                    "utterance_time": now_iso(trigger_dt),
                                    "text": combined,
                                    "speakers": trigger_speakers,
                                },
                                "summary": (run.output_text.strip()[:30] or "Kimi: parse error"),
                                "keywords": [],
                                "full_markdown": "```text\n" + run.output_text.strip() + "\n```",
                                "search_links": [
                                    {
                                        "label": "Google",
                                        "url": "https://www.google.com/search?q="
                                        + quote_plus(combined),
                                    }
                                ],
                                "meta": {
                                    "model": "kimi",
                                    "latency_ms": run.latency_ms,
                                    "status": f"parse_error: {e}",
                                    "buffered_count": len(pending),
                                },
                            }
                        )
                        emit_kimi_overlay("Kimi: parse error")
                else:
                    _save_kimi_raw(cfg, event_id, run.output_text)
                    events_writer.append(
                        {
                            "type": "kimi_response",
                            "id": event_id,
                            "time": now_iso(now),
                            "trigger": {
                                "utterance_time": now_iso(trigger_dt),
                                "text": combined,
                                "speakers": trigger_speakers,
                            },
                            "summary": f"Kimi: {run.status}",
                            "keywords": [],
                            "full_markdown": "```text\n" + run.output_text.strip() + "\n```",
                            "search_links": [
                                {
                                    "label": "Google",
                                    "url": "https://www.google.com/search?q=" + quote_plus(combined),
                                }
                            ],
                            "meta": {
                                "model": "kimi",
                                "latency_ms": run.latency_ms,
                                "status": run.status,
                                "buffered_count": len(pending),
                            },
                        }
                    )
                    emit_kimi_overlay(f"Kimi: {run.status}")

                if cfg.kimi.context_compact_every_calls > 0 and (
                    kimi_calls % int(cfg.kimi.context_compact_every_calls) == 0
                ):
                    _compact_context_summary(cfg)

                pending = []

            while not stop_event.is_set():
                try:
                    item = watch_q.get(timeout=0.2)
                except queue.Empty:
                    maybe_flush()
                    continue

                pending.append(item)
                pending_last_add_ts = time.time()
                maybe_flush()

        kimi_thread = threading.Thread(target=kimi_worker, name="kimi", daemon=True)
        kimi_thread.start()

    # Overlay (tk) in main thread unless disabled
    overlay = None
    if args.no_ui or not cfg.ui.overlay.enabled:
        overlay_q.put("Listening… (no overlay)")
    else:
        overlay = OverlayWindow(
            cfg=OverlayConfigView(
                always_on_top=cfg.ui.overlay.always_on_top,
                width_px=cfg.ui.overlay.width_px,
                height_px=cfg.ui.overlay.height_px,
                position=cfg.ui.overlay.position,
                margin_px=cfg.ui.overlay.margin_px,
                marquee=cfg.ui.overlay.marquee,
                font_size=cfg.ui.overlay.font_size,
            ),
            url=web_url,
            update_queue=overlay_q,
        )

    def _sigint(_sig, _frame) -> None:
        stop_event.set()
        if server is not None:
            server.should_exit = True
        if overlay is not None:
            overlay.close()

    signal.signal(signal.SIGINT, _sigint)
    signal.signal(signal.SIGTERM, _sigint)

    if overlay is not None:
        overlay.run()
    else:
        try:
            while not stop_event.is_set():
                time.sleep(0.3)
        except KeyboardInterrupt:
            _sigint(None, None)

    stop_event.set()
    if server is not None:
        server.should_exit = True
    # Give background threads a moment to shut down cleanly.
    # On macOS, exiting while PortAudio is still tearing down can crash the process.
    try:
        listener_thread.join(timeout=2.0)
    except Exception:
        pass
    if watcher_thread is not None:
        try:
            watcher_thread.join(timeout=1.0)
        except Exception:
            pass
    if kimi_thread is not None:
        try:
            kimi_thread.join(timeout=1.0)
        except Exception:
            pass
    if server_thread is not None:
        try:
            server_thread.join(timeout=1.0)
        except Exception:
            pass
    return 0


def _save_kimi_raw(cfg: AppConfig, event_id: str, text: str) -> None:
    out = Path(cfg.storage.kimi_raw_dir) / f"{event_id}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_text(out, text)


def _read_context_summary(cfg: AppConfig) -> str:
    p = Path(cfg.kimi.context_summary_path)
    if not p.exists():
        return ""
    try:
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return ""
    max_lines = max(0, int(cfg.kimi.context_summary_max_lines))
    if max_lines <= 0:
        return ""
    lines = [ln.rstrip() for ln in lines if ln.strip()]
    lines = lines[-max_lines:]
    return "\n".join(lines).strip()


def _append_context_summary(
    cfg: AppConfig,
    trigger_dt: datetime,
    utterance: str,
    summary: str,
    keywords: list[str],
) -> None:
    p = Path(cfg.kimi.context_summary_path)
    max_lines = max(0, int(cfg.kimi.context_summary_max_lines))
    if max_lines <= 0:
        return

    ts = trigger_dt.strftime("%Y-%m-%d %H:%M:%S")
    kw = ", ".join([k for k in (keywords or []) if k.strip()][:6])
    u = " ".join((utterance or "").split())
    line = f"- [{ts}] {summary}"
    if kw:
        line += f" (kw: {kw})"
    if u:
        line += f" | {u}"

    max_chars = max(0, int(cfg.kimi.context_summary_line_chars))
    if max_chars > 0 and len(line) > max_chars:
        line = line[: max_chars - 1].rstrip() + "…"

    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")
        f.flush()

    _compact_context_summary(cfg)


def _compact_context_summary(cfg: AppConfig) -> None:
    p = Path(cfg.kimi.context_summary_path)
    if not p.exists():
        return
    max_lines = max(0, int(cfg.kimi.context_summary_max_lines))
    if max_lines <= 0:
        return
    max_chars = max(0, int(cfg.kimi.context_summary_line_chars))
    try:
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return
    lines = [ln.rstrip() for ln in lines if ln.strip()]
    if max_chars > 0:
        out_lines = []
        for ln in lines:
            if len(ln) > max_chars:
                out_lines.append(ln[: max_chars - 1].rstrip() + "…")
            else:
                out_lines.append(ln)
        lines = out_lines
    lines = lines[-max_lines:]
    try:
        p.write_text("\n".join(lines).rstrip() + ("\n" if lines else ""), encoding="utf-8")
    except Exception:
        return


def _parse_transcript_time(s: str, tz: ZoneInfo) -> datetime | None:
    try:
        dt = datetime.strptime(s.strip(), "%Y-%m-%d %H:%M:%S")
        return dt.replace(tzinfo=tz)
    except Exception:
        return None
