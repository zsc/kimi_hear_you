from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from typing import Deque, Optional

from .config import AppConfig
from .asr_text_filter import load_blacklist_regexes, should_drop_asr_text
from .transcript_parser import (
    IncrementalTranscriptParser,
    TranscriptBlock,
    parse_transcript_blocks,
    read_last_n_blocks,
)


@dataclass
class NewTranscript:
    block: TranscriptBlock
    recent_context: list[TranscriptBlock]


class TranscriptFileWatcher:
    def __init__(
        self,
        cfg: AppConfig,
        *,
        transcript_path: str | Path,
        out_queue: Queue[NewTranscript],
        stop_event=None,
    ) -> None:
        self.cfg = cfg
        self.path = Path(transcript_path)
        self.out_queue = out_queue
        self.stop_event = stop_event

        self.parser = IncrementalTranscriptParser()
        self.offset = 0
        self.last_change = 0.0

        self._blacklist_path = Path(cfg.filters.blacklist_regex_path)
        self._blacklist_mtime = (
            self._blacklist_path.stat().st_mtime if self._blacklist_path.exists() else 0.0
        )
        self._blacklist = load_blacklist_regexes(self._blacklist_path)

        n = cfg.kimi.context_last_n_utterances
        seed = read_last_n_blocks(self.path, n)
        seed = [b for b in seed if not self._should_skip_block(b)]
        self.recent: Deque[TranscriptBlock] = deque(seed, maxlen=max(1, n))

    def start_at_end(self) -> None:
        if self.path.exists():
            self.offset = self.path.stat().st_size
        else:
            self.offset = 0

    def run_forever(self) -> None:
        poll_s = max(0.05, self.cfg.app.poll_interval_ms / 1000.0)
        debounce_s = max(0.05, self.cfg.kimi.debounce_ms / 1000.0)

        pending_blocks: list[TranscriptBlock] = []

        while not (self.stop_event and self.stop_event.is_set()):
            self._maybe_reload_blacklist()
            changed = self._poll_once(pending_blocks)
            now = time.time()
            if changed:
                self.last_change = now

            if pending_blocks and (now - self.last_change) >= debounce_s:
                for block in pending_blocks:
                    if self._should_skip_block(block):
                        continue
                    self.recent.append(block)
                    ctx = list(self.recent)
                    self.out_queue.put(NewTranscript(block=block, recent_context=ctx))
                pending_blocks.clear()

            time.sleep(poll_s)

    def _maybe_reload_blacklist(self) -> None:
        try:
            mtime = self._blacklist_path.stat().st_mtime
        except FileNotFoundError:
            if self._blacklist_mtime != 0.0:
                self._blacklist_mtime = 0.0
                self._blacklist = []
            return

        if mtime != self._blacklist_mtime:
            self._blacklist_mtime = mtime
            self._blacklist = load_blacklist_regexes(self._blacklist_path)

    def _should_skip_block(self, block: TranscriptBlock) -> bool:
        kimi = (block.meta.get("kimi") or "").strip().lower()
        if kimi in ("skip", "drop", "filtered", "no"):
            return True
        return should_drop_asr_text(block.text, cfg=self.cfg.filters, blacklist=self._blacklist).drop

    def _poll_once(self, pending_blocks: list[TranscriptBlock]) -> bool:
        if not self.path.exists():
            return False

        size = self.path.stat().st_size
        if size <= self.offset:
            return False

        with open(self.path, "rb") as f:
            f.seek(self.offset)
            chunk_b = f.read()
            self.offset = f.tell()

        chunk = chunk_b.decode("utf-8", errors="ignore")
        raw_blocks = self.parser.feed(chunk)
        for raw in raw_blocks:
            blocks = parse_transcript_blocks(raw)
            pending_blocks.extend(blocks)
        return bool(raw_blocks)
