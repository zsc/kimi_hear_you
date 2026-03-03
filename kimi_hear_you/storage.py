from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .utils import append_jsonl


class EventsWriter:
    def __init__(self, events_path: str | Path) -> None:
        self.path = Path(events_path)

    def append(self, obj: Any) -> None:
        append_jsonl(self.path, obj)


def make_event_id(dt: datetime, counter: int) -> str:
    return f"{dt.strftime('%Y%m%d-%H%M%S')}-{counter:03d}"

