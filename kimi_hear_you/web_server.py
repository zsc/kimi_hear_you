from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from .asr_text_filter import load_blacklist_regexes, should_drop_asr_text
from .config import FilterConfig

from datetime import datetime


def _iso_dt(s: Any) -> datetime | None:
    if not isinstance(s, str) or not s:
        return None
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None


def create_app(*, events_path: str | Path, web_port: int, filters_cfg: FilterConfig | None = None) -> FastAPI:
    p = Path(events_path)
    app = FastAPI()
    filters = filters_cfg or FilterConfig()

    blacklist_path = Path(filters.blacklist_regex_path)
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

    @app.get("/", response_class=HTMLResponse)
    def index(q: str | None = None) -> str:
        safe_q = (q or "").replace('"', "&quot;")
        return f"""<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Always-Listening Kimi</title>
    <style>
      body {{ font-family: -apple-system, system-ui, sans-serif; margin: 16px; }}
      h2 {{ font-size: 16px; margin: 16px 0 8px; }}
      .card {{ border: 1px solid #ddd; border-radius: 12px; padding: 12px; margin: 12px 0; }}
      .time {{ color: #666; font-size: 12px; }}
      .summary {{ font-size: 18px; font-weight: 600; margin: 6px 0; }}
      .trigger {{ white-space: pre-wrap; background: #fafafa; padding: 8px; border-radius: 8px; }}
      .answer {{ white-space: pre-wrap; background: #0b1020; color: #e8e8e8; padding: 10px; border-radius: 10px; overflow-x: auto; }}
      .filtered {{ opacity: 0.55; }}
      .tag {{ display: inline-block; font-size: 11px; color: #555; background: #f0f0f0; padding: 2px 6px; border-radius: 999px; margin-left: 8px; }}
      a {{ color: #0b66ff; text-decoration: none; }}
      a:hover {{ text-decoration: underline; }}
      .links a {{ margin-right: 10px; }}
      .top {{ display: flex; gap: 8px; align-items: center; }}
      input {{ padding: 8px; border-radius: 8px; border: 1px solid #ddd; flex: 1; }}
      button {{ padding: 8px 10px; border-radius: 8px; border: 1px solid #ddd; background: #fff; cursor: pointer; }}
      label {{ font-size: 12px; color: #333; user-select: none; }}
    </style>
  </head>
  <body>
    <div class="top">
      <input id="q" placeholder="Search keywords..." value="{safe_q}" />
      <button onclick="goSearch()">Search</button>
      <label><input id="showFiltered" type="checkbox" /> Show filtered</label>
    </div>
    <h2>ASR</h2>
    <div id="asr"></div>
    <h2>Kimi</h2>
    <div id="events"></div>
    <script>
      const WEB_PORT = {web_port};
      function esc(s) {{
        return (s ?? "").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
      }}
      function goSearch() {{
        const q = document.getElementById("q").value || "";
        window.location.href = "/search?q=" + encodeURIComponent(q);
      }}
      const SF_KEY = "kimi_hear_you_show_filtered";
      const cb = document.getElementById("showFiltered");
      cb.checked = (localStorage.getItem(SF_KEY) === "1");
      cb.addEventListener("change", () => {{
        localStorage.setItem(SF_KEY, cb.checked ? "1" : "0");
        tick();
      }});
      async function tick() {{
        const includeDropped = document.getElementById("showFiltered").checked ? 1 : 0;
        const [asrResp, kimiResp] = await Promise.all([
          fetch("/api/asr?limit=60&include_dropped=" + includeDropped, {{ cache: "no-store" }}),
          fetch("/api/events?limit=30", {{ cache: "no-store" }})
        ]);
        const asr = await asrResp.json();
        const data = await kimiResp.json();

        const asrRoot = document.getElementById("asr");
        asrRoot.innerHTML = asr.map(e => {{
          const t = e.utterance_time || e.time || "";
          const filtered = !!(e.meta && e.meta.filtered);
          const spk = (e.meta && e.meta.speaker) ? ("" + e.meta.speaker) : "";
          const reason = (e.meta && e.meta.filter_reason) ? ("filtered: " + e.meta.filter_reason) : "";
          return `
            <div class="card ${{filtered ? "filtered" : ""}}">
              <div class="time">${{esc(t)}}${{spk ? `<span class="tag">${{esc(spk)}}</span>` : ""}}${{reason ? `<span class="tag">${{esc(reason)}}</span>` : ""}}</div>
              <div class="trigger">${{esc(e.text || "")}}</div>
            </div>
          `;
        }}).join("");

        const root = document.getElementById("events");
        root.innerHTML = data.map(e => {{
          const links = (e.search_links || []).map(l => `<a href="${{esc(l.url)}}" target="_blank">${{esc(l.label)}}</a>`).join("");
          const trigger = e.trigger?.text ?? "";
          const spks = (e.trigger?.speakers && e.trigger.speakers.length) ? e.trigger.speakers.join(", ") : "";
          const answer = e.full_markdown ?? "";
          return `
            <div class="card" id="${{esc(e.id)}}">
              <div class="time">${{esc(e.time)}}${{spks ? `<span class="tag">${{esc(spks)}}</span>` : ""}}</div>
              <div class="summary">${{esc(e.summary)}}</div>
              <div class="trigger">${{esc(trigger)}}</div>
              <div class="links">${{links}}</div>
              <div class="answer">${{esc(answer)}}</div>
            </div>
          `;
        }}).join("");
      }}
      tick();
      setInterval(tick, 1200);
    </script>
  </body>
</html>"""

    @app.get("/api/events", response_class=JSONResponse)
    def api_events(limit: int = Query(default=30, ge=1, le=200)) -> Any:
        return read_last_events(p, limit)

    @app.get("/api/asr", response_class=JSONResponse)
    def api_asr(
        limit: int = Query(default=60, ge=1, le=400),
        include_dropped: int = Query(default=0, ge=0, le=1),
    ) -> Any:
        maybe_reload_blacklist()
        return read_last_asr_events(
            p, limit, include_dropped=bool(include_dropped), filters_cfg=filters, blacklist=blacklist
        )

    @app.get("/search")
    def search(q: str = Query(default="")) -> RedirectResponse:
        url = "https://www.google.com/search?q=" + quote_plus(q)
        return RedirectResponse(url=url)

    return app


def read_last_events(path: Path, limit: int) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    # events.jsonl mixes ASR + Kimi. When ASR is noisy, a naive "tail N lines"
    # can easily miss recent kimi_response entries. Scan backwards until we
    # collected enough Kimi events (or hit a safety limit).
    for ln in _iter_lines_reverse(path, max_bytes=max(2_000_000, limit * 200_000)):
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        if obj.get("type") != "kimi_response":
            continue
        out.append(obj)
        if len(out) >= (limit * 3):
            break

    def k(e: dict[str, Any]) -> tuple[datetime, str]:
        trig = e.get("trigger") or {}
        if isinstance(trig, dict):
            dt = _iso_dt(trig.get("utterance_time"))
        else:
            dt = None
        if dt is None:
            dt = _iso_dt(e.get("time")) or datetime.min
        return (dt, str(e.get("id") or ""))

    out.sort(key=k, reverse=True)  # newest first
    return out[:limit]


def read_last_asr_events(
    path: Path,
    limit: int,
    *,
    include_dropped: bool,
    filters_cfg: FilterConfig | None,
    blacklist: list[Any] | None,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = _tail_lines(path, max(limit * 40, limit))
    out: list[dict[str, Any]] = []
    for ln in reversed(lines):
        try:
            obj = json.loads(ln)
            if obj.get("type") != "asr_transcript":
                continue
            if not include_dropped:
                meta = obj.get("meta") or {}
                has_flag = isinstance(meta, dict) and ("filtered" in meta)
                if has_flag and meta.get("filtered"):
                    continue
                if (not has_flag) and filters_cfg is not None and blacklist is not None:
                    txt = (obj.get("text") or "").strip()
                    if should_drop_asr_text(txt, cfg=filters_cfg, blacklist=blacklist).drop:
                        continue
            out.append(obj)
        except Exception:
            continue

    def k(e: dict[str, Any]) -> tuple[datetime, int]:
        dt = _iso_dt(e.get("utterance_time")) or _iso_dt(e.get("time")) or datetime.min
        dur = e.get("duration_ms")
        try:
            dur_i = int(dur)
        except Exception:
            dur_i = 0
        return (dt, dur_i)

    out.sort(key=k, reverse=True)  # newest first
    return out[:limit]


def _tail_lines(path: Path, n: int) -> list[str]:
    with open(path, "rb") as f:
        f.seek(0, 2)
        end = f.tell()
        size = 0
        block = 4096
        data = bytearray()
        while end > 0 and data.count(b"\n") <= n:
            step = min(block, end)
            end -= step
            f.seek(end)
            data[:0] = f.read(step)
        text = data.decode("utf-8", errors="ignore")
        lines = [l for l in text.splitlines() if l.strip()]
        return lines[-n:]


def _iter_lines_reverse(path: Path, *, max_bytes: int) -> Any:
    with open(path, "rb") as f:
        f.seek(0, 2)
        pos = f.tell()
        if pos <= 0:
            return
        read_bytes = 0
        block = 4096
        buf = bytearray()
        while pos > 0 and read_bytes < max_bytes:
            step = min(block, pos)
            pos -= step
            f.seek(pos)
            chunk = f.read(step)
            read_bytes += step
            buf[:0] = chunk
            while True:
                i = buf.rfind(b"\n")
                if i < 0:
                    break
                line = bytes(buf[i + 1 :])
                del buf[i:]
                s = line.decode("utf-8", errors="ignore").strip()
                if s:
                    yield s
        if buf:
            s = buf.decode("utf-8", errors="ignore").strip()
            if s:
                yield s
