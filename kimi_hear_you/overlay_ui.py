from __future__ import annotations

import queue
import tkinter as tk
import webbrowser
from dataclasses import dataclass


@dataclass
class OverlayConfigView:
    always_on_top: bool
    width_px: int
    height_px: int
    position: str
    margin_px: int
    marquee: bool
    font_size: int


class OverlayWindow:
    def __init__(self, *, cfg: OverlayConfigView, url: str, update_queue: "queue.Queue[str]") -> None:
        self.cfg = cfg
        self.url = url
        self.update_queue = update_queue

        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", bool(cfg.always_on_top))
        self.root.configure(bg="#111111")

        self.label = tk.Label(
            self.root,
            text="Listening…",
            fg="#f5f5f5",
            bg="#111111",
            font=("Helvetica", int(cfg.font_size)),
            justify="left",
            anchor="w",
            wraplength=cfg.width_px - 16,
        )
        self.label.pack(fill="both", expand=True, padx=10, pady=10)

        self.root.bind("<Button-1>", self._on_click)
        self.root.bind("<Escape>", lambda e: self.root.destroy())

        self._marquee_text = ""
        self._marquee_i = 0

        self._place()
        self.root.after(120, self._poll_updates)
        self.root.after(180, self._tick_marquee)

    def _place(self) -> None:
        w, h = int(self.cfg.width_px), int(self.cfg.height_px)
        m = int(self.cfg.margin_px)
        sw = self.root.winfo_screenwidth()
        x = m
        y = m
        if self.cfg.position == "top_right":
            x = max(m, sw - w - m)
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    def _on_click(self, _evt=None) -> None:
        webbrowser.open(self.url)

    def _poll_updates(self) -> None:
        updated = False
        try:
            while True:
                msg = self.update_queue.get_nowait()
                self._set_text(msg)
                updated = True
        except queue.Empty:
            pass
        if updated:
            self._place()
        self.root.after(120, self._poll_updates)

    def _set_text(self, s: str) -> None:
        s = (s or "").strip()
        low = s.lower()
        if low.startswith("asr:"):
            s = s[4:].strip()
        if not s:
            s = "（空）"
        self.label.configure(text=s)
        self._marquee_text = s
        self._marquee_i = 0

    def _tick_marquee(self) -> None:
        if self.cfg.marquee and self._marquee_text and len(self._marquee_text) > 30:
            pad = "   "
            t = self._marquee_text + pad
            self._marquee_i = (self._marquee_i + 1) % len(t)
            shown = (t[self._marquee_i :] + t[: self._marquee_i]).strip()
            self.label.configure(text=shown)
        self.root.after(220, self._tick_marquee)

    def run(self) -> None:
        self.root.mainloop()

    def close(self) -> None:
        try:
            self.root.destroy()
        except Exception:
            pass
