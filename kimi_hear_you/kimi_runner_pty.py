from __future__ import annotations

import os
import pty
import select
import shlex
import signal
import subprocess
import time
from dataclasses import dataclass
from typing import Sequence

from .utils import strip_ansi


@dataclass
class KimiRunResult:
    status: str  # ok | timeout | error
    exit_code: int | None
    latency_ms: int
    output_text: str
    error_text: str | None = None


class KimiRunnerPTY:
    def __init__(self, *, command: str, timeout_ms: int) -> None:
        self.command = command
        self.timeout_ms = int(timeout_ms)

    def run_prompt(self, prompt: str) -> KimiRunResult:
        start = time.time()
        argv = shlex.split(self.command) + ["--quiet", "-p", prompt]

        env = os.environ.copy()
        env["no_proxy"] = "*"
        env["NO_PROXY"] = "*"

        master_fd, slave_fd = pty.openpty()
        try:
            proc = subprocess.Popen(
                argv,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                close_fds=True,
                start_new_session=True,
                text=False,
                env=env,
            )
        finally:
            os.close(slave_fd)

        out = bytearray()
        deadline = start + self.timeout_ms / 1000.0

        try:
            while True:
                if time.time() >= deadline:
                    _terminate_process(proc)
                    latency_ms = int((time.time() - start) * 1000)
                    return KimiRunResult(
                        status="timeout",
                        exit_code=None,
                        latency_ms=latency_ms,
                        output_text=strip_ansi(out.decode("utf-8", errors="ignore")).strip(),
                        error_text="timeout",
                    )

                r, _, _ = select.select([master_fd], [], [], 0.1)
                if master_fd in r:
                    try:
                        chunk = os.read(master_fd, 4096)
                    except OSError:
                        chunk = b""
                    if chunk:
                        out += chunk

                if proc.poll() is not None:
                    # drain
                    for _ in range(50):
                        r, _, _ = select.select([master_fd], [], [], 0)
                        if master_fd not in r:
                            break
                        try:
                            chunk = os.read(master_fd, 4096)
                        except OSError:
                            break
                        if not chunk:
                            break
                        out += chunk
                    break

            latency_ms = int((time.time() - start) * 1000)
            text = strip_ansi(out.decode("utf-8", errors="ignore")).strip()
            if proc.returncode == 0:
                return KimiRunResult(
                    status="ok",
                    exit_code=proc.returncode,
                    latency_ms=latency_ms,
                    output_text=text,
                )
            return KimiRunResult(
                status="error",
                exit_code=proc.returncode,
                latency_ms=latency_ms,
                output_text=text,
                error_text=f"exit={proc.returncode}",
            )
        finally:
            try:
                os.close(master_fd)
            except OSError:
                pass


def _terminate_process(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=2)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
