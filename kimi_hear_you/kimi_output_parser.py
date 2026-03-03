from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ParsedKimiOutput:
    summary: str
    keywords: list[str]
    queries: list[str]
    full_markdown: str


def parse_kimi_output(text: str) -> ParsedKimiOutput:
    lines = [l.rstrip("\n") for l in text.splitlines()]
    summary = ""
    keywords: list[str] = []
    queries: list[str] = []
    answer_lines: list[str] = []
    has_answer = False

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("SUMMARY:"):
            summary = line.split("SUMMARY:", 1)[1].strip()
        elif line.startswith("KEYWORDS:"):
            raw = line.split("KEYWORDS:", 1)[1].strip()
            raw = raw.replace("，", ",")
            keywords = [k.strip() for k in raw.split(",") if k.strip()]
        elif line == "QUERIES:":
            i += 1
            while i < len(lines):
                l2 = lines[i].strip()
                if l2.startswith("ANSWER:"):
                    i -= 1
                    break
                if l2.startswith("-"):
                    q = l2[1:].strip()
                    if q:
                        queries.append(q)
                i += 1
        elif line.startswith("ANSWER:"):
            i += 1
            answer_lines = lines[i:]
            has_answer = True
            break
        i += 1

    if not has_answer and not answer_lines:
        # Kimi sometimes outputs unstructured text (errors, etc).
        # Fallback: treat the whole output as the answer.
        answer_lines = lines

    full = _extract_markdown_block("\n".join(answer_lines).strip())
    if not full:
        full = "\n".join(answer_lines).strip()

    if not summary:
        # fallback: first sentence / first line
        fallback = ""
        for ln in full.strip().splitlines():
            ln = ln.strip()
            if ln:
                fallback = ln
                break
        summary = fallback[:30] if fallback else "（无摘要）"

    return ParsedKimiOutput(
        summary=summary.strip(),
        keywords=keywords,
        queries=queries,
        full_markdown=full.strip(),
    )


def _extract_markdown_block(s: str) -> str:
    if "```" not in s:
        return ""
    parts = s.split("```")
    if len(parts) < 3:
        return ""
    # parts[1] might start with language tag (markdown)
    code = parts[1]
    code_lines = code.splitlines()
    if code_lines and code_lines[0].strip().lower() in ("markdown", "md"):
        code_lines = code_lines[1:]
    return "\n".join(code_lines).strip("\n")
