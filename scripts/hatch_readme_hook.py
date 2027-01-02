"""Hatchling metadata hook that rewrites README.md for PyPI."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

try:
    from hatchling.metadata.plugin.interface import (
        MetadataHookInterface as _BaseMetadataHook,
    )
except ImportError:  # hatchling lives in the build backend environment, not .venv
    _BaseMetadataHook = object

_ALERT_LABELS = {
    "NOTE": "Note",
    "TIP": "Tip",
    "IMPORTANT": "Important",
    "WARNING": "Warning",
    "CAUTION": "Caution",
}
_EXTERNAL_PREFIXES = ("http://", "https://", "mailto:", "//")
_FENCE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")
_ALERT_RE = re.compile(r"^([ ]{0,3}>[ ]?)\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\][ \t]*$")
_BLOCKQUOTE_TEXT_RE = re.compile(r"^[ ]{0,3}>[ ]?(.*)$")
_REF_DEF_RE = re.compile(r"^([ ]{0,3}\[[^\]]+\]:[ \t]*)(<[^>]+>|\S+)(.*)$")


def _rewrite_target(target: str, *, repo_url: str, ref: str, root: Path) -> str:
    stripped = target.strip()
    if not stripped or stripped.startswith("#"):
        return target
    if stripped.lower().startswith(_EXTERNAL_PREFIXES):
        return target

    path_part, hash_sep, frag = stripped.partition("#")
    fragment = f"{hash_sep}{frag}"

    norm = path_part
    while norm.startswith("./"):
        norm = norm[2:]

    is_dir_hint = norm.endswith("/")
    norm_no_slash = norm.rstrip("/")
    candidate = root / norm_no_slash
    if not candidate.exists():
        raise ValueError(f"Relative README link target does not exist: {target!r}")

    kind = "tree" if (is_dir_hint or candidate.is_dir()) else "blob"
    base_url = repo_url.rstrip("/")
    if not norm_no_slash:
        return f"{base_url}/{kind}/{ref}{fragment}"
    if kind == "tree" and is_dir_hint:
        return f"{base_url}/{kind}/{ref}/{norm_no_slash}/{fragment}"
    return f"{base_url}/{kind}/{ref}/{norm_no_slash}{fragment}"


def _find_closing_backticks(text: str, start: int, tick_count: int) -> int:
    i = start
    length = len(text)
    while i < length:
        if text[i] == "`":
            run_end = i
            while run_end < length and text[run_end] == "`":
                run_end += 1
            if run_end - i == tick_count:
                return run_end
            i = run_end
        else:
            i += 1
    return -1


def _find_closing_paren(text: str, start: int) -> int:
    depth = 1
    i = start
    length = len(text)
    while i < length:
        ch = text[i]
        if ch == "\\" and i + 1 < length:
            i += 2
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _rewrite_link_dest(raw_dest: str, *, repo_url: str, ref: str, root: Path) -> str:
    leading_ws_len = len(raw_dest) - len(raw_dest.lstrip())
    leading_ws = raw_dest[:leading_ws_len]
    rest = raw_dest[leading_ws_len:]
    if not rest:
        return raw_dest

    if rest.startswith("<"):
        close_idx = rest.find(">")
        if close_idx == -1:
            return raw_dest
        target = rest[1:close_idx]
        tail = rest[close_idx + 1 :]
        rewritten = _rewrite_target(target, repo_url=repo_url, ref=ref, root=root)
        return f"{leading_ws}<{rewritten}>{tail}"

    split_match = re.match(r"(\S+)(.*)", rest, flags=re.DOTALL)
    if split_match is None:
        return raw_dest
    target, tail = split_match.group(1), split_match.group(2)
    rewritten = _rewrite_target(target, repo_url=repo_url, ref=ref, root=root)
    return f"{leading_ws}{rewritten}{tail}"


def _rewrite_inline_links(line: str, *, repo_url: str, ref: str, root: Path) -> str:
    out: list[str] = []
    i = 0
    length = len(line)
    while i < length:
        ch = line[i]
        if ch == "`":
            run_end = i
            while run_end < length and line[run_end] == "`":
                run_end += 1
            tick_count = run_end - i
            close_end = _find_closing_backticks(line, run_end, tick_count)
            if close_end != -1:
                out.append(line[i:close_end])
                i = close_end
            else:
                out.append(line[i:run_end])
                i = run_end
            continue

        if ch == "]" and i + 1 < length and line[i + 1] == "(":
            close_paren = _find_closing_paren(line, i + 2)
            if close_paren != -1:
                inner = line[i + 2 : close_paren]
                rewritten = _rewrite_link_dest(inner, repo_url=repo_url, ref=ref, root=root)
                out.append("](")
                out.append(rewritten)
                out.append(")")
                i = close_paren + 1
                continue

        out.append(ch)
        i += 1
    return "".join(out)


def _rewrite_line(line: str, *, repo_url: str, ref: str, root: Path) -> str:
    ref_match = _REF_DEF_RE.match(line)
    if ref_match is not None:
        prefix, target, tail = ref_match.groups()
        if target.startswith("<") and target.endswith(">"):
            rewritten = _rewrite_target(target[1:-1], repo_url=repo_url, ref=ref, root=root)
            return f"{prefix}<{rewritten}>{tail}"
        rewritten = _rewrite_target(target, repo_url=repo_url, ref=ref, root=root)
        return f"{prefix}{rewritten}{tail}"

    return _rewrite_inline_links(line, repo_url=repo_url, ref=ref, root=root)


def rewrite_readme_for_pypi(text: str, *, repo_url: str, ref: str, root: Path) -> str:
    """Rewrite relative links and GitHub alert blockquotes for PyPI rendering."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    i = 0

    while i < len(lines):
        raw_line = lines[i]
        if raw_line.endswith("\r\n"):
            content, ending = raw_line[:-2], "\r\n"
        elif raw_line.endswith("\n"):
            content, ending = raw_line[:-1], "\n"
        else:
            content, ending = raw_line, ""

        fence_match = _FENCE_RE.match(content)
        if fence_match is not None:
            marker = fence_match.group(1)
            if fence_char is None:
                fence_char = marker[0]
                fence_len = len(marker)
            elif (
                marker[0] == fence_char
                and len(marker) >= fence_len
                and not content[fence_match.end() :].strip()
            ):
                fence_char = None
                fence_len = 0
            out.append(raw_line)
            i += 1
            continue

        if fence_char is not None:
            out.append(raw_line)
            i += 1
            continue

        alert_match = _ALERT_RE.match(content)
        if alert_match is not None:
            prefix, kind = alert_match.groups()
            label = _ALERT_LABELS[kind]
            if i + 1 < len(lines):
                next_raw = lines[i + 1]
                if next_raw.endswith("\r\n"):
                    next_content, next_ending = next_raw[:-2], "\r\n"
                elif next_raw.endswith("\n"):
                    next_content, next_ending = next_raw[:-1], "\n"
                else:
                    next_content, next_ending = next_raw, ""
                bq_match = _BLOCKQUOTE_TEXT_RE.match(next_content)
                if bq_match is not None and bq_match.group(1).strip():
                    merged = f"{prefix}**{label}:** {bq_match.group(1)}"
                    out.append(
                        _rewrite_line(merged, repo_url=repo_url, ref=ref, root=root) + next_ending
                    )
                    i += 2
                    continue
            out.append(f"{prefix}**{label}:**{ending}")
            i += 1
            continue

        out.append(_rewrite_line(content, repo_url=repo_url, ref=ref, root=root) + ending)
        i += 1

    return "".join(out)


class ReadmeMetadataHook(_BaseMetadataHook):
    """Populate dynamic ``readme`` metadata rewritten for PyPI."""

    def update(self, metadata: dict[str, Any]) -> None:
        root = Path(self.root)  # type: ignore[attr-defined]
        raw = (root / "README.md").read_text(encoding="utf-8")
        version = metadata["version"]
        repo_url = metadata["urls"]["Repository"].rstrip("/")
        ref = f"v{version}"
        metadata["readme"] = {
            "content-type": "text/markdown",
            "text": rewrite_readme_for_pypi(raw, repo_url=repo_url, ref=ref, root=root),
        }
