"""Scope normalization, SQL scope matching, and bounded workspace stack detection."""

from __future__ import annotations

import json
import os
import re
import tomllib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .db import sql_in_list, sql_literal

STACK_SCOPE_PREFIX = "stack:"
STACK_SCOPE_WILDCARD = "stack:*"

_STACK_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_QUOTED_REQ_RE = re.compile(
    r"""['"]([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?(?:\s*(?:==|>=|<=|!=|~=|>|<|;).*)?['"]"""
)
_PEP503_SEP_RE = re.compile(r"[-_.]+")
_JS_QUOTED_KEY_RE = re.compile(r'"([@A-Za-z0-9_./-]+)"\s*:')
_JS_PACKAGE_MANAGER_RE = re.compile(r'"packageManager"\s*:\s*"([^"]+)"')

_MAX_MANIFEST_BYTES = 16 * 1024
_MAX_SCAN_ENTRIES = 64
_MAX_WALK_UP = 3

_PYTHON_MANIFESTS: tuple[str, ...] = (
    "pyproject.toml",
    "requirements.txt",
    "setup.py",
    "setup.cfg",
    "Pipfile",
    "uv.lock",
    ".python-version",
)
_BUN_MANIFESTS: tuple[str, ...] = ("bun.lock", "bun.lockb", "bunfig.toml")
_DOCKER_MANIFESTS: tuple[str, ...] = ("Dockerfile", "compose.yml", "docker-compose.yml")
_ALL_MANIFEST_NAMES: tuple[str, ...] = (
    *_PYTHON_MANIFESTS,
    "tsconfig.json",
    "package.json",
    *_BUN_MANIFESTS,
    "Cargo.toml",
    "go.mod",
    *_DOCKER_MANIFESTS,
)
_ALL_MANIFEST_SET: frozenset[str] = frozenset(_ALL_MANIFEST_NAMES)

_PYTHON_DEP_STACKS: dict[str, tuple[str, ...]] = {
    "marimo": ("stack:marimo", "stack:data-science"),
    "torch": ("stack:pytorch", "stack:ml"),
    "pytorch": ("stack:pytorch", "stack:ml"),
    "jax": ("stack:ml",),
    "tensorflow": ("stack:ml",),
    "transformers": ("stack:ml",),
    "scikit-learn": ("stack:ml",),
    "sklearn": ("stack:ml",),
    "pandas": ("stack:data-science",),
    "polars": ("stack:data-science",),
    "numpy": ("stack:data-science",),
    "scipy": ("stack:data-science",),
    "jupyter": ("stack:data-science",),
    "matplotlib": ("stack:data-science",),
    "seaborn": ("stack:data-science",),
    "duckdb": ("stack:duckdb",),
}

_JS_DEP_STACKS: dict[str, tuple[str, ...]] = {
    "typescript": ("stack:typescript",),
    "bun-types": ("stack:bun",),
    "@types/bun": ("stack:bun",),
    "react": ("stack:react", "stack:frontend"),
    "react-dom": ("stack:react", "stack:frontend"),
    "next": ("stack:nextjs", "stack:react", "stack:frontend"),
    "vue": ("stack:frontend",),
    "svelte": ("stack:frontend",),
    "astro": ("stack:frontend",),
    "solid-js": ("stack:frontend",),
    "vite": ("stack:frontend",),
    "tailwindcss": ("stack:frontend",),
    "duckdb": ("stack:duckdb",),
    "duckdb-async": ("stack:duckdb",),
    "@duckdb/duckdb-wasm": ("stack:duckdb",),
    "@duckdb/node-api": ("stack:duckdb",),
}

_EXT_FALLBACK_STACKS: dict[str, str] = {
    ".py": "stack:python",
    ".ts": "stack:typescript",
    ".tsx": "stack:typescript",
    ".rs": "stack:rust",
    ".go": "stack:go",
}

_JUPYTER_STACKS: tuple[str, ...] = ("stack:jupyter", "stack:data-science", "stack:python")


@dataclass(frozen=True)
class _DirScan:
    manifests: frozenset[str]
    suffixes: frozenset[str]
    has_git: bool
    truncated: bool


def is_stack_scope(scope: str) -> bool:
    """Return True when `scope` is a concrete `stack:<name>` scope (excluding `stack:*`)."""
    return (
        scope.startswith(STACK_SCOPE_PREFIX)
        and len(scope) > len(STACK_SCOPE_PREFIX)
        and scope != STACK_SCOPE_WILDCARD
    )


def normalize_stack_scope(raw: str) -> str:
    """Normalize `'python'` or `'stack:python'` to `'stack:python'`, validating the stack name."""
    cleaned = raw.strip().lower()
    if cleaned.startswith(STACK_SCOPE_PREFIX):
        name = cleaned[len(STACK_SCOPE_PREFIX) :].strip()
    else:
        name = cleaned
    if not name or not _STACK_NAME_RE.fullmatch(name):
        raise ValueError(
            f"invalid stack scope {raw!r}: expected 'stack:<name>' with [a-z0-9][a-z0-9._-]*"
        )
    return f"{STACK_SCOPE_PREFIX}{name}"


def normalize_scope(raw: str, *, allow_wildcard: bool = False) -> str:
    """Normalize a scope string: canonicalize `stack:<name>`, leave non-stack scopes stripped."""
    cleaned = raw.strip()
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered.startswith(STACK_SCOPE_PREFIX):
        if allow_wildcard and lowered == STACK_SCOPE_WILDCARD:
            return STACK_SCOPE_WILDCARD
        return normalize_stack_scope(cleaned)
    return cleaned


def stack_scope_like_sql(alias: str = "m") -> str:
    """Return the SQL LIKE predicate matching all concrete `stack:<name>` scopes."""
    return f"{alias}.scope LIKE {sql_literal(STACK_SCOPE_PREFIX + '%')}"


def scope_where_sql(scopes: Sequence[str], alias: str = "m") -> str:
    """Build a SQL WHERE predicate matching exact scopes, `stack:*`, or `*`."""
    if "*" in scopes:
        return "TRUE"
    has_stack_wildcard = STACK_SCOPE_WILDCARD in scopes
    exact = list(
        dict.fromkeys(
            s
            for s in scopes
            if s and s != STACK_SCOPE_WILDCARD and not (has_stack_wildcard and is_stack_scope(s))
        )
    )
    clauses: list[str] = []
    if exact:
        clauses.append(f"{alias}.scope IN ({sql_in_list(exact)})")
    if has_stack_wildcard:
        clauses.append(stack_scope_like_sql(alias))
    if not clauses:
        return "FALSE"
    return "(" + " OR ".join(clauses) + ")" if len(clauses) > 1 else clauses[0]


def _read_bounded(path: Path, limit: int = _MAX_MANIFEST_BYTES) -> str:
    try:
        with path.open("rb") as fh:
            raw = fh.read(limit)
    except OSError:
        return ""
    return raw.decode("utf-8", errors="ignore")


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def _scan_dir(directory: Path) -> _DirScan | None:
    """Bounded single-pass directory scan for manifests, file suffixes, and `.git`."""
    manifests: set[str] = set()
    suffixes: set[str] = set()
    has_git = False
    truncated = False
    try:
        with os.scandir(directory) as it:
            for idx, entry in enumerate(it):
                if idx >= _MAX_SCAN_ENTRIES:
                    truncated = True
                    break
                name = entry.name
                if name == ".git":
                    has_git = True
                if name in _ALL_MANIFEST_SET:
                    try:
                        if entry.is_file():
                            manifests.add(name)
                    except OSError:
                        pass
                try:
                    if entry.is_dir(follow_symlinks=False):
                        continue
                except OSError:
                    continue
                _, ext = os.path.splitext(name)
                if ext:
                    suffixes.add(ext.lower())
    except OSError:
        return None
    return _DirScan(
        manifests=frozenset(manifests),
        suffixes=frozenset(suffixes),
        has_git=has_git,
        truncated=truncated,
    )


def _norm_py_pkg(name: str) -> str:
    return _PEP503_SEP_RE.sub("-", name.strip()).lower()


def _iter_non_comment_lines(text: str) -> Iterator[str]:
    for line in text.splitlines():
        cleaned = line.split("#", 1)[0].strip()
        if cleaned:
            yield cleaned


def _mapping_pkg_names(section: Any) -> Iterator[str]:
    if isinstance(section, Mapping):
        for key in section:
            if isinstance(key, str):
                yield _norm_py_pkg(key)


def _extract_req_names(items: Iterable[Any]) -> list[str]:
    names: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        match = _REQ_NAME_RE.match(item)
        if match:
            names.append(_norm_py_pkg(match.group(1)))
    return names


def _python_deps_from_pyproject(text: str) -> set[str]:
    deps: set[str] = set()
    try:
        data = tomllib.loads(text)
    except (tomllib.TOMLDecodeError, ValueError):
        # Truncated or malformed TOML: fall back to quoted requirement tokens on non-comment lines.
        for line in _iter_non_comment_lines(text):
            for token in _QUOTED_REQ_RE.findall(line):
                deps.add(_norm_py_pkg(token))
        return deps

    if not isinstance(data, Mapping):
        return deps

    project = data.get("project")
    if isinstance(project, Mapping):
        proj_deps = project.get("dependencies")
        if isinstance(proj_deps, list):
            deps.update(_extract_req_names(proj_deps))
        opt_deps = project.get("optional-dependencies")
        if isinstance(opt_deps, Mapping):
            for group in opt_deps.values():
                if isinstance(group, list):
                    deps.update(_extract_req_names(group))

    dep_groups = data.get("dependency-groups")
    if isinstance(dep_groups, Mapping):
        for group in dep_groups.values():
            if isinstance(group, list):
                deps.update(_extract_req_names(group))

    tool = data.get("tool")
    if isinstance(tool, Mapping):
        poetry = tool.get("poetry")
        if isinstance(poetry, Mapping):
            for section in ("dependencies", "dev-dependencies"):
                deps.update(_mapping_pkg_names(poetry.get(section)))
            groups = poetry.get("group")
            if isinstance(groups, Mapping):
                for grp in groups.values():
                    if isinstance(grp, Mapping):
                        deps.update(_mapping_pkg_names(grp.get("dependencies")))
        uv_cfg = tool.get("uv")
        if isinstance(uv_cfg, Mapping):
            uv_dev = uv_cfg.get("dev-dependencies")
            if isinstance(uv_dev, list):
                deps.update(_extract_req_names(uv_dev))

    return deps


def _python_deps_from_requirements(text: str) -> set[str]:
    deps: set[str] = set()
    for line in _iter_non_comment_lines(text):
        if line.startswith("-"):
            continue
        match = _REQ_NAME_RE.match(line)
        if match:
            deps.add(_norm_py_pkg(match.group(1)))
    return deps


def _python_deps_from_pipfile(text: str) -> set[str]:
    try:
        data = tomllib.loads(text)
    except (tomllib.TOMLDecodeError, ValueError):
        return _python_deps_from_requirements(text)
    deps: set[str] = set()
    if isinstance(data, Mapping):
        for section in ("packages", "dev-packages"):
            deps.update(_mapping_pkg_names(data.get(section)))
    return deps


def _python_deps_from_setup(text: str) -> set[str]:
    deps: set[str] = set()
    for line in _iter_non_comment_lines(text):
        for token in _QUOTED_REQ_RE.findall(line):
            deps.add(_norm_py_pkg(token))
        match = _REQ_NAME_RE.match(line)
        if match and "=" not in line.split(match.group(1), 1)[0]:
            # Handles indented bare requirement lines inside setup.cfg install_requires.
            rest = line[match.end() :].lstrip()
            if not rest or rest[0] in "[<>=!~;":
                deps.add(_norm_py_pkg(match.group(1)))
    return deps


_PYTHON_MANIFEST_PARSERS: tuple[tuple[str, Callable[[str], set[str]]], ...] = (
    ("pyproject.toml", _python_deps_from_pyproject),
    ("requirements.txt", _python_deps_from_requirements),
    ("Pipfile", _python_deps_from_pipfile),
    ("setup.cfg", _python_deps_from_setup),
    ("setup.py", _python_deps_from_setup),
)


def _add_python_dep_stacks(deps: Iterable[str], stacks: set[str]) -> None:
    for dep in deps:
        mapped = _PYTHON_DEP_STACKS.get(dep)
        if mapped:
            stacks.update(mapped)


def _add_js_dep_stacks(dep_names: Iterable[str], stacks: set[str]) -> None:
    for dep in dep_names:
        mapped = _JS_DEP_STACKS.get(dep)
        if mapped:
            stacks.update(mapped)
        elif dep.startswith("@tailwindcss/"):
            stacks.add("stack:frontend")


def _add_package_json_stacks(path: Path, stacks: set[str]) -> None:
    text = _read_bounded(path)
    if not text:
        return
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        # Truncated (>16 KiB) or malformed JSON: fall back to quoted keys & packageManager.
        pm_match = _JS_PACKAGE_MANAGER_RE.search(text)
        if pm_match and pm_match.group(1).strip().lower().startswith("bun"):
            stacks.add("stack:bun")
        _add_js_dep_stacks(
            (token.strip().lower() for token in _JS_QUOTED_KEY_RE.findall(text)),
            stacks,
        )
        return
    if not isinstance(data, Mapping):
        return

    pm = data.get("packageManager")
    if isinstance(pm, str) and pm.strip().lower().startswith("bun"):
        stacks.add("stack:bun")

    dep_names: set[str] = set()
    for section in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
        sec = data.get(section)
        if isinstance(sec, Mapping):
            for key in sec:
                if isinstance(key, str):
                    dep_names.add(key.strip().lower())

    _add_js_dep_stacks(dep_names, stacks)


def _detect_from_manifests(directory: Path, manifests: set[str], stacks: set[str]) -> None:
    if any(m in manifests for m in _PYTHON_MANIFESTS):
        stacks.add("stack:python")
        py_deps: set[str] = set()
        for filename, parser in _PYTHON_MANIFEST_PARSERS:
            if filename in manifests:
                py_deps.update(parser(_read_bounded(directory / filename)))
        _add_python_dep_stacks(py_deps, stacks)

    if "tsconfig.json" in manifests:
        stacks.add("stack:typescript")
    if "package.json" in manifests:
        stacks.add("stack:javascript")
        _add_package_json_stacks(directory / "package.json", stacks)
    if any(m in manifests for m in _BUN_MANIFESTS):
        stacks.add("stack:bun")
    if "Cargo.toml" in manifests:
        stacks.add("stack:rust")
    if "go.mod" in manifests:
        stacks.add("stack:go")
    if any(m in manifests for m in _DOCKER_MANIFESTS):
        stacks.add("stack:docker")


def detect_workspace_stacks(cwd: str | Path | None) -> list[str]:
    """Detect `stack:<name>` scopes from manifests in `cwd` (at most 3 parents up to `.git`).

    Strictly read-only and bounded; returns `[]` when `cwd` is absent or unreadable.
    """
    if cwd is None:
        return []
    raw = str(cwd).strip()
    if not raw:
        return []
    start = Path(raw)
    start_scan = _scan_dir(start)
    if start_scan is None:
        return []

    stacks: set[str] = set()
    if ".ipynb" in start_scan.suffixes:
        stacks.update(_JUPYTER_STACKS)

    matched_dir: Path | None = None
    matched_manifests: set[str] = set()
    matched_suffixes: frozenset[str] = frozenset()
    current = start
    for depth in range(_MAX_WALK_UP + 1):
        scan = start_scan if depth == 0 else _scan_dir(current)
        if scan is None:
            break
        manifests = set(scan.manifests)
        if scan.truncated:
            for name in _ALL_MANIFEST_NAMES:
                if name not in manifests and _safe_is_file(current / name):
                    manifests.add(name)
        if manifests:
            matched_dir = current
            matched_manifests = manifests
            matched_suffixes = scan.suffixes
            break
        parent = current.parent
        if parent == current or depth >= _MAX_WALK_UP:
            break
        if scan.has_git or (scan.truncated and _safe_exists(current / ".git")):
            break
        current = parent

    if matched_dir is not None:
        _detect_from_manifests(matched_dir, matched_manifests, stacks)
        if matched_dir != start and ".ipynb" in matched_suffixes:
            stacks.update(_JUPYTER_STACKS)
    else:
        for ext, stack in _EXT_FALLBACK_STACKS.items():
            if ext in start_scan.suffixes:
                stacks.add(stack)

    return sorted(stacks)
