#!/usr/bin/env python3
"""Render the Homebrew formula for agent-memory from release metadata."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_REPO = "zekaptain/agent-memory"
PLACEHOLDER_SHA256 = "REPLACE_WITH_RELEASE_SHA256"
CONSTRAINTS_FILENAME = "constraints.txt"

_VERSION_RE = re.compile(r"^v?(\d+\.\d+\.\d+(?:[a-zA-Z0-9.-]*)?)$")
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_CHECKSUM_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")


def normalize_version(raw: str) -> str:
    match = _VERSION_RE.fullmatch(raw.strip())
    if match is None:
        raise ValueError(f"Invalid version: {raw!r}")
    return match.group(1)


def wheel_filename(version: str) -> str:
    return f"agent_memory-{version}-py3-none-any.whl"


def parse_checksums(path: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        match = _CHECKSUM_LINE_RE.fullmatch(line)
        if match is None:
            raise ValueError(f"Malformed checksum line {line_no} in {path}: {raw_line!r}")
        digest, name = match.group(1).lower(), match.group(2).strip()
        if name.startswith("./"):
            name = name[2:]
        checksums[name] = digest
    return checksums


def _validate_sha256(value: str, label: str) -> str:
    if value == PLACEHOLDER_SHA256:
        return value
    if _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"Invalid SHA-256 digest for {label}: {value!r}")
    return value.lower()


def render_formula(
    version: str,
    *,
    wheel_sha256: str = PLACEHOLDER_SHA256,
    constraints_sha256: str = PLACEHOLDER_SHA256,
    repo: str = DEFAULT_REPO,
) -> str:
    normalized = normalize_version(version)
    if _REPO_RE.fullmatch(repo) is None:
        raise ValueError(f"Invalid GitHub repository slug: {repo!r}")
    wheel_name = wheel_filename(normalized)
    wheel_digest = _validate_sha256(wheel_sha256, wheel_name)
    constraints_digest = _validate_sha256(constraints_sha256, CONSTRAINTS_FILENAME)
    base_url = f"https://github.com/{repo}/releases/download/v{normalized}"

    return (
        "class AgentMemory < Formula\n"
        '  desc "Shared, auditable memory ledger for AI coding agents (DuckDB 2.0 + Quack)"\n'
        f'  homepage "https://github.com/{repo}"\n'
        f'  version "{normalized}"\n'
        f'  url "{base_url}/{wheel_name}", using: :nounzip\n'
        f'  sha256 "{wheel_digest}"\n'
        '  license "AGPL-3.0-or-later"\n'
        "\n"
        '  depends_on "python@3.12"\n'
        '  depends_on "uv"\n'
        "\n"
        '  resource "constraints" do\n'
        f'    url "{base_url}/{CONSTRAINTS_FILENAME}"\n'
        f'    sha256 "{constraints_digest}"\n'
        "  end\n"
        "\n"
        "  def install\n"
        '    wheel = buildpath/"agent_memory-#{version}-py3-none-any.whl"\n'
        f'    constraints = buildpath/"{CONSTRAINTS_FILENAME}"\n'
        f'    resource("constraints").stage {{ buildpath.install "{CONSTRAINTS_FILENAME}" }}\n'
        "\n"
        '    venv = libexec/"venv"\n'
        '    python = Formula["python@3.12"].opt_bin/"python3.12"\n'
        '    system Formula["uv"].opt_bin/"uv", "venv", "--python", python, venv\n'
        '    system Formula["uv"].opt_bin/"uv", "pip", "install",\n'
        '           "--python", venv/"bin/python",\n'
        '           "--constraint", constraints,\n'
        '           "--only-binary=:all:",\n'
        "           wheel\n"
        "\n"
        '    bin.install_symlink venv/"bin/mem"\n'
        '    bin.install_symlink venv/"bin/mem-mcp"\n'
        "  end\n"
        "\n"
        "  test do\n"
        '    assert_match "agent-memory #{version}", shell_output("#{bin}/mem --version")\n'
        "  end\n"
        "end\n"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render Formula/agent-memory.rb for a GitHub Release."
    )
    parser.add_argument(
        "--version",
        required=True,
        help="Release version (with or without leading 'v', for example 0.1.0).",
    )
    parser.add_argument(
        "--checksums",
        type=Path,
        default=None,
        help="Path to SHA256SUMS.txt. Omit to emit placeholder SHA-256 values.",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"GitHub repository slug (default: {DEFAULT_REPO}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the rendered formula to this file instead of stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        version = normalize_version(args.version)
        if args.checksums is None:
            formula = render_formula(version, repo=args.repo)
        else:
            checksums = parse_checksums(args.checksums)
            wheel_name = wheel_filename(version)
            if wheel_name not in checksums:
                raise ValueError(f"Missing checksum for {wheel_name} in {args.checksums}")
            if CONSTRAINTS_FILENAME not in checksums:
                raise ValueError(f"Missing checksum for {CONSTRAINTS_FILENAME} in {args.checksums}")
            formula = render_formula(
                version,
                wheel_sha256=checksums[wheel_name],
                constraints_sha256=checksums[CONSTRAINTS_FILENAME],
                repo=args.repo,
            )
    except (OSError, ValueError) as exc:
        print(f"render_homebrew_formula: {exc}", file=sys.stderr)
        return 1

    if args.output is None:
        sys.stdout.write(formula)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(formula, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
