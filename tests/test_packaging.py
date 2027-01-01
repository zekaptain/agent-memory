"""Packaging, release workflow, and Homebrew formula tests."""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

import agent_memory

REPO_ROOT = Path(__file__).resolve().parent.parent
FORMULA_SCRIPT = REPO_ROOT / "scripts" / "render_homebrew_formula.py"
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"


def _load_formula_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("render_homebrew_formula", FORMULA_SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_version_matches_pyproject() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == agent_memory.__version__


def test_render_homebrew_formula_template_placeholders() -> None:
    mod = _load_formula_module()
    formula = mod.render_formula("0.1.0")

    assert "class Nucifraga < Formula" in formula
    assert 'homepage "https://github.com/zekaptain/nucifraga"' in formula
    assert 'version "0.1.0"' in formula
    assert (
        'url "https://github.com/zekaptain/nucifraga/releases/download/v0.1.0/'
        'nucifraga-0.1.0-py3-none-any.whl", using: :nounzip'
    ) in formula
    assert 'wheel = buildpath/"nucifraga-#{version}-py3-none-any.whl"' in formula
    assert formula.count('sha256 "REPLACE_WITH_RELEASE_SHA256"') == 2
    assert 'license "AGPL-3.0-or-later"' in formula
    assert 'depends_on "python@3.12"' in formula
    assert 'depends_on "uv"' in formula
    assert 'resource "constraints" do' in formula
    assert (
        'url "https://github.com/zekaptain/nucifraga/releases/download/v0.1.0/constraints.txt"'
    ) in formula
    assert 'venv = libexec/"venv"' in formula
    assert '"venv", "--python", python, venv' in formula
    assert '"--constraint", constraints' in formula
    assert '"--only-binary=:all:"' in formula
    assert 'bin.install_symlink venv/"bin/mem"' in formula
    assert 'bin.install_symlink venv/"bin/mem-mcp"' in formula
    assert "test do" in formula
    assert 'assert_match "nucifraga #{version}", shell_output("#{bin}/mem --version")' in formula


def test_render_homebrew_formula_cli_with_checksums(tmp_path: Path) -> None:
    wheel_sha = "A" * 64
    constraints_sha = "b" * 64
    checksums = tmp_path / "SHA256SUMS.txt"
    checksums.write_text(
        f"{wheel_sha}  nucifraga-1.2.3-py3-none-any.whl\n{constraints_sha} *./constraints.txt\n",
        encoding="utf-8",
    )
    out = tmp_path / "Formula" / "nucifraga.rb"

    result = subprocess.run(
        [
            sys.executable,
            str(FORMULA_SCRIPT),
            "--version",
            "v1.2.3",
            "--checksums",
            str(checksums),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    rendered = out.read_text(encoding="utf-8")
    assert 'version "1.2.3"' in rendered
    assert f'sha256 "{"a" * 64}"' in rendered
    assert f'sha256 "{constraints_sha}"' in rendered
    assert "REPLACE_WITH_RELEASE_SHA256" not in rendered


def test_render_homebrew_formula_cli_rejects_missing_or_invalid_inputs(tmp_path: Path) -> None:
    incomplete = tmp_path / "SHA256SUMS.txt"
    incomplete.write_text(f"{'a' * 64}  nucifraga-0.1.0-py3-none-any.whl\n", encoding="utf-8")
    missing = subprocess.run(
        [
            sys.executable,
            str(FORMULA_SCRIPT),
            "--version",
            "0.1.0",
            "--checksums",
            str(incomplete),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing.returncode != 0
    assert "constraints.txt" in missing.stderr

    bad_version = subprocess.run(
        [sys.executable, str(FORMULA_SCRIPT), "--version", "not-a-version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_version.returncode != 0
    assert "Invalid version" in bad_version.stderr

    malformed = tmp_path / "bad.txt"
    malformed.write_text("deadbeef  constraints.txt\n", encoding="utf-8")
    bad_sum = subprocess.run(
        [
            sys.executable,
            str(FORMULA_SCRIPT),
            "--version",
            "0.1.0",
            "--checksums",
            str(malformed),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_sum.returncode != 0
    assert "Malformed checksum" in bad_sum.stderr


def test_wheel_contents_include_runtime_artifacts_and_exclude_guides_and_ts_tests(
    tmp_path: Path,
) -> None:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not installed")

    dist_dir = tmp_path / "dist"
    subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(dist_dir)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = sorted(dist_dir.glob("*.whl"))
    expected_name = f"nucifraga-{agent_memory.__version__}-py3-none-any.whl"
    assert [w.name for w in wheels] == [expected_name]

    with zipfile.ZipFile(wheels[0]) as zf:
        names = set(zf.namelist())

    dist_info_prefix = f"nucifraga-{agent_memory.__version__}.dist-info/"
    assert all(n.startswith("agent_memory/") or n.startswith(dist_info_prefix) for n in names)
    assert not any(Path(n).name == "AGENTS.md" for n in names)
    assert not any(n.endswith(".test.ts") for n in names)

    required = {
        "agent_memory/adapters/omp/index.ts",
        "agent_memory/adapters/omp/mapper.ts",
        "agent_memory/adapters/omp/sink.ts",
        "agent_memory/judge/label_ui/go.mod",
        "agent_memory/judge/label_ui/go.sum",
    }
    for sql in (REPO_ROOT / "src" / "agent_memory" / "migrations").glob("*.sql"):
        required.add(f"agent_memory/migrations/{sql.name}")
    for go_file in (REPO_ROOT / "src" / "agent_memory" / "judge" / "label_ui").glob("*.go"):
        required.add(f"agent_memory/judge/label_ui/{go_file.name}")

    assert required.issubset(names)


def test_release_workflow_pins_actions_and_scopes_permissions() -> None:
    text = RELEASE_WORKFLOW.read_text(encoding="utf-8")

    uses_matches = re.findall(r"^\s*-?\s*uses:\s*(\S+)", text, flags=re.MULTILINE)
    assert uses_matches
    for action in uses_matches:
        assert re.fullmatch(r"[^@\s]+@[0-9a-f]{40}", action), f"Unpinned action: {action}"

    assert '      - "v*"' in text
    assert "workflow_dispatch:" in text
    assert "environment: pypi" in text
    assert text.count("id-token: write") == 1
    assert text.count("contents: write") == 1
    assert "--only-binary=:all:" in text
