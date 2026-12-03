"""Run real pinned editing/response code using temporary-file transport fixtures.

No model or Docker is involved. Official package initializers are skipped; only
absolute imports between inspected modules are redirected into a private namespace.
"""

from __future__ import annotations

import ast
import hashlib
import io
import shutil
import sys
import tempfile
import time
import types
import uuid
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

CORE_SHA256 = "e614e1b2fe8d886a634871e4c57f9887e1cc66e8c27300f8503a43c6e3ca82f3"
SWE_SHA256 = "9ad876581f3acde8ec3c369858f0834e2b9f41a3cffce3ca42f09cb090aea9d3"


def _verified_sources(path: Path, expected: str, names: list[str]) -> dict[str, str]:
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected official wheel SHA-256 for {path.name}: {actual}")
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        assert bundle.testzip() is None, path.name
        return {name: bundle.read(name).decode("utf-8") for name in names}


@contextmanager
def _official_modules(core: dict[str, str], swe: dict[str, str]) -> Iterator[Any]:
    """Load real module bodies, rewriting only their internal import destinations."""
    prefix = "_gemma_edit_lab_" + uuid.uuid4().hex
    redirects = {
        "adk_eval_core.errors": prefix + ".core_errors",
        "adk_eval_core.editing.edit": prefix + ".core_edit",
        "adk_eval_core.editing": prefix + ".core_api",
        "swegemma.edit": prefix + ".swe_edit",
        "swegemma.tools.base": prefix + ".tool_base",
    }
    package = types.ModuleType(prefix)
    package.__path__ = []
    sys.modules[prefix] = package

    class RedirectImports(ast.NodeTransformer):
        def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.ImportFrom:
            if node.module in redirects:
                node.module = redirects[node.module]
            return node

    entries = [
        ("core_errors", "adk_eval_core/errors.py", core),
        ("core_edit", "adk_eval_core/editing/edit.py", core),
        ("core_api", "adk_eval_core/editing/__init__.py", core),
        ("swe_edit", "swegemma/edit.py", swe),
        ("tool_base", "swegemma/tools/base.py", swe),
        ("workspace", "swegemma/tools/workspace.py", swe),
    ]
    try:
        for short, member, sources in entries:
            name = prefix + "." + short
            module = types.ModuleType(name)
            module.__file__ = "verified-wheel!/" + member
            module.__package__ = prefix
            sys.modules[name] = module
            tree = RedirectImports().visit(ast.parse(sources[member]))
            ast.fix_missing_locations(tree)
            exec(compile(tree, module.__file__, "exec"), module.__dict__)
            setattr(package, short, module)
        yield package.workspace
    finally:
        for name in list(sys.modules):
            if name == prefix or name.startswith(prefix + "."):
                del sys.modules[name]


class _FilesystemTransport:
    """Map virtual /workspace copies into one /tmp fixture; never launch commands."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        assert self.root.is_relative_to(Path("/tmp").resolve())
        self.write_count = 0

    def _workspace_path(self, virtual: str) -> Path:
        relative = Path(virtual).relative_to("/workspace")
        result = (self.root / relative).resolve()
        assert result.is_relative_to(self.root), virtual
        return result

    def copy_from(self, container_id: str, source: str, target: Path) -> None:
        assert container_id == "fixture-only"
        assert target.resolve().is_relative_to(Path("/tmp").resolve())
        shutil.copyfile(self._workspace_path(source), target)

    def copy_to(self, container_id: str, source: Path, target_dir: str) -> None:
        assert container_id == "fixture-only"
        assert source.resolve().is_relative_to(Path("/tmp").resolve())
        target = self._workspace_path(target_dir) / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        self.write_count += 1


class _FixtureContext:
    """Admit fixture calls; do not simulate the official episode budget or clock."""

    def __init__(self, root: Path) -> None:
        self.docker = _FilesystemTransport(root)
        self.container_id = "fixture-only"
        self.harness = types.SimpleNamespace(max_stdout_chars=5000)
        self.budget = types.SimpleNamespace(tool_calls=28)
        self.tool_calls_used = 0

    def check_budget(self, *, count_tool_call: bool = True) -> None:
        if count_tool_call:
            self.tool_calls_used += 1
        return None


def run_official_edit_fixtures(core_wheel: Path, swe_wheel: Path) -> dict[str, Any]:
    """Exercise actual matcher, editing wrapper, writeback and JSON response code.

    Only the filesystem copy transport and context admission are test doubles.
    Scratch writes are confined to /tmp; temporary modules/configuration are restored.
    This function changes tempfile.tempdir briefly and is intended for serial use.
    """
    core = _verified_sources(
        core_wheel,
        CORE_SHA256,
        [
            "adk_eval_core/errors.py",
            "adk_eval_core/editing/edit.py",
            "adk_eval_core/editing/__init__.py",
        ],
    )
    swe = _verified_sources(
        swe_wheel,
        SWE_SHA256,
        [
            "swegemma/edit.py",
            "swegemma/tools/base.py",
            "swegemma/tools/workspace.py",
        ],
    )
    started = time.perf_counter()
    original = "def answer():\n    return 1\n"
    changed = "def answer():\n    return 2\n"
    cases = [
        ("exact_success", original, "return 1", "return 2", "ok", "exact", changed),
        (
            "flexible_success",
            original,
            "def answer():\n    return 1   \n",
            changed,
            "ok",
            "flexible",
            changed,
        ),
        (
            "ambiguous_duplicate",
            "x = 1\nx = 1\n",
            "x = 1",
            "x = 2",
            "error",
            None,
            "x = 1\nx = 1\n",
        ),
        (
            "missing_span",
            original,
            "absent_unique_symbol_9917",
            "new_symbol",
            "error",
            None,
            original,
        ),
    ]
    rows = []
    saved_tempdir = tempfile.tempdir
    try:
        with tempfile.TemporaryDirectory(
            prefix="gemma-edit-lab-", dir="/tmp"
        ) as folder:
            # The official tool creates nested TemporaryDirectory() instances.
            # Configure their real stdlib scratch directory without modifying its code.
            tempfile.tempdir = folder
            with _official_modules(core, swe) as workspace:
                for case, before, old, new, status, strategy, expected in cases:
                    root = Path(folder) / case
                    root.mkdir()
                    target = root / "example.py"
                    target.write_text(before)
                    ctx = _FixtureContext(root)
                    tool = workspace.make_edit_file(ctx)
                    response = tool("example.py", old, new, allow_multiple=False)
                    after = target.read_text()
                    assert response["status"] == status, (case, response)
                    assert response.get("strategy") == strategy, (case, response)
                    assert after == expected, (case, after)
                    assert ctx.docker.write_count == int(status == "ok")
                    rows.append(
                        {
                            "case": case,
                            "response": response,
                            "source_changed": after != before,
                            "source_matches_expected": True,
                            "writeback_count": ctx.docker.write_count,
                            "recommended_action": "preserve_applied_edit"
                            if status == "ok"
                            else "bounded_recovery",
                        }
                    )
                    if case == "exact_success":
                        retry = tool("example.py", old, new, allow_multiple=False)
                        assert retry["status"] == "error", retry
                        assert target.read_text() == changed
                        assert ctx.docker.write_count == 1
                        rows.append(
                            {
                                "case": "already_applied_retry",
                                "response": retry,
                                "source_changed": False,
                                "source_matches_expected": True,
                                "writeback_count": 0,
                                "recommended_action": "inspect_before_recovery",
                            }
                        )
    finally:
        tempfile.tempdir = saved_tempdir
    return {
        "scope": "official matcher/tool response fixtures; NOT agent CV",
        "core_wheel_sha256": CORE_SHA256,
        "swe_wheel_sha256": SWE_SHA256,
        "core_version": "0.1.0",
        "swegemma_version": "0.2.11",
        "actual_core_matcher_executed": True,
        "actual_swegemma_edit_wrapper_executed": True,
        "actual_workspace_edit_file_executed": True,
        "actual_tool_factory_boundary_executed": True,
        "actual_response_helpers_executed": True,
        "budget_decorator_included": True,
        "budget_admission_and_transport_are_test_doubles": True,
        "module_imports_redirected_only": True,
        "recommendation_is_not_model_behavior": True,
        "heavy_top_level_package_initializers_skipped": True,
        "scratch_root": "/tmp",
        "scratch_cleaned": True,
        "docker_executed": False,
        "model_executed": False,
        "repair_quality_measured": False,
        "public_score": None,
        "seconds": round(time.perf_counter() - started, 6),
        "rows": rows,
    }
