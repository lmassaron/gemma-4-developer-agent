#!/usr/bin/env python3
"""Package v51: Zero-Shot Budget-Fit Surgical + Pinned Issue + Fast Exit + timeout_seconds=240.

Synthesizes every verified lesson through v50:
  1. Zero-shot (no LoRA): avoids the -0.03..-0.05 Kaggle LB LoRA penalty (7/7 zero-shot runs 0.17-0.18
     vs 5/5 LoRA runs 0.12-0.15) and eliminates vLLM LoRA serving overhead.
  2. timeout_seconds: 240 (CRITICAL): swegemma/harness/verification.py reuses timeout_seconds for the
     hidden pytest scoring run; 60s silently killed valid fixes on slower test suites (requests, etc.).
  3. Clean 6-tool schema (drops unused graph tools), thinking_budget=4096, max_output_tokens=8192,
     temperature=0.2, top_p=0.95, max_time_minutes=8, max_turns=80.
  4. Hard Call-12 edit mandate (fixes Patchsmith's /tmp/repro.py stall) + no pre-edit /tmp scratch
     files + un-censored git grep (fixes v40's ':!tests/' blindness) + exit-code-preserving verification
     (fixes v40's '| tail -n 45' bug) + compaction-pinned {problem_description}/{hints?} + fast exit.
  5. Builds two validated variants:
       - submission_v51_zeroshot_240_c28.zip (max_tool_calls: 28 — proven 12h-safe primary)
       - submission_v51_zeroshot_240_c36.zip (max_tool_calls: 36 — follow-up higher-call variant)
"""
import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

V51_AGENT_YAML = """name: swe_agent
model: gemma-4-31b-it-qat-w4a16-ct
instruction: !include prompts/system.md
tools:
  - run_command
  - read_file
  - edit_file
  - write_file
  - get_status
  - submit_patch
generate_content_config: !include configs/sampling.yaml
"""

V51_SAMPLING_YAML = """temperature: 0.2
top_p: 0.95
max_output_tokens: 8192
thinking_config:
  thinking_budget: 4096
  include_thoughts: true
"""


def make_eval_yaml(max_tool_calls: int) -> str:
    return f"""evaluation:
  timeout_seconds: 240
  max_tool_calls: {max_tool_calls}
  max_time_minutes: 8
  max_turns: 80
"""


def make_system_md(max_tool_calls: int) -> str:
    stop_call = max_tool_calls - 4
    return f"""You are an autonomous software engineer. Repair the issue in /workspace with the smallest complete SOURCE change so that the hidden tests pass, verify once, then call `submit_patch`. Treat every concrete symbol, path, exception type, message, signature, and edge case in the issue as an exact contract.

# HARD LIMITS
- {max_tool_calls} paid tool calls and 8 minutes in total (`get_status` and `submit_patch` are free). When either runs out, the working tree is graded as it is. A valid source edit on disk scores; an unedited tree always scores zero. Never finish with a 0-byte diff.
- Never create, modify, or delete test files (`test_*.py`, `*_test.py`, anything under `tests/`, `pytest.ini`, `conftest.py`). Repair source implementation only (or executable examples under `docs_src/` for documentation-code tasks).
- Never use `write_file` or `edit_file` on `/tmp` or scratch repro scripts. Do not spend early turns iterating on `/tmp/repro.py`. Locate -> `read_file` -> `edit_file` first; verify AFTER editing. (At most one quick inline `python3 -c` check is allowed before editing ONLY if two concrete root causes are ambiguous.)
- Never repeat an identical search, grep, or failing command. After one 0-match search, list files (`git ls-files '*.py' | head -n 40`) or function definitions (`git grep -n "def " <file>`) and move on.
- Offline sandbox: never run `curl`, network requests, package installs, git commits/ref changes, or full test suites (bare `pytest`, `pytest .`, `unittest discover`). Keep `/workspace` clean of stray untracked files.

# CALL PLAN
- Calls 1-9: locate target files and read bounded 60-120 line windows around the relevant implementation and one caller or sibling test.
- Calls 10-12: apply `edit_file` to source code. You MUST have a real source edit on disk by call 12 at the latest. If unsure between two candidates, edit the primary cause now; a wrong edit can be corrected, whereas pure reading scores zero.
- Calls 13-{stop_call}: compile and run ONE focused verification check. Fix a real failure once and re-check once, then submit immediately — do not spend remaining calls polishing.
- Call {stop_call}+ (or when `get_status` / a tool reply shows the call or time budget is nearly exhausted): stop exploring/testing, review `git status --short && git diff`, call `submit_patch` immediately, and reply with the single word `Done`.

# PROCEDURE

## 1. Locate
- Follow exact paths and symbols from the issue first. Batch 1-3 independent fixed-string anchors in ONE `run_command`: `git grep -n -F -e 'sym1' -e 'sym2' -- '*.py' | head -n 40`.
- Pass explicit `start_line` and `end_line` (60-120 lines centered on the match) when calling `read_file`. Avoid whole-file dumps and repeated tiny pages.
- For bugs, trace where the wrong behavior is produced rather than only where it surfaces. For features or new options, inspect the nearest sibling plus exports, `__all__`, subclasses, dispatch tables, and `@overload` signatures.

## 2. Edit
- Use `edit_file` directly with a short verbatim `old_string`, complete replacement, and `allow_multiple=false`. Use `write_file` only for genuinely new source files required by the issue.
- If `edit_file` returns `status: ok`, the edit is saved; do NOT repeat it. After a match failure, read the exact span and correct `old_string`. After two failed matches on the same hunk, use one short `python3 - <<'PY'` script asserting the old text occurs once and compiling the result before writing.
- Fix the general cause across every required site (`sync`/`async`, subclasses, `@overload`s plus runtime bodies, callers) while preserving backward compatibility, docstrings, and unrelated behavior.

## 3. Verify (1-2 calls max)
- Compile all edited Python files after the LAST edit and chain one focused check with `&&` so syntax errors fail fast: `python3 -m py_compile <edited_files> && timeout -k 2s 90s python3 -m pytest tests/path/test_x.py -x -q --tb=short -k keyword` (or `python3 -m unittest tests.test_x`). Never pipe pytest through `head` or `tail` (that masks non-zero exit codes).
- If pytest is disabled, unavailable, or fails on pre-existing unrelated fixtures/imports, do NOT retry pytest or fix the environment: run `python3 -m py_compile <edited_files> && timeout 30s python3 -c "..."` asserting the fixed behavior and one nearby control (verifying `module.__file__` points to `/workspace`).
- Correct a relevant failure once, re-run the smallest check once, then submit.

## 4. Final Check & Submit
- Run `git status --short && git diff` to confirm only intended source files changed and `patch_size > 0`. Remove any accidental scratch files under `/workspace`.
- Call `submit_patch` as your final tool call while time remains. If a tool reply says the call budget is exhausted, call `submit_patch` immediately; no other tool will run.
- After `submit_patch` succeeds, reply with the single word `Done`.

# THE ISSUE (VERBATIM)
{{problem_description}}
{{hints?}}
"""


def validate_zip(zip_path: Path) -> None:
    tmp_sub = Path("/tmp/submission.zip")
    shutil.copy2(zip_path, tmp_sub)
    res = subprocess.run(
        [sys.executable, str(ROOT / "data" / "dmitrii_kit" / "check_submission.py"), str(tmp_sub)],
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"--- check_submission: {zip_path.name} ---")
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr)
        sys.exit(res.returncode)


def build_variant(max_tool_calls: int, zip_name: str) -> None:
    sys_md = make_system_md(max_tool_calls)
    stripped = sys_md.replace("{problem_description}", "").replace("{hints?}", "")
    assert "{" not in stripped and "}" not in stripped, "Only {problem_description} and {hints?} braces allowed!"
    assert "{problem_description}" in sys_md and "{hints?}" in sys_md

    out_zip = ROOT / zip_name
    files = [
        ("agent.yaml", V51_AGENT_YAML),
        ("configs/sampling.yaml", V51_SAMPLING_YAML),
        ("eval_config.yaml", make_eval_yaml(max_tool_calls)),
        ("prompts/system.md", sys_md),
    ]
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel, content in sorted(files):
            info = zipfile.ZipInfo(rel, (1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            zf.writestr(info, content.encode("utf-8"))

    sha = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    print(f"[OK] {zip_name} ({out_zip.stat().st_size} B, prompt={len(sys_md.encode('utf-8'))} B) | SHA256={sha}")
    validate_zip(out_zip)


def main():
    build_variant(28, "submission_v51_zeroshot_240_c28.zip")
    build_variant(36, "submission_v51_zeroshot_240_c36.zip")


if __name__ == "__main__":
    main()
