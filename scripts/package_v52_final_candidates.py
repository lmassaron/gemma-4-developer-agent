#!/usr/bin/env python3
"""Package v52 Final-Week Golden-Regime Candidates (Zero-Shot 31B, 28c/8m/240s/8192out/4096tb, Unpinned, 0 Braces).

Builds & validates two strictly controlled candidates grounded in the 35-submission post-mortem:

  1. submission_v52a_v45_timeout240.zip (ZERO-PROMPT-RISK PARETO UPGRADE OVER 0.18 v45)
     - Byte-for-byte identical to submission_v45_exp021_surgical.zip (0.18 Public LB, ref 58471396)
       EXCEPT timeout_seconds: 60 -> 240 in eval_config.yaml so hidden scorer pytest runs on slow
       suites (e.g. requests ~100s) are never killed at 60s.

  2. submission_v52b_v40_surgical_clean240.zip (3-LINE BUGFIX ON LOCAL 29/48 CHAMPION v40)
     - Preserves V40_SYSTEM_MD (8/12 core_12, 11/12 heldout_12, 0.17 Public LB, ref 58342236) and
       its exact Golden-Regime YAML (28 calls, 8m, timeout_seconds=240, out=8192, tb=4096, unpinned),
       applying ONLY three 1-line surgical fixes:
         a) Explicit v23 rule: 'Scratch files go in /tmp only. Any file left under /workspace becomes part of the graded patch.'
         b) Un-censor git grep: remove ':!tests/' ':!docs/' ':!docs_src/' so FastAPI docs_src/ and test clues are visible.
         c) Preserve pytest exit code: remove '(or | tail -n 45)' which masked non-zero exit codes as 0.
"""
import difflib
import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from package_v40_candidate import V40_AGENT_YAML, V40_EVAL_YAML, V40_SAMPLING_YAML, V40_SYSTEM_MD
from package_v45_candidate import V45_AGENT_YAML, V45_SAMPLING_YAML, V45_SYSTEM_MD

V52A_EVAL_YAML = """evaluation:
  timeout_seconds: 240
  max_tool_calls: 28
  max_time_minutes: 8
  max_turns: 80
"""


def build_v52b_system_md() -> str:
    s = V40_SYSTEM_MD
    t1_old = "- Keep `/workspace` clean of untracked files; never run a full test suite (bare `pytest`, `pytest .`, `unittest discover`), and never look outside `/workspace` or install packages."
    t1_new = "- Scratch files go in `/tmp` only; any untracked file left under `/workspace` becomes part of the graded patch. Never run a full test suite (bare `pytest`, `pytest .`, `unittest discover`), and never look outside `/workspace` or install packages."
    assert t1_old in s, "Missing t1_old in V40_SYSTEM_MD"
    s = s.replace(t1_old, t1_new, 1)

    t2_old = "scoped to source files first, excluding `tests/` and `docs/`: for example `git grep -n -F -e 'sym1' -e 'sym2' -- '*.py' ':!tests/' ':!docs/' ':!docs_src/' | head -n 30`."
    t2_new = "across tracked Python files: for example `git grep -n -F -e 'sym1' -e 'sym2' -- '*.py' | head -n 30`."
    assert t2_old in s, "Missing t2_old in V40_SYSTEM_MD"
    s = s.replace(t2_old, t2_new, 1)

    t3_old = "Keep `-x -q --tb=short` (or `| tail -n 45`) because `run_command` truncates after 5000 characters."
    t3_new = "Keep `-x -q --tb=short` (never pipe pytest into `head` or `tail`, which masks non-zero exit codes) because `run_command` truncates after 5000 characters."
    assert t3_old in s, "Missing t3_old in V40_SYSTEM_MD"
    s = s.replace(t3_old, t3_new, 1)
    return s


def write_and_validate(zip_name: str, files: list[tuple[str, str]]) -> str:
    sys_md = dict(files)["prompts/system.md"]
    assert "{" not in sys_md and "}" not in sys_md, f"Braces forbidden in {zip_name}!"
    out_zip = ROOT / zip_name
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel, content in sorted(files):
            info = zipfile.ZipInfo(rel, (1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            zf.writestr(info, content.encode("utf-8"))
    sha = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    print(f"[OK] {zip_name} ({out_zip.stat().st_size} B, prompt={len(sys_md.encode('utf-8'))} B) | SHA256={sha}")

    tmp_sub = Path("/tmp/submission.zip")
    shutil.copy2(out_zip, tmp_sub)
    res = subprocess.run(
        [sys.executable, str(ROOT / "data" / "dmitrii_kit" / "check_submission.py"), str(tmp_sub)],
        capture_output=True,
        text=True,
        check=False,
    )
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr)
        sys.exit(res.returncode)
    return sha


def main():
    # Verify V45_SYSTEM_MD matches archived 0.18 submission_v45_exp021_surgical.zip byte-for-byte
    v45_arch = ROOT / "submissions_archive" / "submission_v45_exp021_surgical.zip"
    if v45_arch.is_file():
        with zipfile.ZipFile(v45_arch) as z:
            assert z.read("prompts/system.md").decode("utf-8") == V45_SYSTEM_MD
            assert z.read("agent.yaml").decode("utf-8") == V45_AGENT_YAML
            assert z.read("configs/sampling.yaml").decode("utf-8") == V45_SAMPLING_YAML
        print("[Verified] v52a matches archived 0.18 v45 byte-for-byte except timeout_seconds: 60 -> 240")

    write_and_validate(
        "submission_v52a_v45_timeout240.zip",
        [
            ("agent.yaml", V45_AGENT_YAML),
            ("configs/sampling.yaml", V45_SAMPLING_YAML),
            ("eval_config.yaml", V52A_EVAL_YAML),
            ("prompts/system.md", V45_SYSTEM_MD),
        ],
    )

    v52b_sys = build_v52b_system_md()
    print("\n--- Surgical diff V40 -> V52b ---")
    for ln in difflib.unified_diff(V40_SYSTEM_MD.splitlines(), v52b_sys.splitlines(), lineterm="", n=0):
        print(" ", ln)

    write_and_validate(
        "submission_v52b_v40_surgical_clean240.zip",
        [
            ("agent.yaml", V40_AGENT_YAML),
            ("configs/sampling.yaml", V40_SAMPLING_YAML),
            ("eval_config.yaml", V40_EVAL_YAML),
            ("prompts/system.md", v52b_sys),
        ],
    )


if __name__ == "__main__":
    main()
