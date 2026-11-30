#!/usr/bin/env python3
"""Package v53: Exact 6-Tool Cleanup of flexonafft Budget-Aware Coding Agent v2 (0 Custom Prompt Edits).

Reproduces Dheeraj Piduru's exact 31B v8 transformation (Public LB 0.20 / 0.17; upstream flexonafft v2 Public LB 0.22)
from submissions_archive/submission_flexonafft_v2.zip (Apache 2.0):
  1. Preserves prompts/system.md, eval_config.yaml (timeout_seconds=240, max_tool_calls=28, max_time_minutes=8,
     max_turns=80), and configs/sampling.yaml (temperature=0.2, top_p=0.95, max_output_tokens=8192,
     thinking_budget=4096) byte-for-byte.
  2. Drops ONLY the 3 unused graph tool declarations from agent.yaml and the single matching stale prompt bullet:
       '- Never use `search_similar_code`, `get_code_neighbors` or `get_code_subgraph`. They return nothing useful.\\n'
  3. Zero custom prompt edits, zero curly braces, unpinned, validated via data/dmitrii_kit/check_submission.py.
"""
import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_ZIP = ROOT / "submissions_archive" / "submission_flexonafft_v2.zip"
OUT_ZIP = ROOT / "submission_v53_flexonafft_v2_lean6.zip"

GRAPH_LINE = (
    "- Never use `search_similar_code`, `get_code_neighbors` or `get_code_subgraph`. "
    "They return nothing useful.\n"
)

V53_AGENT_YAML = """name: swe_agent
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


def main():
    assert SRC_ZIP.is_file(), f"Missing {SRC_ZIP}"
    with zipfile.ZipFile(SRC_ZIP) as zb:
        prompt = zb.read("prompts/system.md").decode("utf-8")
        eval_cfg = zb.read("eval_config.yaml").decode("utf-8")
        sampling = zb.read("configs/sampling.yaml").decode("utf-8")

    assert prompt.count(GRAPH_LINE) == 1, "Expected exact single GRAPH_LINE in flexonafft_v2 system.md"
    clean_prompt = prompt.replace(GRAPH_LINE, "")
    assert "{" not in clean_prompt and "}" not in clean_prompt, "Unexpected braces in system.md!"

    files = [
        ("agent.yaml", V53_AGENT_YAML),
        ("configs/sampling.yaml", sampling),
        ("eval_config.yaml", eval_cfg),
        ("prompts/system.md", clean_prompt),
    ]
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, content in sorted(files):
            info = zipfile.ZipInfo(rel, (1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            zf.writestr(info, content.encode("utf-8"))

    sha = hashlib.sha256(OUT_ZIP.read_bytes()).hexdigest()
    print(f"[OK] {OUT_ZIP.name} ({OUT_ZIP.stat().st_size} B, prompt={len(clean_prompt.encode('utf-8'))} B) | SHA256={sha}")

    tmp_sub = Path("/tmp/submission.zip")
    shutil.copy2(OUT_ZIP, tmp_sub)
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


if __name__ == "__main__":
    main()
