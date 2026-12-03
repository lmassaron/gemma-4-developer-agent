"""Optional real-result ingestion; this module does not run agents or generate IDs.

Place this beside repair_lab_core.py. Supply the original pinned issue_plan.csv,
controls.csv, outcomes.csv and protocol.json from a complete official harness run.
Pin the CSV SHA externally after verifying its lineage to the recovered original
plan; the wrapper never reconstructs a split or chooses issues. Pin sampling from
the actual unchanged configs/sampling.yaml, not from the outcome file itself.

The existing `seconds` column means setup plus Phase 1, excluding verification.
Outcomes additionally require phase1_seconds and full_wall_seconds. Protocol must
include timing_contract with exactly these meanings/sources (extra keys allowed):

  seconds: setup_plus_phase1_excluding_verification
  phase1_seconds: phase1_only
  full_wall_seconds: full_episode_including_verification
  seconds_source: recorded_phase_boundaries
  phase1_source: recorded_phase_boundaries OR SwegemmaContext.agent_elapsed_seconds
  full_wall_source: measured_wall_clock OR TaskResult.duration_seconds

TaskResult.duration_seconds includes Phase 2 and cannot populate `seconds`.
These declarations and ordering checks cannot prove truthful measurement; retain
actual traces and phase receipts privately. Only safe aggregate reports return.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any

import repair_lab_core as core

_REQUIRED_FILES = {"issue_plan.csv", "controls.csv", "outcomes.csv", "protocol.json"}
_TIMING_MEANINGS = {
    "seconds": "setup_plus_phase1_excluding_verification",
    "phase1_seconds": "phase1_only",
    "full_wall_seconds": "full_episode_including_verification",
    "seconds_source": "recorded_phase_boundaries",
}


def _digest(value: str | None, name: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be an externally pinned lowercase SHA-256")
    return value


def run_optional_pair_audit(
    directory: Path | None,
    profile_sha: dict[str, str],
    expected_plan_sha256: str | None,
    *,
    expected_sampling_sha256: str | None = None,
) -> dict[str, Any]:
    """Audit complete real paired runs; absent inputs return NOT_RUN, never CV.

    Both profiles must use identical pinned sampling; profile keys are baseline
    and candidate. A supplied folder with any result file must contain all four
    valid files. Invalid present artifacts raise, with no fallback to a baseline.
    Returned rates describe planned issue-seed outcomes, not an LB forecast.
    """
    not_run = {
        "status": "NOT_RUN",
        "metric": "paired_development_solved_fraction",
        "quality_measured": False,
        "inference_executed_by_auditor": False,
        "public_score_forecast": None,
        "decision": "NO_MODEL_QUALITY_RESULT; collect real official-harness outcomes",
    }
    if directory is None:
        return {**not_run, "reason": "no_results_directory_selected"}
    root = Path(directory)
    if not root.exists():
        return {**not_run, "reason": "results_directory_absent"}
    if not root.is_dir():
        raise ValueError("Results input must be a directory")
    present = {name for name in _REQUIRED_FILES if (root / name).exists()}
    if not present:
        return {**not_run, "reason": "no_result_files_present"}
    if present != _REQUIRED_FILES:
        raise ValueError(
            "Incomplete paired results; all four contract files are required"
        )
    plan_sha = _digest(expected_plan_sha256, "expected_plan_sha256")
    sampling_sha = _digest(expected_sampling_sha256, "expected_sampling_sha256")
    if core.sha256((root / "issue_plan.csv").read_bytes()) != plan_sha:
        raise ValueError("Issue-plan CSV differs from the externally pinned artifact")
    if set(profile_sha) != {"baseline", "candidate"}:
        raise ValueError("Pin exactly baseline and candidate archive identities")
    for label, value in profile_sha.items():
        _digest(value, f"{label} archive SHA-256")
    protocol = json.loads((root / "protocol.json").read_text())
    if protocol["matched_environment"]["sampling_sha256"] != sampling_sha:
        raise ValueError("Sampling differs from the externally pinned configuration")
    timing = protocol["timing_contract"]
    if any(timing.get(k) != v for k, v in _TIMING_MEANINGS.items()):
        raise ValueError("Timing contract must distinguish Phase 1 from verification")
    if timing.get("phase1_source") not in {
        "recorded_phase_boundaries",
        "SwegemmaContext.agent_elapsed_seconds",
    } or timing.get("full_wall_source") not in {
        "measured_wall_clock",
        "TaskResult.duration_seconds",
    }:
        raise ValueError("Unsupported timing measurement source")
    rows = core.load_csv(
        root / "outcomes.csv",
        {
            "profile",
            "seconds",
            "phase1_seconds",
            "full_wall_seconds",
        },
    )
    for row in rows:
        phase1 = core.finite_nonnegative(row["phase1_seconds"])
        setup_phase1 = core.finite_nonnegative(row["seconds"])
        full = core.finite_nonnegative(row["full_wall_seconds"])
        if not phase1 <= setup_phase1 <= full:
            raise ValueError(
                "Timing order must be Phase 1 <= setup+Phase 1 <= full wall"
            )
    report = core.audit_result_directory(root, profile_sha)
    for label, summary in report["profiles"].items():
        selected = [row for row in rows if row["profile"] == label]
        summary["solved_fraction"] = summary["resolved"] / summary["outcomes"]
        summary["mean_setup_plus_phase1_seconds"] = summary.pop("mean_seconds")
        summary["max_setup_plus_phase1_seconds"] = summary.pop("max_seconds")
        summary["mean_phase1_seconds"] = statistics.mean(
            float(row["phase1_seconds"]) for row in selected
        )
        summary["mean_full_wall_seconds"] = statistics.mean(
            float(row["full_wall_seconds"]) for row in selected
        )
    for repo, summary in report["per_repository"].items():
        summary["profiles"] = {}
        for label in profile_sha:
            subset = [r for r in rows if r["repo"] == repo and r["profile"] == label]
            resolved = sum(core.binary(row["resolved"]) for row in subset)
            summary["profiles"][label] = {
                "resolved": resolved,
                "outcomes": len(subset),
                "solved_fraction": resolved / len(subset),
            }
    report.update(
        {
            "status": "AUDITED_PAIRED_RESULTS",
            "inference_executed_by_auditor": False,
            "result_origin": "caller-supplied official-harness outcomes",
            "planned_issue_count": len({row["instance_id"] for row in rows}),
            "seeds_per_issue": len(protocol["seeds"]),
            "quality_measured": True,
            "metric": "paired_development_solved_fraction",
            "unit": "planned issue-seed outcome",
            "plan_csv_sha256": plan_sha,
            "sampling_sha256": sampling_sha,
            "plan_identity_scope": (
                "Externally pinned CSV bytes; original-plan lineage checked separately"
            ),
            "timing_scope": "Phase 1, setup+Phase 1 and full wall reported separately",
            "measurement_provenance_limit": (
                "Declarations/order checks do not authenticate traces"
            ),
        }
    )
    return report
