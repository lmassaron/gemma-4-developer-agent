"""Portable, standard-library repair-agent packaging and paired-result audit."""

from __future__ import annotations

# %% Reproducible packages
import csv
import hashlib
import io
import json
import math
import statistics
import zipfile
from pathlib import Path
from typing import Any


def sha256(data: bytes) -> str:
    """Identify exact file bytes, including whitespace."""
    return hashlib.sha256(data).hexdigest()


def archive_bytes(files: dict[str, str]) -> bytes:
    """Build a deterministic safe ZIP without compression dependencies."""
    assert "agent.yaml" in files
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as bundle:
        for name, text in sorted(files.items()):
            parts = name.split("/")
            assert not name.startswith("/") and ".." not in parts
            assert "\\" not in name and all(parts)
            assert Path(name).suffix in {".yaml", ".yml", ".md", ".txt", ".json"}
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_STORED
            bundle.writestr(info, text.encode("utf-8"))
    data = stream.getvalue()
    assert len(data) < 3 * 1024**3
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        assert bundle.testzip() is None and set(bundle.namelist()) == set(files)
        assert all(bundle.read(n) == t.encode() for n, t in files.items())
    return data


def export_profiles(
    profiles: dict[str, dict[str, str]], selected: str, output: Path
) -> dict[str, Any]:
    """Export two runtime profiles and identify the selected root ZIP."""
    assert set(profiles) == {"baseline", "candidate"} and selected in profiles
    a, b = profiles["baseline"], profiles["candidate"]
    assert set(a) == set(b)
    changed = [n for n in a if a[n] != b[n]]
    assert changed == ["prompts/system.md"], changed
    output.mkdir(parents=True, exist_ok=True)
    receipt = {"selected": selected, "changed_members": changed, "profiles": {}}
    for label, files in profiles.items():
        data = archive_bytes(files)
        (output / f"{label}.zip").write_bytes(data)
        receipt["profiles"][label] = {
            "sha256": sha256(data),
            "bytes": len(data),
            "member_sha256": {n: sha256(t.encode()) for n, t in files.items()},
        }
    chosen = (output / f"{selected}.zip").read_bytes()
    (output / "submission.zip").write_bytes(chosen)
    assert sha256(chosen) == receipt["profiles"][selected]["sha256"]
    receipt["submission_sha256"] = sha256(chosen)
    (output / "submission_manifest.json").write_text(json.dumps(receipt, indent=2))
    return receipt


# %% Strict result contract
def load_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    """Keep identifiers as text; reject malformed or empty ledgers."""
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames and required <= set(reader.fieldnames), path.name
        rows = list(reader)
    assert rows and all(None not in r and None not in r.values() for r in rows)
    return rows


def binary(text: str) -> int:
    """Avoid truthy strings such as 'False', NaN, and missing outcomes."""
    assert text in {"0", "1"}, f"Expected 0/1, received {text!r}"
    return int(text)


def finite_nonnegative(text: str) -> float:
    """Reject negative, infinite and missing timing/call values."""
    number = float(text)
    assert math.isfinite(number) and number >= 0
    return number


def check_pair_contract(
    rows: list[dict[str, str]],
    plan: list[dict[str, str]],
    controls: list[dict[str, str]],
    protocol: dict[str, Any],
    profile_sha: dict[str, str],
) -> dict[tuple[str, str, str], dict[str, str]]:
    """Require full planned coverage, valid task controls and matched serving."""
    assert protocol["outcome_source"] == "official_harness_verifier"
    assert protocol["fold_version"] == "repo_holdout_v1"
    assert protocol["issue_plan_version"] == "rich_first_sixteen_ids_v1"
    assert protocol["profile_sha256"] == profile_sha
    assert len(plan) == len({p["instance_id"] for p in plan})
    expected = {p["instance_id"]: p["repo"] for p in plan}
    assert all(k and v for k, v in expected.items())
    seeds = protocol["seeds"]
    assert (
        seeds and all(type(s) is int for s in seeds) and len(seeds) == len(set(seeds))
    )
    control_map = {r["instance_id"]: r for r in controls}
    assert len(control_map) == len(controls) and set(control_map) == set(expected)
    assert all(binary(r["empty_patch_resolved"]) == 0 for r in controls)
    assert all(binary(r["reference_patch_resolved"]) == 1 for r in controls)
    environment = protocol["matched_environment"]
    assert set(environment) >= {
        "model",
        "hardware",
        "harness_version",
        "sampling_sha256",
    }
    assert environment["model"] == "gemma-4-31b-it-qat-w4a16-ct"
    assert all(isinstance(v, str) and v.strip() for v in environment.values())
    assert not any("REPLACE_WITH_ACTUAL" in v for v in environment.values())
    index = {}
    for row in rows:
        label, issue, seed = row["profile"], row["instance_id"], row["seed"]
        assert label in profile_sha and row["archive_sha256"] == profile_sha[label]
        assert issue in expected and row["repo"] == expected[issue]
        assert seed in {str(s) for s in seeds}
        assert row["environment_sha256"] == sha256(
            json.dumps(environment, sort_keys=True).encode()
        )
        key = (label, issue, seed)
        assert key not in index, f"Duplicate task-profile-seed: {key}"
        binary(row["resolved"])
        finite_nonnegative(row["seconds"])
        calls = finite_nonnegative(row["tool_calls"])
        assert calls.is_integer() and row["end_status"] in {
            "submitted",
            "timeout",
            "tool_budget",
            "agent_error",
        }
        index[key] = row
    required = {
        (label, issue, str(seed))
        for label in profile_sha
        for issue in expected
        for seed in seeds
    }
    assert set(index) == required, (
        "Missing planned outcome; retain failures and timeouts"
    )
    return index


# %% Paired diagnostics: no automatic promotion
def summarize_pairs(
    rows: list[dict[str, str]],
    plan: list[dict[str, str]],
    controls: list[dict[str, str]],
    protocol: dict[str, Any],
    profile_sha: dict[str, str],
) -> dict[str, Any]:
    """Audit matched outcomes; report regressions and runtime without an LB forecast."""
    index = check_pair_contract(rows, plan, controls, protocol, profile_sha)
    win = loss = tie = 0
    by_repo: dict[str, dict[str, int]] = {}
    for p in plan:
        repo = by_repo.setdefault(p["repo"], {"wins": 0, "losses": 0, "ties": 0})
        for seed in protocol["seeds"]:
            a = binary(index[("baseline", p["instance_id"], str(seed))]["resolved"])
            b = binary(index[("candidate", p["instance_id"], str(seed))]["resolved"])
            if b > a:
                win += 1
                repo["wins"] += 1
            elif a > b:
                loss += 1
                repo["losses"] += 1
            else:
                tie += 1
                repo["ties"] += 1
    n = win + loss
    sign_p = (
        min(1.0, 2 * sum(math.comb(n, k) for k in range(min(win, loss) + 1)) / 2**n)
        if n
        else 1.0
    )
    profiles = {}
    for label in profile_sha:
        subset = [r for r in rows if r["profile"] == label]
        times = [float(r["seconds"]) for r in subset]
        profiles[label] = {
            "resolved": sum(binary(r["resolved"]) for r in subset),
            "outcomes": len(subset),
            "mean_seconds": statistics.mean(times),
            "max_seconds": max(times),
            "mean_tool_calls": statistics.mean(float(r["tool_calls"]) for r in subset),
            "timeouts": sum(r["end_status"] == "timeout" for r in subset),
            "agent_errors": sum(r["end_status"] == "agent_error" for r in subset),
        }
    return {
        "candidate_only_wins": win,
        "baseline_only_wins": loss,
        "ties": tie,
        "net_wins": win - loss,
        "descriptive_sign_test_p": sign_p,
        "sign_test_limit": (
            "Ignores repository and repeated-seed dependence; not a promotion test"
        ),
        "per_repository": by_repo,
        "profiles": profiles,
        "decision": "REVIEW_PAIRED_EVIDENCE; no automatic promotion or submission",
        "public_score_forecast": None,
    }


def audit_result_directory(
    directory: Path, profile_sha: dict[str, str]
) -> dict[str, Any]:
    """Read private local result files; export aggregates separately, not raw rows."""
    plan = load_csv(directory / "issue_plan.csv", {"instance_id", "repo"})
    controls = load_csv(
        directory / "controls.csv",
        {"instance_id", "empty_patch_resolved", "reference_patch_resolved"},
    )
    rows = load_csv(
        directory / "outcomes.csv",
        {
            "profile",
            "instance_id",
            "repo",
            "seed",
            "resolved",
            "seconds",
            "tool_calls",
            "end_status",
            "archive_sha256",
            "environment_sha256",
        },
    )
    protocol = json.loads((directory / "protocol.json").read_text())
    report = summarize_pairs(rows, plan, controls, protocol, profile_sha)
    report["input_sha256"] = {
        n: sha256((directory / n).read_bytes())
        for n in ("issue_plan.csv", "controls.csv", "outcomes.csv", "protocol.json")
    }
    return report
