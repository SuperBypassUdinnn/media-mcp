#!/usr/bin/env python3
"""doc_drift_check.py - Documentation freshness and drift gate.

Purpose:
    Keep governing documentation synchronized with the code it describes by
    evaluating the contract map at docs/contracts/doc-contracts.json.

Data & Logic Flow:
    1. Resolve the repository root and load the contract map.
    2. Scan each contract's doc paths for prohibited stale references.
    3. Detect drift when staged code changes lack staged documentation updates,
       or when committed code is newer than the documentation governing it.
    4. Print a human-readable or JSON report, and fail the gate with --check.

Key Components:
    resolve_repo_root, scan_stale_references, detect_drift, format_report, main
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_CONFIG = Path("docs") / "contracts" / "doc-contracts.json"
DRIFT_TOLERANCE_SECONDS = 60


def resolve_repo_root(start: Path) -> Path:
    try:
        res = subprocess.run(
            ["git", "-C", str(start), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return Path(res.stdout.strip())
    except OSError:
        pass
    return start


def git_output(repo_root: Path, args: list[str]) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout
    except OSError:
        pass
    return ""


def last_commit_time(repo_root: Path, spec: str) -> int | None:
    out = git_output(repo_root, ["log", "-1", "--format=%ct", "--", spec]).strip()
    return int(out) if out.isdigit() else None


def staged_paths(repo_root: Path) -> list[str]:
    out = git_output(
        repo_root,
        ["diff", "--cached", "--name-only", "--diff-filter=ACMR"],
    )
    return [line.strip() for line in out.splitlines() if line.strip()]


def path_matches(path: str, pattern: str) -> bool:
    pat = pattern.rstrip("/")
    if pat.endswith("/**"):
        prefix = pat[:-3]
        return path == prefix or path.startswith(prefix + "/")
    if any(ch in pat for ch in "*?["):
        return fnmatch.fnmatch(path, pat)
    return path == pat or path.startswith(pat + "/")


def matches_any(path: str, patterns: list[str]) -> bool:
    return any(path_matches(path, pattern) for pattern in patterns)


def scan_stale_references(
    repo_root: Path, contract: dict[str, Any]
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    patterns = contract.get("prohibitedStaleReferences", []) or []
    if not patterns:
        return findings
    for rel in contract.get("docPaths", []) or []:
        doc_path = repo_root / rel
        if not doc_path.is_file():
            continue
        try:
            content = doc_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        matched = [pattern for pattern in patterns if pattern in content]
        if matched:
            findings.append(
                {
                    "file": rel,
                    "matched": matched,
                    "contractId": contract.get("id"),
                    "contractName": contract.get("name"),
                }
            )
    return findings


def detect_drift(
    repo_root: Path, contract: dict[str, Any], staged: list[str]
) -> dict[str, Any] | None:
    code_paths = contract.get("codePaths", []) or []
    doc_paths = contract.get("docPaths", []) or []

    staged_docs = [path for path in staged if matches_any(path, doc_paths)]
    if staged_docs:
        return None

    staged_code = [path for path in staged if matches_any(path, code_paths)]
    if staged_code:
        return {
            "contractId": contract.get("id"),
            "name": contract.get("name"),
            "reason": "staged code changes without staged documentation updates",
            "docPaths": doc_paths,
            "codePaths": code_paths,
            "stagedCode": staged_code,
        }

    max_code: int | None = None
    for spec in code_paths:
        spec = spec.removesuffix("/**")
        commit_time = last_commit_time(repo_root, spec)
        if commit_time is not None and (max_code is None or commit_time > max_code):
            max_code = commit_time

    max_doc: int | None = None
    for spec in doc_paths:
        commit_time = last_commit_time(repo_root, spec)
        if commit_time is not None and (max_doc is None or commit_time > max_doc):
            max_doc = commit_time

    if (
        max_code is not None
        and max_doc is not None
        and max_code > max_doc + DRIFT_TOLERANCE_SECONDS
    ):
        return {
            "contractId": contract.get("id"),
            "name": contract.get("name"),
            "reason": "committed code is newer than its governing documentation",
            "lagSeconds": max_code - max_doc,
            "docPaths": doc_paths,
            "codePaths": code_paths,
        }
    return None


def load_contracts(config_path: Path) -> list[dict[str, Any]]:
    data = json.loads(config_path.read_text(encoding="utf-8"))
    contracts = data.get("contracts")
    if not isinstance(contracts, list):
        raise TypeError("contract map must contain a 'contracts' list")
    return [item for item in contracts if isinstance(item, dict)]


def format_report(
    stale: list[dict[str, Any]],
    drift: list[dict[str, Any]],
    numbered: bool = False,
) -> str:
    lines = ["## Documentation Freshness & Drift Guard"]
    if not stale and not drift:
        lines.append("")
        lines.append(
            "All documented contracts are synchronized with code. "
            "No stale references detected."
        )
        return "\n".join(lines)

    if stale:
        lines.append("")
        lines.append("### Stale Entity References (Must Fix)")
        for idx, item in enumerate(stale, 1):
            prefix = f"{idx}. " if numbered else "- "
            matched = ", ".join(f"`{value}`" for value in item["matched"])
            name = item.get("contractName") or "Contract"
            lines.append(
                f"{prefix}**{name}**: `{item['file']}` mentions deprecated: {matched}"
            )

    if drift:
        lines.append("")
        lines.append("### Documentation Drift (Must Fix)")
        for idx, item in enumerate(drift, 1):
            prefix = f"{idx}. " if numbered else "- "
            docs = ", ".join(f"`{value}`" for value in item["docPaths"])
            if "lagSeconds" in item:
                detail = f"lag ~{max(1, item['lagSeconds'] // 86400)}d"
            else:
                detail = "staged code change"
            name = item.get("name") or "Contract"
            lines.append(
                f"{prefix}**{name}**: {item['reason']} ({detail}). "
                f"Update {docs} or adjust docs/contracts/doc-contracts.json."
            )

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="doc_drift_check.py",
        description=(
            "Check documentation freshness, drift against code changes, "
            "and stale references."
        ),
    )
    parser.add_argument(
        "-c",
        "--check",
        action="store_true",
        help="Exit status 1 if any drift or stale reference exists.",
    )
    parser.add_argument(
        "-r",
        "--report",
        action="store_true",
        help="Emit a markdown report.",
    )
    parser.add_argument(
        "-j",
        "--json",
        action="store_true",
        help="Output findings as structured JSON.",
    )
    parser.add_argument(
        "-n",
        "--numbered",
        action="store_true",
        help="Number findings in output.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to the contract map (default: docs/contracts/doc-contracts.json).",
    )
    args = parser.parse_args()

    repo_root = resolve_repo_root(Path(__file__).resolve().parent.parent)
    config_path = args.config or (repo_root / DEFAULT_CONFIG)

    if not config_path.is_file():
        message = f"[FAIL] Contract map not found: {config_path}"
        if args.json:
            print(json.dumps({"error": message, "staleReferences": [], "drift": []}))
        else:
            print(message, file=sys.stderr)
        return 1 if args.check else 0

    try:
        contracts = load_contracts(config_path)
    except (OSError, ValueError, TypeError) as exc:
        message = f"[FAIL] Cannot read contract map {config_path}: {exc}"
        if args.json:
            print(json.dumps({"error": message, "staleReferences": [], "drift": []}))
        else:
            print(message, file=sys.stderr)
        return 1 if args.check else 0

    staged = staged_paths(repo_root)
    stale: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    for contract in contracts:
        stale.extend(scan_stale_references(repo_root, contract))
        finding = detect_drift(repo_root, contract, staged)
        if finding:
            drift.append(finding)

    if args.json:
        print(json.dumps({"staleReferences": stale, "drift": drift}, indent=2))
    else:
        print(format_report(stale, drift, numbered=args.numbered))

    if args.check and (stale or drift):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
