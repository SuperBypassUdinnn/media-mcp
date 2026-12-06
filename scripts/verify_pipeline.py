#!/usr/bin/env python3
"""verify_pipeline.py - Automated multi-stack quality verification runner for media-mcp.

Purpose:
    One entrypoint for lint, unit tests, the dead-code gate, and the
    documentation drift gate. Prefers the media/.venv interpreter so the
    server dependencies (and pytest plugins) are always the ones that run.

Data & Logic Flow:
    CLI flags -> interpreter resolution (media/.venv or sys.executable) ->
    ruff check/format -> pytest (unit, E2E excluded) -> vulture dead-code
    (warnings in --fast, blocking in full mode) -> doc drift gate -> E2E
    suites in full mode -> aggregate exit status.

Key Components:
    resolve_python, run_check, report_dead_code, run_dead_code,
    run_e2e_checks, main (aggregates per-check results into the exit status)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def resolve_python() -> str:
    """Prefer the media/.venv interpreter; fall back to the running one."""

    venv_python = Path("media/.venv/bin/python")
    if venv_python.is_file():
        return str(venv_python)
    return sys.executable


def run_check(cmd: list[str], cwd: Path | None = None, name: str = "") -> bool:
    """Run one check command; return True when it passed or was skipped."""

    label = name or " ".join(cmd)
    cwd_str = str(cwd) if cwd else "."
    print(f"[*] Running {label} in {cwd_str}...", flush=True)
    try:
        res = subprocess.run(cmd, check=False, cwd=cwd, text=True, capture_output=True)
        if res.returncode != 0:
            print(f"[FAIL] {label} failed with code {res.returncode}:", file=sys.stderr)
            if res.stdout:
                print(res.stdout, file=sys.stderr)
            if res.stderr:
                print(res.stderr, file=sys.stderr)
            return False
        else:
            print(f"[PASS] {label}")
            return True
    except FileNotFoundError:
        print(f"[WARN] Command {cmd[0]} not found. Skipping {label}.")
        return True


def warn_dead_code_skip(tool: str) -> None:
    print(f"[WARN] {tool} not found; install it to activate the dead-code gate.")


def report_dead_code(label: str, findings: list[str], block: bool) -> bool:
    """Report findings; return True when they counted a failure (block mode)."""

    if not findings:
        print(f"[PASS] {label}")
        return False
    if block:
        print(f"[FAIL] Dead-code findings in {label} (blocking):", file=sys.stderr)
        for line in findings:
            print(line, file=sys.stderr)
        return True
    print(f"[WARN] Dead-code findings in {label} (warning only in --fast):")
    for line in findings:
        print(line)
    return False


def run_dead_code(
    cmd: list[str], cwd: Path | None = None, name: str = "", block: bool = False
) -> bool:
    """Run a dead-code analyzer; findings block in full mode, warn in --fast."""

    label = name or " ".join(cmd)
    print(f"[*] Dead-code scan: {label}...", flush=True)
    try:
        res = subprocess.run(cmd, check=False, cwd=cwd, text=True, capture_output=True)
    except FileNotFoundError:
        warn_dead_code_skip(cmd[0])
        return False
    if res.returncode == 0:
        print(f"[PASS] {label}")
        return False
    output = (res.stdout or "") + (res.stderr or "")
    return report_dead_code(label, output.splitlines(), block)


def run_e2e_checks(root: Path, fast: bool) -> int:
    """Run detected E2E suites; return the number of failed checks."""

    failures = 0
    if fast:
        print("[INFO] Fast mode: skipping E2E suite.")
        return failures
    skip_parts = {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        ".dart_tool",
        "build",
        "dist",
    }
    ran = False

    e2e_dirs = sorted(
        p
        for pattern in ("tests/e2e", "*/tests/e2e")
        for p in root.glob(pattern)
        if p.is_dir()
        and not any(part in skip_parts for part in p.relative_to(root).parts)
    )
    for e2e_dir in e2e_dirs:
        has_py_tests = any(
            f.is_file()
            and not any(part in skip_parts for part in f.relative_to(e2e_dir).parts)
            for pattern in ("**/test_*.py", "**/*_test.py")
            for f in e2e_dir.glob(pattern)
        )
        if not has_py_tests:
            rel_e2e = e2e_dir.relative_to(root).as_posix()
            print(f"[INFO] {rel_e2e}/ has no Python tests; skipping pytest E2E run.")
            continue
        pkg_root = e2e_dir.parent.parent
        label = "e2e pytest"
        if pkg_root != root:
            label = f"e2e pytest ({pkg_root})"
        if not run_check(
            [sys.executable, "-m", "pytest", "tests/e2e", "-q"],
            cwd=pkg_root,
            name=label,
        ):
            failures += 1
        ran = True

    pw_configs = sorted(
        p
        for pattern in ("playwright.config.*", "*/playwright.config.*")
        for p in root.glob(pattern)
        if p.is_file()
        and not any(part in skip_parts for part in p.relative_to(root).parts)
    )
    seen_pw_dirs: set[Path] = set()
    for cfg in pw_configs:
        pkg_root = cfg.parent
        if pkg_root in seen_pw_dirs:
            continue
        seen_pw_dirs.add(pkg_root)
        label = "e2e playwright"
        if pkg_root != root:
            label = f"e2e playwright ({pkg_root})"
        if not run_check(["npx", "playwright", "test"], cwd=pkg_root, name=label):
            failures += 1
        ran = True

    e2e_script = root / "scripts" / "e2e_test.sh"
    if e2e_script.is_file():
        if not run_check(["bash", "scripts/e2e_test.sh"], cwd=root, name="e2e script"):
            failures += 1
        ran = True

    if not ran:
        print("[INFO] No E2E suite detected; skipping.")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Automated quality verification pipeline."
    )
    parser.add_argument(
        "--fast", action="store_true", help="Fast iteration mode (skips heavy suites)"
    )
    parser.add_argument(
        "--skip-vuln", action="store_true", help="Skip vulnerability scanning"
    )
    args = parser.parse_args()
    fast_mode = args.fast
    failures = 0

    # Python checks
    py_exec = resolve_python()
    if not run_check([py_exec, "-m", "ruff", "check", "."], name="ruff check"):
        failures += 1
    if not run_check(
        [py_exec, "-m", "ruff", "format", "--check", "."], name="ruff format"
    ):
        failures += 1
    unit_py_tests = [
        p
        for pattern in ("**/test_*.py", "**/*_test.py")
        for p in Path(".").glob(pattern)
        if not any(
            part in {".git", ".venv", "venv", "node_modules"} for part in p.parts
        )
        and not any(
            p.parts[i : i + 2] == ("tests", "e2e") for i in range(len(p.parts) - 1)
        )
    ]
    if unit_py_tests:
        pytest_cmd = [
            py_exec,
            "-m",
            "pytest",
            "-q",
            "--ignore=tests/e2e",
            "--ignore-glob=*/tests/e2e",
        ]
        if fast_mode:
            pytest_cmd.extend(["-m", "not slow"])
        if not run_check(pytest_cmd, name="pytest"):
            failures += 1

    # Python dead-code gate (vulture; whitelist false positives in a whitelist.py
    # passed as an extra argument, or --exclude patterns, with rationale comments)
    if run_dead_code(
        [
            py_exec,
            "-m",
            "vulture",
            "--exclude",
            "*venv*,*build*,*dist*,*node_modules*",
            ".",
            "whitelist.py",
        ],
        name="vulture dead-code",
        block=not fast_mode,
    ):
        failures += 1

    # Documentation consistency gate
    doc_check = Path("scripts/doc_drift_check.py")
    if doc_check.exists():
        if not run_check(
            [sys.executable, str(doc_check), "--check"], name="doc drift check"
        ):
            failures += 1
    else:
        print(
            "[WARN] scripts/doc_drift_check.py not found. "
            "Skipping documentation drift gate."
        )

    # End-to-end verification gate
    failures += run_e2e_checks(Path("."), fast_mode)

    if failures > 0:
        print(f"\nVerification FAILED with {failures} error(s).", file=sys.stderr)
        return 1
    print("\nAll verification checks PASSED successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
