from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable

import nbformat
from nbclient import NotebookClient

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.build_operator_notebooks import ROOT, TOPICS


MAX_OUTPUT_BYTES = 200 * 1024
LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def prepare_execution_environment() -> dict[str, str]:
    runtime_root = ROOT / ".artifacts" / "jupyter"
    ipython_dir = runtime_root / "ipython"
    jupyter_runtime_dir = runtime_root / "runtime"
    ipython_dir.mkdir(parents=True, exist_ok=True)
    jupyter_runtime_dir.mkdir(parents=True, exist_ok=True)

    environment = {
        "IPYTHONDIR": str(ipython_dir),
        "JUPYTER_RUNTIME_DIR": str(jupyter_runtime_dir),
    }
    os.environ.update(environment)

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    return environment


def _relative_targets(markdown: str) -> Iterable[str]:
    for match in LINK_PATTERN.finditer(markdown):
        target = match.group(1).strip().split("#", 1)[0]
        if not target:
            continue
        if target.startswith(("http://", "https://", "mailto:", "data:", "#")):
            continue
        yield target


def validate_notebook(
    path: Path,
    *,
    check_links: bool = True,
    max_output_bytes: int = MAX_OUTPUT_BYTES,
) -> list[str]:
    errors: list[str] = []
    try:
        notebook = nbformat.read(path, as_version=4)
    except Exception as exc:
        return [f"{path}: invalid notebook JSON: {exc}"]

    cell_types = {cell.cell_type for cell in notebook.cells}
    if "markdown" not in cell_types:
        errors.append(f"{path}: missing markdown cell")
    if "code" not in cell_types:
        errors.append(f"{path}: missing code cell")

    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "markdown" and check_links:
            for target in _relative_targets(str(cell.source)):
                resolved = (path.parent / target).resolve()
                if not resolved.exists():
                    errors.append(f"{path}: cell {index} missing link target {target}")

        if cell.cell_type == "code":
            size = len(
                json.dumps(
                    cell.get("outputs", []),
                    ensure_ascii=False,
                    default=str,
                ).encode("utf-8")
            )
            if size > max_output_bytes:
                errors.append(
                    f"{path}: cell {index} outputs are {size} bytes "
                    f"(limit {max_output_bytes})"
                )

    return errors


def execute_notebook(path: Path, timeout: int) -> list[str]:
    prepare_execution_environment()
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=timeout,
        kernel_name=notebook.metadata.get("kernelspec", {}).get("name", "python3"),
        resources={"metadata": {"path": str(path.parent)}},
        allow_errors=False,
    )
    try:
        client.execute()
    except Exception as exc:
        return [f"{path}: execution failed: {type(exc).__name__}: {exc}"]
    return []


def build_execution_command(slug: str, timeout: int) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "--topics",
        slug,
        "--execute",
        "--execute-in-process",
        "--timeout",
        str(timeout),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate operator notebooks.")
    parser.add_argument("--topics", nargs="*", choices=sorted(TOPICS))
    parser.add_argument("--links-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--execute-in-process",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--timeout", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = args.topics or list(TOPICS)
    errors: list[str] = []

    operator_root = ROOT / "机器学习" / "算子"
    if str(operator_root) not in sys.path:
        sys.path.insert(0, str(operator_root))
    try:
        from _shared import operator_experiments  # noqa: F401
    except Exception as exc:
        errors.append(f"shared helper import failed: {exc}")

    for slug in selected:
        path = TOPICS[slug].path
        if not path.exists():
            errors.append(f"{path}: notebook does not exist")
            continue
        errors.extend(validate_notebook(path))

    if args.execute and not args.links_only:
        if args.execute_in_process:
            for slug in selected:
                path = TOPICS[slug].path
                if path.exists():
                    errors.extend(execute_notebook(path, args.timeout))
        else:
            for slug in selected:
                result = subprocess.run(
                    build_execution_command(slug, args.timeout),
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if result.returncode != 0:
                    details = (result.stdout + "\n" + result.stderr).strip()
                    errors.append(f"{slug}: isolated execution failed:\n{details}")
                elif result.stderr.strip():
                    errors.append(
                        f"{slug}: isolated execution wrote to stderr:\n"
                        f"{result.stderr.strip()}"
                    )

    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)

    action = "links" if args.links_only else "notebooks"
    suffix = " and executed" if args.execute and not args.links_only else ""
    print(f"Validated {len(selected)} operator {action}{suffix}.")


if __name__ == "__main__":
    main()
