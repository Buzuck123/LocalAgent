#!/usr/bin/env python3

import ast
import importlib.metadata
import importlib.util
import subprocess
import sys
from pathlib import Path


PATCH_FILE = Path("/tmp/swerex-1.4.0-background-operations.patch")
EXPECTED_VERSION = "1.4.0"

BASH_HUNK = "@@ -349,9 +502,284 @@"
RUNTIME_HUNK = "@@ -406,6 +834,46 @@"

BASH_METHODS = (
    "_operation_response",
    "start_operation",
    "_run_background_operation",
    "_signal_foreground_process",
    "_stop_foreground_process",
    "get_operation",
    "interrupt_operation",
    "send_operation_input",
    "resize_terminal",
)
RUNTIME_METHODS = (
    "start_operation",
    "get_operation",
    "interrupt_operation",
    "send_input",
    "resize_terminal",
)


def run_patch(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["patch", "--batch", *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def methods_from_patch_hunk(patch_text: str, header: str) -> dict[str, str]:
    lines = patch_text.splitlines()
    try:
        start = lines.index(header)
    except ValueError:
        sys.exit(f"Required SWE-ReX patch hunk is missing: {header}")

    added: list[str] = []
    collecting = False
    for line in lines[start + 1:]:
        if line.startswith("@@ ") or line.startswith("--- a/"):
            break
        if line.startswith("+    def ") or line.startswith("+    async def "):
            collecting = True
        if not collecting:
            continue
        if line.startswith("+"):
            added.append(line[1:])
        else:
            break

    if not added:
        sys.exit(f"No method definitions found in SWE-ReX patch hunk: {header}")

    wrapped = "class _PatchMethods:\n" + "\n".join(added) + "\n"
    try:
        tree = ast.parse(wrapped)
    except SyntaxError as exc:
        sys.exit(f"Cannot parse methods from SWE-ReX patch hunk {header}: {exc}")

    return {
        node.name: "    " + ast.get_source_segment(wrapped, node)
        for node in tree.body[0].body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def class_methods(source: str, class_name: str) -> tuple[ast.Module, ast.ClassDef, dict[str, ast.AST]]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        sys.exit(f"Installed SWE-ReX local.py has invalid syntax: {exc}")

    cls = next(
        (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name),
        None,
    )
    if cls is None:
        sys.exit(f"Installed SWE-ReX class {class_name} was not found")

    methods = {
        node.name: node
        for node in cls.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    return tree, cls, methods


def ensure_methods(
    source: str,
    class_name: str,
    required: tuple[str, ...],
    patch_methods: dict[str, str],
    insert_before: str,
) -> str:
    _, _, existing = class_methods(source, class_name)
    missing = [name for name in required if name not in existing]
    if not missing:
        print(f"Verified {class_name}: all {len(required)} background-operation methods are present.")
        return source

    unavailable = [name for name in missing if not patch_methods.get(name)]
    if unavailable:
        sys.exit(f"Cannot restore {class_name} methods from patch: {', '.join(unavailable)}")

    close_node = existing.get(insert_before)
    if close_node is None:
        sys.exit(f"Cannot find {class_name}.{insert_before} insertion point")

    blocks = [patch_methods[name] for name in missing]
    insertion = "\n\n".join(blocks) + "\n\n"
    lines = source.splitlines(keepends=True)
    lines.insert(close_node.lineno - 1, insertion)
    updated = "".join(lines)

    _, _, verified = class_methods(updated, class_name)
    still_missing = [name for name in required if name not in verified]
    if still_missing:
        sys.exit(f"Failed to restore {class_name} methods: {', '.join(still_missing)}")

    print(f"Restored missing methods in {class_name}: {', '.join(missing)}")
    return updated


def ensure_bash_close(source: str) -> str:
    _, _, methods = class_methods(source, "BashSession")
    close_node = methods.get("close")
    if close_node is None:
        sys.exit("Cannot find BashSession.close")

    lines = source.splitlines(keepends=True)
    current = "".join(lines[close_node.lineno - 1:close_node.end_lineno])
    if "_operation.task" in current:
        return source

    replacement = (
        "    async def close(self) -> CloseBashSessionResponse:\n"
        "        if self._shell is None:\n"
        "            return CloseBashSessionResponse()\n"
        "        if self._operation and self._operation.task and not self._operation.task.done():\n"
        "            try:\n"
        "                await self.interrupt_operation(\n"
        "                    InterruptOperationRequest(session=self.request.session, operation_id=self._operation.operation_id)\n"
        "                )\n"
        "            except Exception:\n"
        "                self._operation.task.cancel()\n"
        "                await asyncio.gather(self._operation.task, return_exceptions=True)\n"
        "        self.shell.close()\n"
        "        self._shell = None\n"
        "        return CloseBashSessionResponse()\n"
    )
    lines[close_node.lineno - 1:close_node.end_lineno] = [replacement]
    updated = "".join(lines)
    class_methods(updated, "BashSession")
    print("Restored BashSession.close active-operation cleanup.")
    return updated


def ensure_background_operations(package_dir: Path, patch_text: str) -> None:
    local_file = package_dir / "runtime" / "local.py"
    source = local_file.read_text(encoding="utf-8")

    bash_patch_methods = methods_from_patch_hunk(patch_text, BASH_HUNK)
    runtime_patch_methods = methods_from_patch_hunk(patch_text, RUNTIME_HUNK)

    source = ensure_methods(
        source, "BashSession", BASH_METHODS, bash_patch_methods, "close"
    )
    source = ensure_methods(
        source, "LocalRuntime", RUNTIME_METHODS, runtime_patch_methods, "close_session"
    )
    source = ensure_bash_close(source)

    # Final syntax and class-level contract validation before writing the file.
    class_methods(source, "BashSession")
    _, _, runtime_methods = class_methods(source, "LocalRuntime")
    missing_runtime = [name for name in RUNTIME_METHODS if name not in runtime_methods]
    if missing_runtime:
        sys.exit(f"LocalRuntime is missing required methods: {', '.join(missing_runtime)}")

    local_file.write_text(source, encoding="utf-8")
    print("SWE-ReX background operations verified.")


def main() -> None:
    version = importlib.metadata.version("swe-rex")
    if version != EXPECTED_VERSION:
        sys.exit(f"Expected swe-rex {EXPECTED_VERSION}, found {version}")

    spec = importlib.util.find_spec("swerex")
    if not spec or not spec.submodule_search_locations:
        sys.exit("Cannot locate installed swerex package")

    package_dir = Path(next(iter(spec.submodule_search_locations)))
    if not PATCH_FILE.is_file():
        sys.exit(f"Patch file not found: {PATCH_FILE}")

    patch_text = PATCH_FILE.read_text(encoding="utf-8")
    common = ["-p2", "-d", str(package_dir), "-i", str(PATCH_FILE)]

    check = run_patch("--dry-run", "--forward", *common)
    if check.returncode == 0:
        print(check.stdout)
        apply = run_patch("--forward", *common)
        if apply.returncode:
            sys.exit(f"Patch application failed:\n{apply.stdout}")
        print(apply.stdout)
        print("SWE-ReX background operations patch processed.")
    else:
        reverse = run_patch("--dry-run", "--reverse", *common)
        if reverse.returncode == 0:
            print("SWE-ReX background operations patch is already applied or partially applied.")
        else:
            sys.exit(
                "Patch cannot be applied cleanly; installation may be modified.\n"
                f"Forward check:\n{check.stdout}\n"
                f"Reverse check:\n{reverse.stdout}"
            )

    ensure_background_operations(package_dir, patch_text)


if __name__ == "__main__":
    main()
