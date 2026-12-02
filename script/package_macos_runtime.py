#!/usr/bin/env python3
"""Bundle Mach-O executables with their non-system dynamic libraries."""
import argparse
import hashlib
import logging
import os
import shutil
import subprocess
from pathlib import Path


def output(*args: str) -> str:
    return subprocess.check_output(args, text=True)


def system_library(path: str) -> bool:
    return path.startswith(("/System/Library/", "/usr/lib/"))


def copy_notices(source: Path, node: Path, destination: Path) -> bool:
    """Copy the notices from the distribution that supplied a runtime binary."""
    override = os.environ.get("RAGREP_RUNTIME_NOTICES")
    root = Path(override) / source.name if override else None
    if root and root.is_dir():
        label = source.name
    else:
        root = next((p for p in source.parents if p.parent.parent.name == "Cellar"), None)
        if root is not None:
            label = f"{root.parent.name}-{root.name}"
        elif source == node and source.parent.name == "bin":
            root = source.parent.parent
            label = "node"
        else:
            return False

    target = destination / label
    if target.is_dir():
        return True
    notices = [p for p in root.iterdir() if p.is_file() and p.name.upper().startswith(
        ("LICENSE", "LICENCE", "COPYING", "COPYRIGHT", "NOTICE", "AUTHORS")
    )]
    # The Homebrew SQLite package carries its public-domain dedication in its C header.
    if not notices and root.parent.name == "sqlite" and source.name.startswith("libsqlite3."):
        header = root / "include" / "sqlite3.h"
        if header.is_file():
            notices = [header]
    if not notices:
        return False
    target.mkdir(parents=True)
    for notice in notices:
        shutil.copyfile(notice, target / notice.name)
    return True


def bundle(destination: Path, ragrep: Path, node: Path) -> None:
    library_dir = destination / "lib"
    if library_dir.exists():
        shutil.rmtree(library_dir)
    library_dir.mkdir(parents=True)
    (destination / "bin").mkdir(parents=True, exist_ok=True)
    copied: dict[Path, Path] = {}

    def copy(source: Path, target: Path, executable: Path, inherited: list[Path]) -> Path:
        source = source.resolve(strict=True)
        if source in copied:
            return copied[source]
        copied[source] = target
        shutil.copy2(source, target)
        target.chmod(target.stat().st_mode | 0o200)

        def expand(path: str) -> Path:
            return Path(path.replace("@loader_path", str(source.parent)).replace("@executable_path", str(executable.parent)))

        load_commands = output("otool", "-l", str(source)).splitlines()
        rpaths = [expand(load_commands[index + 2].strip().removeprefix("path ").split(" (offset", 1)[0])
                  for index, line in enumerate(load_commands) if line.strip() == "cmd LC_RPATH"] + inherited
        dependencies = [line.strip().split(" (compatibility", 1)[0]
                        for line in output("otool", "-L", str(source)).splitlines()[1:]]
        edits: list[str] = []
        if target.parent == library_dir:
            edits += ["-id", "@loader_path/" + target.name]
        for dependency in dependencies:
            if system_library(dependency):
                continue
            if dependency.startswith("@rpath/"):
                candidates = [path / dependency.removeprefix("@rpath/") for path in rpaths]
                resolved = next((path for path in candidates if path.is_file()), None)
                if resolved is None:
                    raise RuntimeError(f"Cannot resolve {dependency} used by {source}; choose a standalone executable with RAGREP_NODE_EXECUTABLE.")
            else:
                resolved = expand(dependency)
            resolved = resolved.resolve(strict=True)
            if resolved == source:
                continue  # A dylib's own install name is the first otool entry.
            name = hashlib.sha256(str(resolved).encode()).hexdigest()[:8] + "-" + resolved.name
            bundled = copy(resolved, library_dir / name, executable, rpaths)
            relative = os.path.relpath(bundled, target.parent)
            edits += ["-change", dependency, "@loader_path/" + relative]
        if edits:
            subprocess.run(["install_name_tool", *edits, str(target)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["codesign", "--force", "--sign", "-", str(target)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return target

    executables = [(ragrep, "ragrep"), (node, "node")]
    for source, name in executables:
        source = source.resolve(strict=True)
        copy(source, destination / "bin" / name, source, [])
    for target in copied.values():
        for line in output("otool", "-L", str(target)).splitlines()[1:]:
            dependency = line.strip().split(" (compatibility", 1)[0]
            if not system_library(dependency) and not dependency.startswith("@loader_path/"):
                raise RuntimeError(f"Unbundled runtime dependency in {target}: {dependency}")
    notices = destination / "ThirdPartyNotices"
    missing = [source.name for source in copied if source != ragrep.resolve()
               and not copy_notices(source, node.resolve(), notices)]
    if missing:
        message = "Missing runtime notices for " + ", ".join(sorted(missing))
        if os.environ.get("RAGREP_REQUIRE_RUNTIME_NOTICES") == "1":
            raise RuntimeError(message)
        logging.warning(message)
    logging.info("Bundled %s executables and %s dynamic libraries.", len(executables), len(copied) - len(executables))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--ragrep", required=True, type=Path)
    parser.add_argument("--node", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    bundle(args.destination, args.ragrep, args.node)
