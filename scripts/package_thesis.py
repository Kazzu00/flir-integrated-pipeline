"""Package the manuscript's active TeX, bibliography and figures for private Overleaf import."""

import argparse
import re
import zipfile
from pathlib import Path


def package(root, target):
    root = root.resolve()
    needed = set()

    def visit(name):
        file = (root / name).resolve()
        if file in needed:
            return
        if not file.is_relative_to(root) or not file.is_file():
            raise ValueError(f"Missing or external dependency: {name}")
        needed.add(file)
        if file.suffix != ".tex":
            return
        text = re.sub(r"(?<!\\)%[^\n]*", "", file.read_text(encoding="utf-8-sig"))
        for cmd, arg in re.findall(
            r"\\(input|include|addbibresource|includegraphics)(?:\[[^\]]*\])?\{([^{}]+)\}",
            text,
        ):
            if cmd in {"input", "include"} and not Path(arg).suffix:
                arg += ".tex"
            visit(arg)

    visit("main.tex")
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for source in sorted(needed):
            z.write(source, source.relative_to(root))
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:
            raise ValueError("ZIP CRC failed")
    return len(needed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(package(args.root, args.output), "verified ZIP members")
