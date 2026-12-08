"""The paper folders hold example scripts only; the reusable code is in specdiff.

A script in ``papers/<paper>/<section>/`` may import from ``specdiff``, from
outside libraries, and from the files of its own folder (the folder of a script
is on ``sys.path`` when the script runs). It must not import from another
folder of ``papers/`` or from code outside ``src/``: shared code belongs in the
library, where users can import it.
"""

from __future__ import annotations

import ast
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PAPERS = Path(__file__).resolve().parents[1] / "papers"
SECTIONS = sorted(p for p in PAPERS.glob("*/*") if p.is_dir() and not p.name.startswith("__"))
SCRIPTS = sorted(PAPERS.glob("*/*/*.py"))
FORBIDDEN = {"experiments", "papers", "tests", "src"}


def imported_modules(path: Path):
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                yield "<relative>"
            elif node.module:
                yield node.module.split(".")[0]


def test_there_are_paper_scripts():
    assert len(SECTIONS) >= 20 and len(SCRIPTS) >= 30


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: str(p.relative_to(PAPERS)))
def test_scripts_import_only_the_library_and_their_own_folder(path):
    siblings = {p.stem for p in path.parent.glob("*.py")}
    for module in imported_modules(path):
        assert module != "<relative>", f"{path}: relative import"
        assert module not in FORBIDDEN, f"{path}: imports {module}; move shared code to specdiff"
        if module in siblings or module == "specdiff":
            continue
        # Anything else must be an outside library, never a file of another folder.
        others = {p.stem for p in PAPERS.glob("*/*/*.py")} - siblings
        assert module not in others or module in sys.stdlib_module_names, (
            f"{path}: imports {module} from another paper folder")


@pytest.mark.parametrize("section", SECTIONS, ids=lambda p: str(p.relative_to(PAPERS)))
def test_every_section_has_a_readme(section):
    assert (section / "README.md").is_file()


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("path", sorted(PAPERS.glob("*/*/*.sh")),
                         ids=lambda p: str(p.relative_to(PAPERS)))
def test_shell_scripts_parse(path):
    subprocess.run(["bash", "-n", str(path)], check=True)
