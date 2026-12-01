"""Make paper/ self-contained and zip it for Overleaf (New Project -> Upload Project).

    uv run python scripts/package_paper.py        # -> paper/overleaf.zip

1. Copies the figures the paper uses from results/ into paper/figures/ (FIGURES below).
2. Checks the LaTeX source: every \\input / \\includegraphics file exists, every \\cite key
   is in refs.bib, every \\ref has a \\label, every macro used from tables/*.tex is defined,
   and braces balance. (No LaTeX is installed locally; Overleaf does the compiling.)
3. Zips main.tex, refs.bib, tables/ and figures/ into paper/overleaf.zip.
"""

from __future__ import annotations

import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"

# paper/figures/<name>  <-  results/<source>
FIGURES = {
    "learning_curves.png": "results/sac/learning_curves.png",
    "robustness.png": "results/robustness/robustness.png",
    "pilco_pred_vs_real.png": "results/pilco/swingup_r3/seed1/pred_vs_real_17.png",
    "lqr_nominal_trajectory.png": "results/baseline/nominal_trajectory.png",
}


def copy_figures() -> None:
    (PAPER / "figures").mkdir(exist_ok=True)
    for name, src in FIGURES.items():
        shutil.copy2(ROOT / src, PAPER / "figures" / name)


def strip_comments(tex: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", tex)


def check(main: Path) -> list[str]:
    problems = []
    tex = strip_comments(main.read_text())
    inputs = [f for f in re.findall(r"\\input\{([^}]+)\}", tex) if "#" not in f]
    inputs += ["tables/" + f for f in re.findall(r"\\fittable\{([^}]+)\}", tex)]
    for f in inputs:
        if not (PAPER / (f if f.endswith(".tex") else f + ".tex")).exists():
            problems.append(f"missing \\input file: {f}")
    for f in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        if not (PAPER / f).exists():
            problems.append(f"missing figure: {f}")
        if f.startswith(".."):
            problems.append(f"figure outside paper/ (Overleaf cannot see it): {f}")
    bib = (PAPER / "refs.bib").read_text()
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    for group in re.findall(r"\\cite[pt]?\{([^}]+)\}", tex):
        for k in group.split(","):
            if k.strip() not in keys:
                problems.append(f"\\cite key not in refs.bib: {k.strip()}")
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    for r in re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex):
        if r not in labels:
            problems.append(f"\\ref without \\label: {r}")
    defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", tex))
    for t in (PAPER / "tables").glob("*.tex"):
        defined |= set(re.findall(r"\\newcommand\{\\(\w+)\}", t.read_text()))
    for m in sorted(set(re.findall(r"\\((?:res|rob|robFull|hw)[A-Z]\w*)", tex))):
        if m not in defined:
            problems.append(f"undefined macro: \\{m}")
    depth = 0
    for i, ch in enumerate(tex):
        if ch == "{" and (i == 0 or tex[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and (i == 0 or tex[i - 1] != "\\"):
            depth -= 1
            if depth < 0:
                problems.append(f"unbalanced '}}' near: {tex[max(0, i - 40):i + 1]!r}")
                depth = 0
    if depth:
        problems.append(f"{depth} unclosed '{{'")
    n_todo = len(re.findall(r"\\todo\{", tex)) - 0
    if n_todo:
        print(f"note: {n_todo} \\todo{{}} left in main.tex (rendered in red)")
    return problems


def make_zip(out: Path) -> None:
    files = [PAPER / "main.tex", PAPER / "refs.bib", *sorted((PAPER / "tables").glob("*.tex")),
             *sorted((PAPER / "figures").glob("*"))]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(PAPER))
    print(f"wrote {out.relative_to(ROOT)} ({len(files)} files, {out.stat().st_size / 1e3:.0f} kB)")


def main() -> int:
    copy_figures()
    problems = check(PAPER / "main.tex")
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        return 1
    make_zip(PAPER / "overleaf.zip")
    return 0


if __name__ == "__main__":
    sys.exit(main())
