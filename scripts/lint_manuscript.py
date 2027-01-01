"""Strict academic prose linter for the research manuscript."""

import re
import sys
from pathlib import Path

FORBIDDEN_TERMS = [
    "lkygbpc",
    "lee kuan yew",
    "business plan competition",
    "smu",
    "dueai",
    "chancellor",
    "beta track",
    "infinity track",
    "pitch deck",
    "delve",
    "tapestry",
    "testament",
    "game-changer",
    "game changer",
    "pivotal",
    "paramount",
    "holistic",
    "ever-evolving",
    "landscape of",
    "underscores the importance",
    "not only",
]


def strip_latex_commands_for_prose_check(tex: str) -> str:
    """Extract readable body text, headings, captions, and bibliography prose."""
    # Remove comments
    lines = [re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines()]
    text = "\n".join(lines)
    # Remove preamble
    if r"\begin{document}" in text:
        text = text.split(r"\begin{document}", 1)[1]
    if r"\end{document}" in text:
        text = text.split(r"\end{document}", 1)[0]
    # Remove display math and inline math before checking colons/semicolons
    text_no_math = re.sub(r"\$\$.*?\$\$", " ", text, flags=re.S)
    text_no_math = re.sub(r"\\begin\{(equation|align|aligned)\*?\}.*?\\end\{\1\*?\}", " ", text_no_math, flags=re.S)
    text_no_math = re.sub(r"\$.*?\$", " ", text_no_math, flags=re.S)
    # Remove \label{...}, \ref{...}, \eqref{...}, \cite{...}, \includegraphics[...]{...}, \url{...}, \href{...}{...}
    text_no_math = re.sub(r"\\(label|ref|eqref|cite|citep|citet|includegraphics|url|bibliographystyle|bibliography)\b(\[[^\]]*\])?\{[^}]*\}", " ", text_no_math)
    text_no_math = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r"\1", text_no_math)
    # Remove tabular column specs like \begin{tabular}{lccc}
    text_no_math = re.sub(r"\\begin\{tabular\*?\}(\[[^\]]*\])?\{[^}]*\}", " ", text_no_math)
    return text_no_math


def lint_file(path: Path) -> int:
    raw = path.read_text(encoding="utf-8")
    prose = strip_latex_commands_for_prose_check(raw)
    errors = []

    for lineno, line in enumerate(prose.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if ";" in stripped:
            errors.append(f"Line {lineno} contains semicolon -> {stripped[:100]}")
        if ":" in stripped:
            errors.append(f"Line {lineno} contains colon -> {stripped[:100]}")
        if "\u2014" in stripped or "---" in stripped or "--" in stripped:
            # Allow numeric page/year ranges like 2018--2026 or 1--20 only if strictly digits--digits
            cleaned = re.sub(r"\d+--\d+", "", stripped)
            if "\u2014" in cleaned or "---" in cleaned or "--" in cleaned:
                errors.append(f"Line {lineno} contains dash/emdash -> {stripped[:100]}")
        if re.search(r"\\textbf\{[^}]*[:\.]?\}\s+[A-Z]", stripped):
            errors.append(f"Line {lineno} contains inline bold lead-in -> {stripped[:100]}")

    low = prose.lower()
    for term in FORBIDDEN_TERMS:
        if term in low:
            errors.append(f"Forbidden term found -> {term}")

    if errors:
        print(f"LINT FAILED with {len(errors)} issue(s)")
        for err in errors[:40]:
            print("  -", err)
        return 1
    print("LINT PASSED with zero punctuation, formatting, or forbidden-term violations.")
    return 0


if __name__ == "__main__":
    target = Path(sys.argv[1])
    sys.exit(lint_file(target))
