"""Check the compiled paper and ESM using only the Python standard library."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_PAGES = 20


def check(root=ROOT):
    failures = []
    for name in ("manuscript", "ESM_1"):
        log = (root / f"{name}.log").read_text(errors="replace")
        pdf = (root / f"{name}.pdf").read_bytes()
        output = re.search(r"Output written on \S+\.pdf\s*\((\d+) pages?", log.replace("\n", " "))
        if not output or not pdf.startswith(b"%PDF-"):
            failures.append(f"{name} not compiled successfully")
            continue
        pages = int(output.group(1))
        print(f"{name} {pages} pages")
        if name == "manuscript" and pages > MAX_PAGES:
            failures.append(f"Manuscript exceeds {MAX_PAGES} pages")
        for line in log.splitlines():
            if re.search(
                r"^! |Overfull \\[hv]box|undefined (citations|references)|"
                r"(?:Citation|Reference).*undefined|multiply defined|Label.s. may have changed|"
                r"Missing character:|Rerun to get cross-references",
                line,
                re.IGNORECASE,
            ):
                failures.append(f"{name} {line}")
    text = (root / "manuscript.tex").read_text(encoding="utf-8")
    abstract = text.split(r"\abstract{", 1)[1].split(r"\keywords", 1)[0]
    # Count each inline mathematical expression as one word.
    plain = re.sub(r"\\\(.*?\\\)", " value ", abstract, flags=re.DOTALL)
    words = re.findall(r"[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*", re.sub(r"\\[a-zA-Z]+", "", plain))
    keywords = re.search(r"\\keywords\{([^}]+)\}", text, re.DOTALL).group(1).split(",")
    print(f"Abstract {len(words)} words, {len(keywords)} keywords")
    if not 150 <= len(words) <= 250 or not 4 <= len(keywords) <= 6:
        failures.append("Abstract length or keyword count outside submission limits")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    check()
