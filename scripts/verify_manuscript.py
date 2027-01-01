"""Comprehensive verification script for citation bijection, Crossref DOI validity, and terminology audit."""

from __future__ import annotations

import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX_PATH = ROOT / "manuscript" / "main.tex"


def main() -> int:
    tex = TEX_PATH.read_text(encoding="utf-8")

    # 1. Check cite <-> bibitem bijection
    cites = set()
    for m in re.findall(r"\\cite\{([^}]+)\}", tex):
        for k in m.split(","):
            cites.add(k.strip())
    bibs = set(re.findall(r"\\bibitem\{([^}]+)\}", tex))
    missing = cites - bibs
    uncited = bibs - cites
    print(f"Citations: {len(cites)} unique cited, {len(bibs)} bibitems | Missing: {missing} | Uncited: {uncited}")

    # 2. Terminology / stale-number audit
    for pat in ["zero-leakage", "Zero-leakage", "conductance", "Conductance", "0.18", "69.4"]:
        hits = [f"L{i+1}: {l.strip()[:95]}" for i, l in enumerate(tex.splitlines()) if pat in l]
        print(f"Pattern [{pat}] ({len(hits)} hits):")
        for h in hits[:10]:
            print("   ", h)

    # 3. Verify EVERY DOI against live Crossref API
    bib_sec = tex.split(r"\begin{thebibliography}")[1]
    entries = re.split(r"\\bibitem\{", bib_sec)[1:]
    print("\n=== LIVE CROSSREF DOI VERIFICATION ===")
    ok, fail, no_doi = 0, 0, 0
    for ent in entries:
        key = ent.split("}", 1)[0]
        m = re.search(r"DOI\s+([0-9]+\.[0-9]+/[^\s]+)", ent)
        if not m:
            print(f"  [NON-DOI] {key:18s} (book/report/preprint)")
            no_doi += 1
            continue
        doi = m.group(1).rstrip(".").replace(r"\_", "_")
        url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HydroPIGNN-Verifier/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                d = json.loads(resp.read().decode())["message"]
                title = (d.get("title") or [""])[0][:72]
                yr = (d.get("published-print") or d.get("published-online") or d.get("issued") or {}).get("date-parts", [[None]])[0][0]
                auth = d.get("author", [{}])[0].get("family", "?")
                print(f"  [OK]      {key:18s} | {auth:12s} ({yr}) | {doi} | {title}")
                ok += 1
        except Exception as e:
            print(f"  [FAIL]    {key:18s} | {doi} | {e}")
            fail += 1

    print(f"\nSummary: {ok} DOIs verified live on Crossref, {no_doi} non-DOI refs (EPANET/Todini/ICLR), {fail} failed")
    return 1 if (missing or uncited or fail > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
