"""Rebuild data/ipromoter2l.csv from the official iPromoter-2L supplement.

Downloads Supplementary Information S1 (DOCX) from the iPromoter-2L site
(http://bliulab.net/iPromoter-2L/data/) and extracts the sigma70 promoter
and non-promoter sequences (81 bp each) into a CSV with columns:
sequence, label (1 = sigma70 promoter, 0 = non-promoter), subset.

The supplement lists seven subsets in a fixed order; the sigma70 subset has
1,694 sequences and the non-promoter subset 2,860. Counts are asserted --
if the source file changes, the script fails loudly instead of silently
producing a wrong dataset.

Usage:
  python scripts/download_parse_ipromoter2l.py [--out data/ipromoter2l.csv]

Requires python-docx (dev dependency only; the committed CSV is the output).
"""

import argparse
import csv
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

SUPPLEMENT_URL = "http://bliulab.net/iPromoter-2L/static/download/Supp-S1.docx"

# Subsets appear in the supplement in this fixed order (identified by their
# unique counts, which match Liu et al. 2018, Bioinformatics 34(1):33-40).
SUBSET_ORDER = [
    "sigma24", "sigma28", "sigma32", "sigma38", "sigma54", "sigma70", "non_promoter",
]
EXPECTED_COUNTS = {
    "sigma24": 484, "sigma28": 134, "sigma32": 291, "sigma38": 163,
    "sigma54": 94, "sigma70": 1694, "non_promoter": 2860,
}
SEQ_RE = re.compile(r"^[ACGTacgt ]+$")


def parse_docx(path: Path) -> list[dict[str, Any]]:
    import docx

    doc = docx.Document(str(path))
    records: list[dict] = []
    current: str | None = None
    list_idx = -1
    header: str | None = None
    for para in doc.paragraphs:
        text = para.text.strip()
        if text.startswith("List of"):
            list_idx += 1
            current = SUBSET_ORDER[list_idx]
            continue
        if text.startswith(">"):
            header = text
            continue
        if current and text and SEQ_RE.match(text):
            seq = text.replace(" ", "").upper()
            records.append({"sequence": seq, "subset": current, "header": header or ""})
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=SUPPLEMENT_URL)
    parser.add_argument(
        "--docx", default=None,
        help="Use a local .docx instead of downloading.",
    )
    parser.add_argument("--out", default="data/ipromoter2l.csv")
    args = parser.parse_args()

    if args.docx:
        docx_path = Path(args.docx)
    else:
        docx_path = Path("Supp-S1.docx")
        print(f"downloading {args.url} ...")
        urllib.request.urlretrieve(args.url, docx_path)

    records = parse_docx(docx_path)
    counts: dict[str, int] = {}
    for r in records:
        counts[r["subset"]] = counts.get(r["subset"], 0) + 1
    for subset, expected in EXPECTED_COUNTS.items():
        got = counts.get(subset, 0)
        if got != expected:
            print(
                f"ERROR: subset {subset}: expected {expected}, got {got}",
                file=sys.stderr,
            )
            return 1
    bad_len = [r for r in records if len(r["sequence"]) != 81]
    if bad_len:
        print(f"ERROR: {len(bad_len)} sequences are not 81 bp", file=sys.stderr)
        return 1

    binary = [
        {"sequence": r["sequence"],
         "label": 1 if r["subset"] == "sigma70" else 0,
         "subset": r["subset"]}
        for r in records if r["subset"] in ("sigma70", "non_promoter")
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sequence", "label", "subset"])
        writer.writeheader()
        writer.writerows(binary)
    print(f"wrote {len(binary)} rows "
          f"({sum(r['label'] for r in binary)} sigma70, "
          f"{sum(1 - r['label'] for r in binary)} non-promoter) to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
