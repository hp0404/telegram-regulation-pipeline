"""Export metadata + both annotation passes from the database to one .xlsx for review.

Runs the queries in export_annotations.sql (sheet "annotations": one row per statement of every
first-pass relevant article) and relevance_counts.sql (sheets "by year", "by query",
"by confidence"). Reads only; the database is not changed.

    uv run python pipeline/export_xlsx.py            # -> <db folder>/out/…xlsx
    uv run python pipeline/export_xlsx.py -o review.xlsx
"""

import argparse
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet
from sqlalchemy import text

from database import DATABASE_URL, engine

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
COUNT_SHEETS = ["by year", "by query", "by confidence"]
# long text columns: wider and wrapped
WIDE = {
    "headline": 60,
    "fp_evidence": 60,
    "fp_justification": 60,
    "exclusion_justification": 50,
    "argument": 60,
    "quote_uk": 70,
    "url": 40,
}


def queries(path: Path) -> list[str]:
    """The SQL statements of a file, without -- comments."""
    sql = re.sub(r"--[^\n]*", "", path.read_text(encoding="utf-8"))
    # a statement ends with ";" at the end of a line ("; " inside a string is not an end)
    return [q.strip() for q in re.split(r";[ \t]*(?:\n|$)", sql) if q.strip()]


def run_query(sql: str) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Column names and rows of one SELECT."""
    with engine.connect() as conn:
        result = conn.execute(text(sql))
        return list(result.keys()), [tuple(row) for row in result]


def fill_sheet(ws: Worksheet, columns: list[str], rows: list[tuple[Any, ...]]) -> None:
    """Header, rows, filter, frozen header, column widths, wrapped long text, clickable URLs."""
    ws.append(columns)
    for row in rows:
        ws.append(list(row))
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for i, name in enumerate(columns, 1):
        letter = get_column_letter(i)
        width = WIDE.get(name)
        if width is None:
            longest = max((len(str(r[i - 1])) for r in rows if r[i - 1] is not None), default=0)
            width = min(max(len(name), longest) + 2, 30)
        ws.column_dimensions[letter].width = width
        if name in WIDE:
            for cell in ws[letter][1:]:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if name == "url" and cell.value:
                    cell.hyperlink = str(cell.value)
                    cell.style = "Hyperlink"


def default_output() -> Path:
    """<folder of the SQLite file>/out/suspilne_annotations_<timestamp>.xlsx."""
    db = Path(DATABASE_URL.removeprefix("sqlite:///"))
    return db.parent / "out" / f"suspilne_annotations_{datetime.now():%Y%m%d-%H%M}.xlsx"


def export(output: Path) -> int:
    """Write the workbook; returns the number of annotation rows."""
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "annotations"
    [export_sql] = queries(ROOT / "export_annotations.sql")
    columns, rows = run_query(export_sql)
    fill_sheet(ws, columns, rows)
    for title, sql in zip(COUNT_SHEETS, queries(ROOT / "relevance_counts.sql"), strict=True):
        fill_sheet(wb.create_sheet(title), *run_query(sql))
    output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output)
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    """Command line."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, help="xlsx path (default: next to the DB)")
    args = parser.parse_args(argv)
    output = args.output or default_output()
    n = export(output)
    logger.info("%d annotation rows from %s -> %s", n, DATABASE_URL, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
