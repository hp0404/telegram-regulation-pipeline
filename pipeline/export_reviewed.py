"""Export the final dataset (table `reviewed`) with article metadata to an Excel file.

One row per statement (is_relevant = 1) or per excluded article (is_relevant = 0, with the
reason in exclusion_justification). The `id` column is the row id cited in the essay as "id N".

    uv run python pipeline/export_reviewed.py              # -> data/reviewed.xlsx
    uv run python pipeline/export_reviewed.py -o out.xlsx
"""

import argparse
import sqlite3
from pathlib import Path

from openpyxl import Workbook
from openpyxl.utils import get_column_letter

from database import DATABASE_URL

QUERY = """
SELECT r.id, r.is_relevant, r.exclusion_justification,
       date(p.published) AS published, p.headline, p.url,
       r.statement_no, r.speaker_name, r.organisation, r.actor_type,
       r.measure, r.stance, r.object, r.scope, r.frame, r.argument, r.quote_uk,
       r.confidence, r.model
FROM reviewed r JOIN publication p ON p.id = r.publication_id
ORDER BY p.published, r.publication_id, r.statement_no
"""

README = [
    ("Sheet", "Content"),
    ("reviewed", "Final dataset of the essay: one row per statement; is_relevant = 0 marks an "
     "article without statements (reason in exclusion_justification)."),
    ("id", "Row id, cited in the essay as 'id N'."),
    ("measure, stance, object, scope, frame", "Codes from the second-pass prompt "
     "(pipeline/prompts/second_pass_telegram.txt), checked and corrected by hand."),
    ("quote_uk", "Verbatim quote from the article (Ukrainian)."),
    ("model", "Model of the second pass that first extracted the row."),
    ("Source", "Suspilne (suspilne.media), articles mentioning Telegram, Nov 2019 – Nov 2026."),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-o", "--output", type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "reviewed.xlsx",
    )
    args = parser.parse_args(argv)

    with sqlite3.connect(DATABASE_URL.removeprefix("sqlite:///")) as con:
        cur = con.execute(QUERY)
        header = [d[0] for d in cur.description]
        rows = cur.fetchall()

    wb = Workbook()
    ws = wb.active
    ws.title = "reviewed"
    ws.append(header)
    for row in rows:
        ws.append(list(row))
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for i, name in enumerate(header, 1):
        wide = name in {"headline", "argument", "quote_uk", "exclusion_justification", "url"}
        ws.column_dimensions[get_column_letter(i)].width = 60 if wide else 16

    info = wb.create_sheet("readme")
    for line in README:
        info.append(line)
    info.column_dimensions["A"].width = 36
    info.column_dimensions["B"].width = 110

    args.output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.output)
    print(f"{len(rows)} rows -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
