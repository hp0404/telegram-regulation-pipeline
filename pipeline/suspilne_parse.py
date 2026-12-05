"""Step 4: parse the downloaded HTML and insert the articles into the `publication` table.

From each article page only the main article is taken: headline, date, authors and body text
(not the related articles loaded further down). Articles already in the database
(source + article ID) are skipped, so the step can be rerun after every download.

    uv run python pipeline/suspilne_parse.py \
        --search data/raw/search_results.json
"""

import argparse
import gzip
import html as htmllib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Tag
from sqlalchemy import select

from database import Publication, Session, create_all
from suspilne_download import DATA_DIR, article_id

logger = logging.getLogger(__name__)

SOURCE = "suspilne"
BODY_TAGS = ["p", "h2", "h3", "h4", "li", "blockquote"]
# "Read also" boxes, the Google source promo and embeds inside the body container
BODY_NOISE = "aside, [class*='read-m'], script, style, iframe, figure, noscript"


def news_article_ld(soup: BeautifulSoup) -> dict[str, Any]:
    """First NewsArticle object in the page's JSON-LD, or {}."""
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            data = json.loads(script.string or "")
        except json.JSONDecodeError:
            continue
        items = data.get("@graph", [data]) if isinstance(data, dict) else data
        for item in items if isinstance(items, list) else []:
            if isinstance(item, dict) and item.get("@type") in ("NewsArticle", "Article"):
                return item
    return {}


def meta(soup: BeautifulSoup, key: str, attr: str = "property") -> str:
    """Content of the first matching <meta>, or ''."""
    tag = soup.select_one(f'meta[{attr}="{key}"]')
    return str(tag.get("content", "")) if tag else ""


def extract_body(soup: BeautifulSoup) -> str:
    """Paragraph text of the main article body, without related-article boxes."""
    container = soup.select_one("div.c-art-c__c")
    if not isinstance(container, Tag):
        return ""
    for junk in container.select(BODY_NOISE):
        junk.decompose()
    parts = (
        el.get_text(" ", strip=True)
        for el in container.find_all(BODY_TAGS)
        if el.find_parent(BODY_TAGS) is None
    )
    return "\n\n".join(p for p in parts if p)


def parse_article(html: str) -> dict[str, Any]:
    """URL, ID, date, headline, authors and text of the page's main article only."""
    soup = BeautifulSoup(html, "lxml")
    ld = news_article_ld(soup)
    canonical = soup.select_one("link[rel=canonical]")
    url = str(canonical.get("href", "")) if canonical else ""
    h1 = soup.select_one("h1")
    authors = [
        htmllib.unescape(a.get("name", "")) for a in ld.get("author", []) if isinstance(a, dict)
    ]
    if not authors and meta(soup, "author", "name"):
        authors = [meta(soup, "author", "name")]
    return {
        "url": url,
        "article_id": article_id(url),
        "published": ld.get("datePublished") or meta(soup, "article:published_time"),
        # JSON-LD strings keep HTML entities (&#039;)
        "headline": htmllib.unescape(ld.get("headline", ""))
        or (h1.get_text(" ", strip=True) if h1 else ""),
        "authors": authors,
        "text": extract_body(soup),
    }


def search_queries(path: Path | None) -> dict[str, list[str]]:
    """Article ID -> the search queries that found it."""
    if path is None:
        return {}
    posts = json.loads(path.read_text(encoding="utf-8"))["posts"]
    return {article_id(p["href"]): p.get("queries", []) for p in posts}


def to_publication(record: dict[str, Any], queries: list[str]) -> Publication:
    """A parsed article as a `publication` row."""
    published = record["published"]
    return Publication(
        source=SOURCE,
        external_id=record["article_id"],
        url=record["url"],
        published=datetime.fromisoformat(published) if published else None,
        headline=record["headline"],
        authors=record["authors"],
        text=record["text"],
        language="uk",
        search_queries=queries,
    )


def main(argv: list[str] | None = None) -> int:
    """Insert every saved article that is not in the database yet."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--html-dir", type=Path, default=DATA_DIR / "html" / "by_id")
    parser.add_argument("--search", type=Path, help="search_results.json, to store the queries")
    parser.add_argument("--ids", type=Path, help="only these article IDs (one per line)")
    parser.add_argument("--limit", type=int, default=0, help="insert at most N new articles")
    args = parser.parse_args(argv)

    create_all()
    queries = search_queries(args.search)
    files = sorted(args.html_dir.glob("*.html.gz"))
    if args.ids:
        wanted = set(args.ids.read_text(encoding="utf-8").split())
        files = [f for f in files if f.name.removesuffix(".html.gz") in wanted]
    with Session() as session:
        existing = set(
            session.scalars(select(Publication.external_id).where(Publication.source == SOURCE))
        )
    files = [f for f in files if f.name.removesuffix(".html.gz") not in existing]
    if args.limit:
        files = files[: args.limit]
    logger.info(
        "%d new HTML files in %s (%d already in the database)",
        len(files),
        args.html_dir,
        len(existing),
    )

    added = empty = skipped = 0
    with Session() as session:
        for i, path in enumerate(files, 1):
            aid = path.name.removesuffix(".html.gz")
            try:
                record = parse_article(gzip.decompress(path.read_bytes()).decode("utf-8"))
            except (OSError, EOFError, UnicodeDecodeError) as e:
                # e.g. a file still being written by a running download: next run picks it up
                skipped += 1
                logger.warning("%s: unreadable (%s), skipped", path.name, e)
                continue
            if record["article_id"] != aid:  # redirected or odd canonical URL
                logger.warning(
                    "%s: canonical URL %r, using the file's ID", path.name, record["url"]
                )
                record["article_id"] = aid
            if not record["text"]:
                empty += 1
                logger.warning("%s: empty text", path.name)
            session.add(to_publication(record, queries.get(aid, [])))
            added += 1
            if i % 500 == 0:
                session.commit()
                logger.info("%d/%d parsed", i, len(files))
        session.commit()
    logger.info(
        "Done: %d articles added (%d with empty text), %d unreadable skipped",
        added,
        empty,
        skipped,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
