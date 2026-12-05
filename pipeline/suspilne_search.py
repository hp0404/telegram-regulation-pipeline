"""Step 1: collect every Suspilne site-search result for one or more queries into one JSON file."""

import argparse
import json
import logging
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from suspilne_download import BASE, article_id, make_session

logger = logging.getLogger(__name__)

SEARCH_URL = f"{BASE}/ajax/posts/search/"
SEARCH_HEADERS = {
    "Accept": "application/json",
    "X-Requested-With": "XMLHttpRequest",
    "Referer": f"{BASE}/",
}
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data/raw/suspilne/search_results.json"


def search_page(
    session: requests.Session, query: str, page: int, timeout: float
) -> list[dict[str, Any]]:
    """Posts on one search results page ([] past the last page)."""
    r = session.get(
        SEARCH_URL,
        params={"query": query, "page": page},
        headers=SEARCH_HEADERS,
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json().get("posts", [])


def search_all(
    session: requests.Session,
    query: str,
    delay: tuple[float, float],
    timeout: float,
    max_pages: int,
) -> list[dict[str, Any]]:
    """All posts for a query, page after page until an empty page."""
    posts: list[dict[str, Any]] = []
    page = 1
    while not max_pages or page <= max_pages:
        try:
            batch = search_page(session, query, page, timeout)
        except requests.RequestException as e:
            if page == 1:
                raise
            # the site answers 500 past its deepest search page
            logger.warning("%r page %d failed, treating it as the end: %s", query, page, e)
            break
        if not batch:
            break
        posts.extend(batch)
        logger.info(
            "%r page %d: %d posts (%s … %s)",
            query,
            page,
            len(batch),
            batch[0].get("publishTime"),
            batch[-1].get("publishTime"),
        )
        page += 1
        time.sleep(random.uniform(*delay))
    logger.info("%r: %d posts on %d pages", query, len(posts), page - 1)
    return posts


def merge(results: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """One record per article URL, with every query that found it."""
    merged: dict[str, dict[str, Any]] = {}
    for query, posts in results.items():
        for post in posts:
            record = merged.setdefault(
                post["href"], {"article_id": article_id(post["href"]), **post, "queries": []}
            )
            record["queries"].append(query)
    return list(merged.values())


def write_json(path: Path, results: dict[str, list[dict[str, Any]]]) -> None:
    """Write {meta, posts} for the queries finished so far."""
    posts = merge(results)
    data = {
        "meta": {
            "source": SEARCH_URL,
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "queries": {q: len(p) for q, p in results.items()},
            "unique_posts": len(posts),
        },
        "posts": posts,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info("%d unique posts -> %s", len(posts), path)


def main(argv: list[str] | None = None) -> int:
    """Run every query and write {meta, posts} as JSON."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="+", help="search terms, e.g. телеграм telegram")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-pages", type=int, default=0, help="per query; 0 = all")
    parser.add_argument("--min-delay", type=float, default=1.0)
    parser.add_argument("--max-delay", type=float, default=2.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)

    session = make_session()
    delay = (args.min_delay, args.max_delay)
    results: dict[str, list[dict[str, Any]]] = {}
    for query in args.queries:
        results[query] = search_all(session, query, delay, args.timeout, args.max_pages)
        write_json(args.output, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
