"""Step 2: download the raw HTML of the articles in the search results, optionally one year only.

Pages are saved gzip-compressed as <html-dir>/<article_id>.html.gz; pages already saved are
skipped, so the script can be stopped and restarted, and several years can run in parallel
(run_pipeline.sh starts one process per year).

    uv run python pipeline/suspilne_download.py \
        data/raw/search_results.json --year 2026
"""

import argparse
import gzip
import json
import logging
import random
import re
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

BASE = "https://suspilne.media"
DATA_DIR = Path(__file__).resolve().parents[1] / "data/raw/suspilne"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "uk-UA,uk;q=0.9,en-US;q=0.8,en;q=0.7",
}
ARTICLE_ID_RE = re.compile(r"/(\d+)-[^/]*/?$")  # 2019-20 articles have 4-digit IDs
MONTH_NAMES = (
    "січня лютого березня квітня травня червня липня серпня вересня жовтня листопада грудня"
)
MONTHS: dict[str, int] = {name: number for number, name in enumerate(MONTH_NAMES.split(), 1)}
SEARCH_TIME_RE = re.compile(r"(\d{1,2}) (\w+)(?: (\d{4}))?, (\d{1,2}):(\d{2})")


class ChallengeError(RuntimeError):
    """The site answered with a Cloudflare challenge instead of content."""


def article_id(url: str) -> str:
    """Numeric article ID from an article URL, or '' if there is none."""
    m = ARTICLE_ID_RE.search(url)
    return m.group(1) if m else ""


def search_time(value: str, year: int) -> str:
    """'31 жовтня, 09:49' / '29 серпня 2024, 14:18' -> ISO; no year means `year`."""
    m = SEARCH_TIME_RE.match(value)
    if not m or m[2] not in MONTHS:
        return ""
    return datetime(int(m[3] or year), MONTHS[m[2]], int(m[1]), int(m[4]), int(m[5])).isoformat()


def is_challenge(html: str) -> bool:
    """True if the HTML is a Cloudflare challenge page."""
    head = html[:5000]
    return "Just a moment" in head or "cf-chl" in head


def make_session() -> requests.Session:
    """Session with browser-like headers and retries on 429/5xx."""
    session = requests.Session()
    session.headers.update(HEADERS)
    retry = Retry(
        total=4,
        backoff_factor=2,
        status_forcelist=(429, 500, 502, 503, 504),
        respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def read_search(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Posts of a search-results JSON and the year it was fetched (for dates without a year)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    fetched = data.get("meta", {}).get("fetched_at", "")
    return data["posts"], int(fetched[:4]) if fetched else date.today().year


def select_posts(
    posts: list[dict[str, Any]], fetched_year: int, queries: list[str], year: int | None
) -> list[dict[str, Any]]:
    """Posts found by any of `queries` (all if empty), in `year` if given, newest first."""
    selected = []
    for post in posts:
        if queries and not set(queries) & set(post.get("queries", [])):
            continue
        published = search_time(post.get("publishTime", ""), fetched_year)
        if year and not published.startswith(str(year)):
            continue
        selected.append({**post, "published": published})
    return sorted(selected, key=lambda p: p["published"], reverse=True)


def download(
    session: requests.Session,
    url: str,
    path: Path,
    delay: tuple[float, float],
    timeout: float,
) -> int:
    """Fetch one page and save it as .html.gz; returns the number of bytes."""
    r = session.get(url, timeout=timeout)
    time.sleep(random.uniform(*delay))
    if is_challenge(r.text):
        raise ChallengeError(f"Cloudflare challenge at {url} (HTTP {r.status_code})")
    r.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(r.content))
    tmp.replace(path)  # never leave a half-written .html.gz behind
    return len(r.content)


def main(argv: list[str] | None = None) -> int:
    """Download every selected article that has no saved HTML yet."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("search", type=Path, help="search_results.json from suspilne_search.py")
    parser.add_argument("--year", type=int, help="only articles published in this year")
    parser.add_argument(
        "--query",
        action="append",
        default=None,
        help="only posts found by this query (repeatable; default: телеграм)",
    )
    parser.add_argument("--html-dir", type=Path, default=DATA_DIR / "html" / "by_id")
    parser.add_argument("--limit", type=int, default=0, help="download at most N new pages")
    parser.add_argument("--min-delay", type=float, default=1.0)
    parser.add_argument("--max-delay", type=float, default=3.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)

    posts, fetched_year = read_search(args.search)
    selected = select_posts(posts, fetched_year, args.query or ["телеграм"], args.year)
    todo = [
        p for p in selected if not (args.html_dir / f"{article_id(p['href'])}.html.gz").exists()
    ]
    if args.limit:
        todo = todo[: args.limit]
    logger.info(
        "%s: %d articles selected, %d already saved, %d to download",
        args.year or "all years",
        len(selected),
        len(selected) - len(todo),
        len(todo),
    )

    session = make_session()
    delay = (args.min_delay, args.max_delay)
    errors = 0
    for i, post in enumerate(todo, 1):
        url = post["href"]
        path = args.html_dir / f"{article_id(url)}.html.gz"
        try:
            size = download(session, url, path, delay, args.timeout)
        except ChallengeError as e:
            logger.error("STOP: %s", e)
            return 2
        except requests.RequestException as e:
            errors += 1
            logger.error("[%d/%d] %s: %s", i, len(todo), url, e)
            continue
        logger.info("[%d/%d] %s %7d bytes  %s", i, len(todo), post["published"][:10], size, url)
    logger.info("Done: %d downloaded, %d errors", len(todo) - errors, errors)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
