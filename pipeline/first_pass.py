"""Step 5, first-pass relevance: does an article discuss governing (banning/regulating) Telegram?

Takes every `publication` without a first-pass annotation for the project (newest first),
asks the model, validates the answer with pydantic (types, ranges, the evidence sentence must
occur in the article), retries invalid answers and writes one `first_pass_annotation` row
per publication. Raw answers are also cached as <cache-dir>/<source>_<id>.json, so a crash
between the API call and the database write costs nothing.

    uv run --env-file .env python pipeline/first_pass.py --limit 20
"""

import argparse
import asyncio
import logging
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator
from sqlalchemy import select

from database import PROJECT, FirstPassAnnotation, Publication, Session, create_all
from llm_common import (
    PROVIDERS,
    ROOT,
    NonEmptyStr,
    TokenBudget,
    call_structured,
    default_cache,
    grounded,
    make_client,
    prompt_sha,
    provider_model,
    publication_article,
    read_cache,
    read_ids,
    read_prompt,
    setup_logging,
)

logger = logging.getLogger(__name__)

PROMPT_FILE = "first_pass_telegram.txt"
DEFAULT_MODEL = "google/gemma-4-31b-it"


class FirstPassResult(BaseModel):
    is_relevant: bool = Field(
        ..., description="Whether the article discusses governing Telegram (ban/regulation)"
    )
    confidence: int = Field(..., ge=1, le=10, description="Confidence score 1-10")
    evidence: str = Field(
        ...,
        description="One verbatim sentence from the article that decides relevance; "
        "empty string if not relevant",
    )
    justification: NonEmptyStr = Field(
        ..., description="Brief English explanation citing the evidence"
    )

    @field_validator("evidence")
    @classmethod
    def evidence_in_article(cls, value: str, info: ValidationInfo) -> str:
        """A non-empty evidence sentence must be copied from the article."""
        value = value.strip()
        return grounded(value, info) if value else value

    @model_validator(mode="after")
    def evidence_matches_decision(self) -> Self:
        """Relevant → evidence required; not relevant → no evidence."""
        if self.is_relevant and not self.evidence:
            raise ValueError("is_relevant=true needs a verbatim evidence sentence")
        if not self.is_relevant and self.evidence:
            self.evidence = ""
        return self


def pending(source: str | None, ids: set[str] | None, limit: int) -> list[dict[str, Any]]:
    """Publications without a first-pass annotation for the project, newest first."""
    done = select(FirstPassAnnotation.publication_id).where(FirstPassAnnotation.project == PROJECT)
    query = select(Publication).where(Publication.id.not_in(done))
    if source:
        query = query.where(Publication.source == source)
    query = query.order_by(Publication.published.desc().nulls_last(), Publication.id)
    with Session() as session:
        articles = [publication_article(p) for p in session.scalars(query)]
    if ids is not None:
        articles = [a for a in articles if a["article_id"] in ids]
    return articles[:limit] if limit else articles


def save(article: dict[str, Any], result: FirstPassResult, model: str, sha: str) -> None:
    """Write one first-pass row, unless the publication already has one (never twice)."""
    with Session() as session:
        if session.scalar(
            select(FirstPassAnnotation.id).where(
                FirstPassAnnotation.publication_id == article["id"],
                FirstPassAnnotation.project == PROJECT,
            )
        ):
            logger.warning("%s already annotated, not saved again", article["key"])
            return
        session.add(
            FirstPassAnnotation(
                publication_id=article["id"],
                project=PROJECT,
                is_relevant=result.is_relevant,
                confidence=result.confidence,
                evidence=result.evidence or None,
                justification=result.justification,
                model=model,
                prompt_sha=sha,
            )
        )
        session.commit()


async def run(args: argparse.Namespace) -> int:
    """Annotate pending publications; cached answers are written without a new API call."""
    create_all()
    args.model = provider_model(args.provider, args.model)
    todo = pending(args.source, read_ids(args.ids), args.limit)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    system_prompt = read_prompt(PROMPT_FILE)
    sha = prompt_sha(system_prompt)
    logger.info("%d publications to annotate with %s (prompt %s)", len(todo), args.model, sha)

    client = make_client(args.provider)
    budget = TokenBudget(args.max_tokens)
    semaphore = asyncio.Semaphore(args.concurrency)
    counts = {"done": 0, "relevant": 0, "failed": 0, "skipped": 0}

    async def one(article: dict[str, Any]) -> None:
        cache_file = args.cache_dir / f"{article['key']}.json"
        result = read_cache(cache_file, FirstPassResult, article)
        if result is None:
            async with semaphore:
                result = await call_structured(
                    client,
                    args.model,
                    system_prompt,
                    article,
                    FirstPassResult,
                    cache_file,
                    budget,
                    timeout=120.0,
                    attempts=args.attempts,
                    max_output_tokens=args.max_output_tokens,
                )
        if result is None:
            # not sent after the token budget was reached: picked up by the next run
            counts["skipped" if budget.stop.is_set() else "failed"] += 1
            return
        counts["done"] += 1
        save(article, result, args.model, sha)
        counts["relevant"] += result.is_relevant
        logger.info(
            "[%d/%d] %s %s relevant=%s conf=%d",
            counts["done"],
            len(todo),
            article["published"][:10],
            article["key"],
            result.is_relevant,
            result.confidence,
        )

    await asyncio.gather(*(one(a) for a in todo))
    logger.info(
        "Done: %d annotated, %d relevant, %d failed, %d skipped (budget); tokens: %d",
        counts["done"],
        counts["relevant"],
        counts["failed"],
        counts["skipped"],
        budget.used,
    )
    return 1 if counts["failed"] or counts["skipped"] else 0


def main(argv: list[str] | None = None) -> int:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", help="only this source (suspilne, hf, …); default all")
    parser.add_argument("--cache-dir", type=Path, default=default_cache("first_pass"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--provider", choices=PROVIDERS, default="openrouter")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--attempts", type=int, default=3, help="tries per article")
    parser.add_argument("--max-output-tokens", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=0, help="annotate at most N new articles")
    parser.add_argument("--ids", type=Path, help="only these article IDs/URLs (one per line)")
    parser.add_argument("--max-tokens", type=int, default=0, help="token budget; 0 = no cap")
    args = parser.parse_args(argv)
    setup_logging(ROOT / "logs" / "first_pass.log")
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
