"""Step 6, second pass: who says what about governing Telegram (statements for DNA).

Takes publications the first pass marked relevant (optionally above a confidence threshold)
that have no second-pass rows yet, newest first. Every answer is validated with pydantic:
closed Literal lists, required non-empty text, verbatim quotes that occur in the article,
consistent fields (see the validators); invalid answers are retried. The result is written to
`second_pass_annotation`, one row per statement (or one is_relevant=False row). Raw answers
are cached as <cache-dir>/<source>_<id>.json. `--export` writes the statements as CSV.

    uv run --env-file .env python pipeline/second_pass.py --source suspilne
    uv run python pipeline/second_pass.py --no-run --export statements.csv
"""

import argparse
import asyncio
import csv
import logging
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator
from sqlalchemy import select

from database import (
    PROJECT,
    FirstPassAnnotation,
    Publication,
    SecondPassAnnotation,
    Session,
    create_all,
)
from llm_common import (
    PROVIDERS,
    ROOT,
    NonEmptyStr,
    OptionalStr,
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

PROMPT_FILE = "second_pass_telegram.txt"
DEFAULT_MODEL = "openai/gpt-6-luna"

# Closed lists: the single source of truth, mirrored in prompts/second_pass_telegram.txt
ActorType = Literal[
    "President & Office of the President",
    "Cabinet & ministries",
    "Verkhovna Rada (MP, committee, ТСК)",
    "NSDC & Centre for Countering Disinformation",
    "security services & military (SBU, HUR, army)",
    "police & prosecutors",
    "regulators (e.g. National Council on TV and Radio)",
    "courts",
    "local & regional authorities",
    "media & journalists",
    "civil society & NGOs",
    "experts & academics",
    "Telegram channel owners & bloggers",
    "Telegram / Pavel Durov",
    "polling organisation / public",
    "foreign actor",
    "journalist / editorial",
    "other / unclear",
]
Measure = Literal[
    "full ban",
    "restriction for state bodies",
    "channel transparency",
    "platform obligations",
    "blocking individual channels",
    "user deanonymisation",
    "media literacy & alternatives",
    "no action",
    "problem diagnosis",
]
Stance = Literal["support", "oppose", "conditional", "neutral report"]
Object = Literal["conduct", "control", "both", "unclear"]
Scope = Literal["Telegram only", "all platforms", "unclear"]
Frame = Literal[
    "national security & Russia",
    "disinformation & information war",
    "crime & safety",
    "free speech & rights",
    "infrastructure & dependence",
    "other",
]

# Actor types that may legitimately come without a person or organisation name
NAMELESS_ACTORS = {"journalist / editorial", "polling organisation / public", "other / unclear"}


class Statement(BaseModel):
    speaker_name: OptionalStr = Field(..., description="Person as named in the text, or null")
    organisation: OptionalStr = Field(..., description="Organisation as in the text, or null")
    actor_type: ActorType
    measure: Measure
    stance: Stance
    object: Object
    scope: Scope
    frame: Frame
    argument: NonEmptyStr = Field(..., description="One English sentence: why the actor holds it")
    quote_uk: NonEmptyStr = Field(..., description="Verbatim quote from the article (Ukrainian)")
    confidence: int = Field(..., ge=1, le=10)

    @field_validator("speaker_name", "organisation")
    @classmethod
    def empty_to_none(cls, value: str | None) -> str | None:
        """'' and 'null'-like strings mean unknown."""
        return None if value is None or value.lower() in {"", "null", "none", "n/a"} else value

    @field_validator("quote_uk")
    @classmethod
    def quote_in_article(cls, value: str, info: ValidationInfo) -> str:
        """The quote must be copied from the article."""
        return grounded(value, info)

    @model_validator(mode="after")
    def has_speaker(self) -> Self:
        """A statement needs a person or an organisation, except for nameless actor types."""
        if not (self.speaker_name or self.organisation or self.actor_type in NAMELESS_ACTORS):
            raise ValueError("a statement needs a speaker_name or an organisation")
        return self


class ArticleAnnotation(BaseModel):
    is_relevant: bool
    exclusion_explanation: OptionalStr = Field(..., description="Why not relevant, else null")
    statements: list[Statement]

    @model_validator(mode="after")
    def consistent(self) -> Self:
        """Relevant ⇔ at least one statement; duplicates (actor + measure + stance) are merged."""
        if self.is_relevant and not self.statements:
            raise ValueError("is_relevant=true needs at least one statement")
        if not self.is_relevant:
            if self.statements:
                raise ValueError("is_relevant=false must have no statements")
            if not self.exclusion_explanation:
                raise ValueError("is_relevant=false needs an exclusion_explanation")
        else:
            self.exclusion_explanation = None
        # one statement per actor + measure + stance: keep the most confident duplicate
        best: dict[tuple[str, str, str], Statement] = {}
        for st in self.statements:
            who = (st.speaker_name or st.organisation or st.actor_type, st.measure, st.stance)
            if who not in best or st.confidence > best[who].confidence:
                best[who] = st
        self.statements = [st for st in self.statements if best.get(self._key(st)) is st]
        return self

    @staticmethod
    def _key(st: Statement) -> tuple[str, str, str]:
        return (st.speaker_name or st.organisation or st.actor_type, st.measure, st.stance)


STATEMENT_COLUMNS = [
    "publication_id",
    "source",
    "external_id",
    "published",
    "url",
    "headline",
    "statement_no",
    *Statement.model_fields,
]


def pending(
    source: str | None, ids: set[str] | None, min_confidence: int, limit: int
) -> list[dict[str, Any]]:
    """First-pass relevant publications without second-pass rows, newest first."""
    relevant = select(FirstPassAnnotation.publication_id).where(
        FirstPassAnnotation.project == PROJECT,
        FirstPassAnnotation.is_relevant.is_(True),
        FirstPassAnnotation.confidence >= min_confidence,
    )
    done = select(SecondPassAnnotation.publication_id).where(
        SecondPassAnnotation.project == PROJECT
    )
    query = select(Publication).where(Publication.id.in_(relevant), Publication.id.not_in(done))
    if source:
        query = query.where(Publication.source == source)
    query = query.order_by(Publication.published.desc().nulls_last(), Publication.id)
    with Session() as session:
        articles = [publication_article(p) for p in session.scalars(query)]
    if ids is not None:
        articles = [a for a in articles if a["article_id"] in ids]
    return articles[:limit] if limit else articles


def save(article: dict[str, Any], result: ArticleAnnotation, model: str, sha: str) -> None:
    """One row per statement, or one is_relevant=False row; all or nothing, never twice."""
    common = {
        "publication_id": article["id"],
        "project": PROJECT,
        "model": model,
        "prompt_sha": sha,
    }
    with Session() as session:
        if session.scalar(
            select(SecondPassAnnotation.id).where(
                SecondPassAnnotation.publication_id == article["id"],
                SecondPassAnnotation.project == PROJECT,
            )
        ):
            logger.warning("%s already annotated, not saved again", article["key"])
            return
        if not result.is_relevant:
            session.add(
                SecondPassAnnotation(
                    **common,
                    statement_no=0,
                    is_relevant=False,
                    exclusion_justification=result.exclusion_explanation,
                )
            )
        for no, st in enumerate(result.statements, 1):
            session.add(
                SecondPassAnnotation(
                    **common, is_relevant=True, statement_no=no, **st.model_dump()
                )
            )
        session.commit()


def export_csv(path: Path) -> int:
    """All statements joined with their publication, one row each."""
    query = (
        select(SecondPassAnnotation, Publication)
        .join(Publication)
        .where(SecondPassAnnotation.project == PROJECT, SecondPassAnnotation.is_relevant.is_(True))
        .order_by(Publication.published, SecondPassAnnotation.statement_no)
    )
    with Session() as session, path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=STATEMENT_COLUMNS)
        writer.writeheader()
        n = 0
        for st, pub in session.execute(query):
            row = {c: getattr(st, c) for c in Statement.model_fields}
            writer.writerow(
                {
                    "publication_id": pub.id,
                    "source": pub.source,
                    "external_id": pub.external_id,
                    "published": pub.published.date().isoformat() if pub.published else "",
                    "url": pub.url,
                    "headline": pub.headline,
                    "statement_no": st.statement_no,
                    **row,
                }
            )
            n += 1
    logger.info("%d statements -> %s", n, path)
    return n


async def run(args: argparse.Namespace) -> int:
    """Annotate pending publications; cached answers are written without a new API call."""
    create_all()
    args.model = provider_model(args.provider, args.model)
    todo = pending(args.source, read_ids(args.ids), args.min_confidence, args.limit)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    system_prompt = read_prompt(PROMPT_FILE)
    sha = prompt_sha(system_prompt)
    logger.info("%d publications to annotate with %s (prompt %s)", len(todo), args.model, sha)

    client = make_client(args.provider)
    budget = TokenBudget(args.max_tokens)
    semaphore = asyncio.Semaphore(args.concurrency)
    counts = {"done": 0, "statements": 0, "failed": 0, "skipped": 0}

    async def one(article: dict[str, Any]) -> None:
        cache_file = args.cache_dir / f"{article['key']}.json"
        result = read_cache(cache_file, ArticleAnnotation, article)
        if result is None:
            async with semaphore:
                result = await call_structured(
                    client,
                    args.model,
                    system_prompt,
                    article,
                    ArticleAnnotation,
                    cache_file,
                    budget,
                    timeout=300.0,
                    attempts=args.attempts,
                    max_output_tokens=args.max_output_tokens,
                )
        if result is None:
            # not sent after the token budget was reached: picked up by the next run
            counts["skipped" if budget.stop.is_set() else "failed"] += 1
            return
        counts["done"] += 1
        save(article, result, args.model, sha)
        counts["statements"] += len(result.statements)
        logger.info(
            "[%d/%d] %s %s relevant=%s statements=%d",
            counts["done"],
            len(todo),
            article["published"][:10],
            article["key"],
            result.is_relevant,
            len(result.statements),
        )

    await asyncio.gather(*(one(a) for a in todo))
    logger.info(
        "Done: %d annotated, %d statements, %d failed, %d skipped (budget); tokens: %d",
        counts["done"],
        counts["statements"],
        counts["failed"],
        counts["skipped"],
        budget.used,
    )
    return 1 if counts["failed"] or counts["skipped"] else 0


def main(argv: list[str] | None = None) -> int:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", help="only this source (suspilne, hf, …); default all")
    parser.add_argument("--min-confidence", type=int, default=1, help="first-pass threshold")
    parser.add_argument("--cache-dir", type=Path, default=default_cache("second_pass"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--provider", choices=PROVIDERS, default="openrouter")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--attempts", type=int, default=3, help="tries per article")
    parser.add_argument("--max-output-tokens", type=int, default=6000)
    parser.add_argument("--limit", type=int, default=0, help="annotate at most N publications")
    parser.add_argument("--ids", type=Path, help="only these article IDs/URLs (one per line)")
    parser.add_argument("--max-tokens", type=int, default=9_000_000, help="token budget")
    parser.add_argument("--export", type=Path, help="write all statements to this CSV")
    parser.add_argument("--no-run", action="store_true", help="only export, no annotation")
    args = parser.parse_args(argv)
    setup_logging(ROOT / "logs" / "second_pass.log")
    status = 0 if args.no_run else asyncio.run(run(args))
    if args.export:
        export_csv(args.export)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
