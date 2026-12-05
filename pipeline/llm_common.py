"""Shared helpers for both LLM passes: articles, cleaning, client, cache, token budget."""

import asyncio
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Annotated, Any

import openai
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    LengthFinishReasonError,
    PermissionDeniedError,
    RateLimitError,
)
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, StringConstraints, ValidationError, ValidationInfo

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
PROMPTS = ROOT / "prompts"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
MAX_CHARS = 20_000

# Lines that only advertise Suspilne's own social media or list networks
BOILERPLATE = re.compile(
    r"^.*(?:Читайте (?:нас|Суспільне[^\n]*?) у Telegram|Підписуйтесь[^\n]*Telegram"
    r"|Стежте за [^\n]*(?:Telegram|соцмереж))[^\n]*$"
    r"|^\s*Telegram \| [^\n]*$",
    re.IGNORECASE | re.MULTILINE,
)


# Required free text: stripped, never empty
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
OptionalStr = Annotated[str, StringConstraints(strip_whitespace=True)] | None

# Typographic variants the model may "normalise" when it copies a quote
QUOTE_CHARS = str.maketrans(
    {
        "’": "'",
        "ʼ": "'",
        "`": "'",
        "«": '"',
        "»": '"',
        "“": '"',
        "”": '"',
        "„": '"',
        "–": "-",
        "—": "-",
        "\u00a0": " ",
    }
)


SPACE_BEFORE_PUNCT = re.compile(r" ([,.;:!?)»])")


def normalize(text: str) -> str:
    """Unify quotes, apostrophes, dashes and whitespace, for verbatim checks.

    The parser joins inline elements with spaces ("законопроєкт , де" around a link); a model
    copies such a sentence correctly without the space, so spaces before punctuation are dropped.
    """
    return SPACE_BEFORE_PUNCT.sub(r"\1", " ".join(text.translate(QUOTE_CHARS).split()))


MIN_SIMILARITY = 0.9  # a quote may differ from the article by a word or two ("і" for "та")
MIN_ANCHOR = 15  # characters a quote must share with the article to locate the passage


def comparable(text: str) -> str:
    """normalize() without double quote marks (the model puts the full stop inside them)."""
    return normalize(text).replace('"', "")


def quote_found(quote: str, text: str) -> bool:
    """The quote occurs in the text, exactly or ≥ MIN_SIMILARITY similar at one place.

    The place is found by the longest start or end of the quote that occurs in the text; only
    that passage of the article is compared, never the article as a whole.
    """
    q = comparable(quote).rstrip(".,;:!?… ")
    t = comparable(text)
    if not q or q in t:
        return bool(q)
    for piece, from_end in ((q, False), (q[::-1], True)):
        haystack = t[::-1] if from_end else t
        n = max((i for i in range(MIN_ANCHOR, len(piece) + 1) if piece[:i] in haystack), default=0)
        if n:
            start = haystack.find(piece[:n])
            window = haystack[start : start + len(piece) + 10]
            if SequenceMatcher(None, piece, window[: len(piece)]).ratio() >= MIN_SIMILARITY:
                return True
    return False


def grounded(quote: str, info: ValidationInfo) -> str:
    """Field validator body: the quote must occur in the article (context["text"]), if given."""
    text = (info.context or {}).get("text")
    if text is not None and not quote_found(quote, text):
        raise ValueError("quote not found in the article")
    return quote


@dataclass
class TokenBudget:
    """Stops new requests once the total tokens reported by the API reach `limit` (0 = no cap)."""

    limit: int
    used: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    stop: asyncio.Event = field(default_factory=asyncio.Event)

    async def add(self, tokens: int) -> None:
        """Count tokens and raise the stop flag at the limit."""
        async with self.lock:
            self.used += max(0, tokens)
            if self.limit and self.used >= self.limit and not self.stop.is_set():
                self.stop.set()
                logger.warning("Token budget reached: %d >= %d.", self.used, self.limit)


def default_cache(name: str) -> Path:
    """.cache/<name> next to these scripts."""
    path = ROOT / ".cache" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def publication_article(pub: Any) -> dict[str, Any]:
    """A `publication` row as the dict the passes work with (key = cache file name)."""
    return {
        "key": f"{pub.source}_{pub.external_id}",
        "id": pub.id,
        "source": pub.source,
        "article_id": pub.external_id,
        "url": pub.url or "",
        "published": pub.published.isoformat() if pub.published else "",
        "headline": pub.headline or "",
        "text": pub.text or "",
    }


def prompt_sha(prompt: str) -> str:
    """Short hash of a prompt, stored with every annotation."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


def clean_text(text: str) -> str:
    """Remove social-media footers and NUL bytes, collapse blank lines, cap the length."""
    text = BOILERPLATE.sub("", text.replace("\x00", ""))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:MAX_CHARS]


def user_message(article: dict[str, Any]) -> str:
    """The article as the model sees it."""
    return (
        f"Date: {article['published'][:10]}\n"
        f"Headline: {article['headline']}\n\n"
        f"Text:\n{clean_text(article['text'])}"
    )


def read_prompt(name: str) -> str:
    """A prompt file from prompts/."""
    return (PROMPTS / name).read_text(encoding="utf-8")


PROVIDERS = ("openrouter", "openai")


def make_client(provider: str = "openrouter") -> openai.AsyncOpenAI:
    """OpenRouter client (OPENROUTER_API_KEY, the default) or the OpenAI API (OPENAI_API_KEY)."""
    if provider == "openai":
        return openai.AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return openai.AsyncOpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url=OPENROUTER_URL)


def provider_model(provider: str, model: str) -> str:
    """OpenRouter IDs carry the vendor ("openai/gpt-6-luna"); the OpenAI API wants "gpt-6-luna"."""
    return model.removeprefix("openai/") if provider == "openai" else model


def read_ids(path: Path | None) -> set[str] | None:
    """Article IDs (or URLs ending in an ID) from a text file, one per line."""
    if path is None:
        return None
    ids = set()
    for line in path.read_text(encoding="utf-8").split():
        m = re.search(r"/(\d{4,})-[^/]*/?$", line)
        ids.add(m.group(1) if m else line)
    return ids


def setup_logging(log_file: Path) -> None:
    """Log to stderr and to a file."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )


def article_context(article: dict[str, Any]) -> dict[str, str]:
    """Validation context: the headline and the text exactly as the model saw them."""
    return {"text": f"{article['headline']}\n{clean_text(article['text'])}"}


def read_cache[Result: BaseModel](
    path: Path, schema: type[Result], article: dict[str, Any]
) -> Result | None:
    """A cached result that still passes validation (incl. the quote check), else None."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))["result"]
        return schema.model_validate(data, context=article_context(article))
    except (ValidationError, ValueError, KeyError):
        logger.info("Cache %s invalid, removing.", path.name)
        path.unlink()
        return None


async def call_structured[Result: BaseModel](
    client: openai.AsyncOpenAI,
    model: str,
    system_prompt: str,
    article: dict[str, Any],
    schema: type[Result],
    cache_file: Path,
    budget: TokenBudget,
    timeout: float,
    attempts: int,
    max_output_tokens: int,
) -> Result | None:
    """Ask for `schema`, validate it with pydantic against the article, retry, cache.

    Two layers of validation: the JSON schema (closed Literal lists) is sent as a strict
    response format, and OpenRouter only routes to providers that support it
    (`require_parameters`); then the parsed object is validated again with the article as
    context, which runs the semantic checks (verbatim quotes, consistent fields). An answer
    that fails is not cached; the request is repeated up to `attempts` times. Output is capped
    at `max_output_tokens` (a model that loops is cut off and retried, not paid for 8k tokens);
    any other error counts as a failed attempt, so one article never stops a run.
    """
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message(article)},
    ]
    for attempt in range(1, attempts + 1):
        if budget.stop.is_set():
            return None
        try:
            completion = await client.with_options(
                timeout=timeout, max_retries=2
            ).chat.completions.parse(
                model=model,
                messages=messages,
                response_format=schema,
                max_completion_tokens=max_output_tokens,
                # OpenRouter: only providers that support the strict schema
                extra_body=(
                    {"provider": {"require_parameters": True}}
                    if "openrouter" in str(client.base_url)
                    else None
                ),
            )
        except ValidationError as e:  # the response did not match the schema
            logger.warning("%s attempt %d: schema error: %s", article["key"], attempt, _short(e))
            continue
        except LengthFinishReasonError as e:  # output cut off at max_output_tokens
            if e.completion.usage:
                await budget.add(e.completion.usage.total_tokens)
            logger.warning("%s attempt %d: output too long, cut off", article["key"], attempt)
            continue
        except (APITimeoutError, APIConnectionError, InternalServerError, RateLimitError) as e:
            logger.warning("%s attempt %d: %s", article["key"], attempt, type(e).__name__)
            continue
        except (AuthenticationError, PermissionDeniedError):
            budget.stop.set()  # a dead key or a used-up limit: stop the whole run
            logger.exception("%s: key rejected, stopping the run", article["key"])
            return None
        except Exception:  # anything else: log it, try again
            logger.exception("%s attempt %d: unexpected error", article["key"], attempt)
            continue
        usage = completion.usage
        await budget.add(usage.total_tokens if usage else 0)
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            logger.warning("%s attempt %d: no parsed result", article["key"], attempt)
            continue
        try:
            result = schema.model_validate(parsed.model_dump(), context=article_context(article))
        except ValidationError as e:
            logger.warning("%s attempt %d: invalid: %s", article["key"], attempt, _short(e))
            continue
        cache_file.write_text(
            json.dumps(
                {
                    "result": result.model_dump(),
                    "model": model,
                    "attempts": attempt,
                    "usage": usage.model_dump() if usage else None,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return result
    logger.error("%s: no valid answer after %d attempts", article["key"], attempts)
    return None


def _short(error: ValidationError) -> str:
    """The first validation errors in one line."""
    return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()[:3])
