# Telegram regulation in Ukraine: data pipeline

Materials for a study essay in the seminar **Cybersecurity and Emerging Technologies: Threats, Actors, and Governance** (MPS, University of Hamburg / IFSH, winter term 2026/27). The essay asks how Ukrainian actors frame the governance of Telegram: as a problem of the platform's *conduct* to be regulated, or of *control* by a hostile state to be removed.

This repository holds only what the essay's method section describes: the code, the two LLM prompts and the final dataset. The essay text and the article database are not included.

## Contents

| Path | What it is |
|---|---|
| `pipeline/suspilne_search.py` | 1. search suspilne.media for articles mentioning Telegram |
| `pipeline/suspilne_download.py` | 2. download the articles found |
| `pipeline/database.py` | 3. SQLite schema (`publication`, `first_pass_annotation`, `second_pass_annotation`, `reviewed`) |
| `pipeline/suspilne_parse.py` | 4. parse the articles into `publication` |
| `pipeline/first_pass.py` | 5. LLM first pass: is the article relevant? (default model `google/gemma-4-31b-it`) |
| `pipeline/second_pass.py` | 6. LLM second pass: extract coded statements (default model `openai/gpt-6-luna`) |
| `pipeline/llm_common.py` | shared helpers for both passes (client, cache, retries) |
| `pipeline/run_pipeline.sh` | runs steps 2–6 in order |
| `pipeline/prompts/` | the prompts of the first and second pass (the second-pass prompt is the codebook) |
| `pipeline/export_reviewed.py` | exports the final table `reviewed` to Excel |
| `data/reviewed.xlsx` | **the final dataset** used in the essay |

## The dataset

`data/reviewed.xlsx` has one row per statement: one actor taking one stance on one measure in one article, with the verbatim quote (Ukrainian), the article's date, headline and URL. Rows with `is_relevant = 0` are articles the review excluded, with the reason. The `id` column is the row id the essay cites as "id N".

Every row of the second pass was checked and corrected by hand, with model assistance (the `model` column names the review: `codex-review`, `claude-opus-5-5-review`; `gpt-6-luna` = second-pass row kept as it was). This review was manual, so no script produces the table.

Source: Suspilne (suspilne.media), articles mentioning Telegram, November 2019 – November 2026. Quotes are short excerpts from these public news articles; the articles themselves belong to Suspilne.

## Running the pipeline

Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/). The LLM passes need an OpenRouter key in `.env` (`OPENROUTER_API_KEY=…`; or `OPENAI_API_KEY` with `--provider openai`).

```sh
uv run python pipeline/suspilne_search.py телеграм telegram -o data/search/search_results.json
DATA=./data sh pipeline/run_pipeline.sh 2 6   # uses flock (Linux)
uv run python pipeline/export_reviewed.py
```
