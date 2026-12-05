#!/bin/sh
# The Suspilne pipeline after the search, step after step. Every step skips work that is
# already done, so the script can simply be run again after a failure or when new articles appear.
#
#   1 search (separate, run once by hand): suspilne_search.py телеграм telegram
#                                          -o $DATA/search/search_results.json
#   2 download    suspilne_download.py -> $DATA/html/by_id/<id>.html.gz (one process per year, in parallel)
#   3 schema      database.py          -> $DATA/telegram.db (three tables)
#   4 parse       suspilne_parse.py    -> table publication
#   5 first pass  first_pass.py        -> table first_pass_annotation   (needs OPENROUTER_API_KEY)
#   6 second pass second_pass.py       -> table second_pass_annotation  + $DATA/out/statements.csv
#
# Usage:  DATA=./data sh pipeline/run_pipeline.sh [first_step] [last_step]
#   e.g. "sh run_pipeline.sh 2 4" to only download and parse; "sh run_pipeline.sh 5" for the LLM passes.
# Extra arguments for the passes: FIRST_ARGS="--limit 10" SECOND_ARGS="--limit 10".
set -eu

CODE=$(cd "$(dirname "$0")" && pwd)
DATA=${DATA:-$CODE/../data}
FIRST=${1:-2}
LAST=${2:-6}
QUERIES=${QUERIES:-телеграм}  # step 2 downloads articles found by any of these, e.g. "телеграм telegram"
UV=${UV:-uv}
PY="$UV run --no-project --with requests --with beautifulsoup4 --with lxml --with sqlalchemy \
--with openai --with pydantic --with openpyxl python"
ENV_FILE=${ENV_FILE:-$CODE/../.env}
export DATABASE_URL=${DATABASE_URL:-sqlite:///$DATA/telegram.db}

SEARCH=$DATA/search/search_results.json
[ -f "$SEARCH" ] || { echo "no $SEARCH: run suspilne_search.py first" >&2; exit 1; }
mkdir -p "$DATA/html/by_id" "$DATA/logs" "$DATA/out"
cd "$CODE"
# one run at a time: a second start while one is running exits instead of doing the work twice
exec 9> "$DATA/pipeline.lock"
flock -n 9 || { echo "another run_pipeline.sh is running" >&2; exit 1; }
step() { [ "$FIRST" -le "$1" ] && [ "$1" -le "$LAST" ]; }
log() { echo "$(date '+%F %T') $*" | tee -a "$DATA/logs/pipeline.log"; }
# the database is only ever appended to; after each step that writes to it, a dated copy goes to backups/
backup() { $PY database.py --backup "$DATA/backups" | tee -a "$DATA/logs/pipeline.log"; }

if step 2; then
  YEARS=$($PY -c "
import json, sys
from suspilne_download import read_search, select_posts
posts, year = read_search(__import__('pathlib').Path(sys.argv[1]))
print(' '.join(sorted({p['published'][:4] for p in select_posts(posts, year, sys.argv[2:], None) if p['published']})))
" "$SEARCH" $QUERIES)
  QUERY_ARGS=""
  for Q in $QUERIES; do QUERY_ARGS="$QUERY_ARGS --query $Q"; done
  log "2 download ($QUERIES), one process per year: $YEARS"
  PIDS=""
  for Y in $YEARS; do
    # shellcheck disable=SC2086
    $PY suspilne_download.py "$SEARCH" --year "$Y" $QUERY_ARGS \
      --html-dir "$DATA/html/by_id" 2>> "$DATA/logs/download_$Y.log" &
    PIDS="$PIDS $!"
  done
  FAILED=0
  for PID in $PIDS; do wait "$PID" || FAILED=$((FAILED + 1)); done
  log "2 download finished, $FAILED year(s) with errors (see logs/download_YYYY.log)"
fi

if step 3; then
  log "3 schema: $DATABASE_URL"
  $PY database.py
fi

if step 4; then
  log "4 parse"
  $PY suspilne_parse.py --html-dir "$DATA/html/by_id" --search "$SEARCH" 2>> "$DATA/logs/parse.log"
  backup
fi

if step 5; then
  log "5 first pass"
  # shellcheck disable=SC2086
  $UV run --env-file "$ENV_FILE" --no-project --with sqlalchemy --with openai --with pydantic \
    python first_pass.py --source suspilne --cache-dir "$DATA/llm/first_pass" ${FIRST_ARGS:-}
  backup
fi

if step 6; then
  log "6 second pass"
  # shellcheck disable=SC2086
  $UV run --env-file "$ENV_FILE" --no-project --with sqlalchemy --with openai --with pydantic \
    python second_pass.py --source suspilne --cache-dir "$DATA/llm/second_pass" \
    --export "$DATA/out/statements.csv" ${SECOND_ARGS:-}
  backup
  log "review workbook"
  $PY export_xlsx.py
fi
log "done (steps $FIRST-$LAST)"
