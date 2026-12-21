#!/bin/sh
# Dev sandbox overnight run: Tom and Maya on stg-base-tom-maya-meet (shared market/cafe days,
# chat cooldown and emotion set in utils.py). Saves every sim hour (360 steps); up to 3 sim days.
#   sh scripts/dev/overnight_tom_maya.sh [run-name] [hours] [from-run] [news]   (from-run resumes a saved run;
#   news: scheduled town news told as whispers, e.g. ../../scripts/dev/tom_maya_news.jsonl)
cd "$(dirname "$0")/../../reverie/backend_server" || exit 1
NAME=${1:-tom-maya-night}; HOURS=${2:-72}; FROM=${3:-stg-base-tom-maya-meet}; export DEV_NEWS=${4:-}
PY="${PY:-../../../../../.venv/bin/python}"
{ i=0; while [ $i -lt "$HOURS" ]; do printf 'run 360\nsave\n'; i=$((i+1)); done; printf 'fin\n'; } \
  | caffeinate -is "$PY" reverie.py "$FROM" "$NAME" > "../../data/$NAME.log" 2>&1
