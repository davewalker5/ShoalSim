#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  printf 'Usage: %s PRESET.json\n' "${0##*/}" >&2
  exit 2
fi

if ! command -v jq >/dev/null; then
  printf 'Error: jq is required.\n' >&2
  exit 1
fi

preset=$1
if [[ ! -f "$preset" || ! -r "$preset" ]]; then
  printf 'Error: cannot read preset %s\n' "$preset" >&2
  exit 1
fi

output="${preset%.json}.csv"
if [[ -d "$output" ]]; then
  printf 'Error: output path is a directory: %s\n' "$output" >&2
  exit 1
fi

temp_csv=$(mktemp -- "${output}.XXXXXX")
trap 'rm -f -- "$temp_csv"' EXIT

jq -ers '
  if length == 1 and (.[0].parameters | type) == "object" then
    ["parameter", "value"],
    (.[0].parameters | to_entries[] |
      [.key, (.value | if type == "object" or type == "array" then tojson else . end)])
  else
    error("expected a single preset with a parameters object")
  end
  | @csv
' < "$preset" > "$temp_csv"

mv -f -- "$temp_csv" "$output"
