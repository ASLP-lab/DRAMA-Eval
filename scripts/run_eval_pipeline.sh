#!/usr/bin/env bash
# Run one language at a time. The judges obtain Google Cloud credentials via ADC.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash scripts/run_eval_pipeline.sh --model NAME --lang en|zh \
       --audio-root DIR --turns FILE [--runs 1|2|3] [--skip-objective] [--no-b1 NAME] ...

DIR contains NAME/<utt>.wav for the selected language. FILE contains model turn
timestamps in content[].audio_assets. Configure Vertex AI ADC before running.
HELP
}

fail() { printf 'Error: %s\n' "$1" >&2; exit 2; }

model=''
language=''
audio_root=''
turns=''
runs=1
skip_objective=0
board_options=()
while (( $# )); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --skip-objective) skip_objective=1; shift; continue ;;
        --model|--lang|--audio-root|--turns|--runs|--no-b1)
            (( $# >= 2 )) || fail "A value is required for $1"
            case "$1" in
                --model) model=$2 ;;
                --lang) language=$2 ;;
                --audio-root) audio_root=$2 ;;
                --turns) turns=$2 ;;
                --runs) runs=$2 ;;
                --no-b1) board_options+=(--no-b1 "$2") ;;
            esac
            shift 2 ;;
        *) usage >&2; fail "Use the named options above. Credentials are supplied by ADC." ;;
    esac
done

[[ -n "$model" && "$model" != -* && "$model" != */* && "$model" != *\\* && "$model" != . && "$model" != .. ]] ||
    fail "Provide a model directory name with --model"
[[ "$language" == en || "$language" == zh ]] || fail "Select --lang en or --lang zh"
[[ "$runs" =~ ^[123]$ ]] || fail "--runs must be 1, 2 or 3"
[[ -n "$audio_root" && -d "$audio_root/$model" ]] || fail "Missing model directory under --audio-root"
[[ -s "$turns" && -f "$turns" ]] || fail "Provide a nonempty model turn file with --turns"

# Resolve caller-relative inputs before changing to the repository root.
audio_root=$(cd -- "$audio_root" && pwd -P)
turns=$(cd -- "$(dirname -- "$turns")" && pwd -P)/$(basename -- "$turns")
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd -- "$repo"
python_bin=${PYTHON:-python}
gt="data/$language/$language-data.jsonl"
gt_audio="data/$language/audios"
audio_dir="$audio_root/$model"
results=scripts/results
eval_dir=scripts/evaluation
[[ -s "$gt" && -d "$gt_audio" ]] || fail "Initialize the $language data first"

# A WER log has token timestamps. Check the separate turn file before any paid calls.
"$python_bin" - "$gt" "$turns" <<'PY'
import sys
sys.path.insert(0, "scripts/evaluation/lalm")
from run_abtest_B import build_dual_ctx, read_index

try:
    script = read_index(sys.argv[1])
    aligned = read_index(sys.argv[2])
    for utt, row in aligned.items():
        if utt not in script:
            raise ValueError(f"scene {utt} is missing from the selected script")
        try:
            build_dual_ctx(row, script[utt], False)
        except ValueError as exc:
            raise ValueError(f"scene {utt}: {exc}") from None
except (OSError, ValueError) as exc:
    sys.exit(f"Invalid --turns input: {exc}")
PY

if (( ! skip_objective )); then
    manifests="$results/manifests/$language"
    wer="$results/objective/wer/$model/$language/results.jsonl"
    sim="$results/objective/sim/$model/$language/main_sim.jsonl"
    "$python_bin" "$eval_dir/objective/wer/build_test_audio_manifest.py" \
        --benchmark "$gt" --audio-root "$audio_root" --model "$model" --out-root "$manifests"
    manifest="$manifests/$model/manifest.jsonl"
    [[ -s "$manifest" ]] || fail "No WAVs matched the selected language and model"
    "$python_bin" "$eval_dir/objective/wer/run_eval.py" --manifest "$manifest" --out "$wer"
    "$python_bin" "$eval_dir/objective/sim/run_main_sim.py" --results "$wer" --out "$sim"
    # Some backends report per-scene errors while returning a successful process exit.
    "$python_bin" - "$wer" "$sim" <<'PY'
import json
import sys

for filename, field in zip(sys.argv[1:], ("wer_status", "main_sim_status")):
    with open(filename, encoding="utf-8-sig") as source:
        statuses = [json.loads(line).get(field) for line in source if line.strip()]
    if not statuses or (field == "wer_status" and "ok" not in statuses) or all(s == "error" for s in statuses):
        sys.exit(f"No usable results in {filename}. Inspect the objective evaluation logs.")
    if "ok" not in statuses:
        print(f"Warning: no scored scenes in {filename}. The metric will be unavailable.", file=sys.stderr)
    if "error" in statuses:
        print(f"Warning: {statuses.count('error')} errors in {filename}", file=sys.stderr)
PY
fi

common=(--gt_jsonl "$gt" --audio_dir_model "$audio_dir" --audio_dir_gt "$gt_audio")
for ((run=1; run<=runs; run++)); do
    printf 'Evaluating %s (%s), run %d/%d\n' "$model" "$language" "$run" "$runs"
    "$python_bin" "$eval_dir/lalm/run_abtest_B.py" "${common[@]}" \
        --jsonl "$turns" --run_index "$run" \
        --output "$results/lalm/local/$model/$language/run_${run}.jsonl"
    "$python_bin" "$eval_dir/lalm/run_abtest_C.py" "${common[@]}" \
        --run_index "$run" \
        --output "$results/lalm/global/$model/$language/run_${run}.jsonl"
done

"$python_bin" "$eval_dir/generate_leaderboard.py" "${board_options[@]}" \
    --audit-json scripts/Leaderboard.json
