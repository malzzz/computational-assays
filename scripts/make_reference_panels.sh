#!/usr/bin/env bash
# Generate the reference *dev* panels with fresh ledgered salts, verify them
# with the interpreters and real Python/Node execution, and qualify every
# answer slot with both Qwen4 tokenizers (HF tokenizer.json and the pinned
# native llama.cpp vocabulary). CPU only; no inference.
#
# Validation panels are deliberately NOT generated here: generate them fresh,
# with a fresh salt, immediately before the run that uses them.
#
# To replay a recorded panel exactly, pass its manifest salt:
#   compassays generate <family> --split dev --preset <p> --pairs <n> --name <panel> --salt <salt>
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=panels/dev
QUAL=qualification/dev
RUNS=runs/realizations/dev
mkdir -p "$OUT" "$QUAL" "$RUNS"

gen() {  # family preset pairs [name-suffix]
  # A panel name is bound to its salt in the ledger forever; a regenerated
  # panel (e.g. after a generator fix) gets a new suffix, never the old name.
  local name="$1-$2-dev${4:-}"
  if [[ -e "$OUT/$name.manifest.json" ]]; then
    echo "exists: $name (delete it to regenerate with a fresh salt)"; return
  fi
  uv run compassays generate "$1" --split dev --preset "$2" --pairs "$3" --name "$name" --out "$OUT"
}

gen list_state qual 48
gen list_state aliasing 48
gen list_state curve 48
gen variable_tracing qual 40 -v2
gen variable_tracing curve 40 -v2
gen variable_tracing distractors 40 -v2
gen variable_tracing reassignment 40 -v2
gen kv_lookup qual 32
gen kv_lookup budget 32
gen kv_lookup similar 32
gen kv_lookup overwrite 32
gen induction qual 24
gen induction curve 24
gen bracket_closure qual 24
gen bracket_closure curve 24

for m in "$OUT"/*.manifest.json; do
  p="${m%.manifest.json}"; n="$(basename "$p")"
  uv run compassays verify "$p.items.jsonl" > "$QUAL/$n.verify.json"
done

pids=()
for m in "$OUT"/*.manifest.json; do
  p="${m%.manifest.json}"; n="$(basename "$p")"
  uv run compassays qualify "$p.items.jsonl" --tokenizer native --tokenizer hf \
      --out "$RUNS/$n.realizations.jsonl" --summary "$QUAL/$n.qualify.json" > /dev/null &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
uv run python scripts/summarize_qualification.py "$QUAL" > "$QUAL/SUMMARY.md"
echo "done: $QUAL/SUMMARY.md"
