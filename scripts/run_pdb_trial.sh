#!/usr/bin/env bash
# Run from any directory; optional stage: download|prepare|split|embed|train|all.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

stage="${1:-all}"
if [[ $# -gt 0 ]]; then shift; fi
PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-data/pdb_trial}"
RAW_DIR="${PDB_RAW_DIR:-${DATA_ROOT}/raw}"
WORKERS="${WORKERS:-16}"
PDB_LIMIT="${PDB_LIMIT:-1000}"
NPROC="${NPROC:-1}"
GENERATIVE="${GENERATIVE:-beckmann}"
MSA_MODE="${MSA_MODE:-provided}"
EMBEDDING_DIR="${EMBEDDING_DIR:-${DATA_ROOT}/embeddings_e1_${MSA_MODE}}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_ENTRY_RESIDUES="${MAX_ENTRY_RESIDUES:-10000}"
MAX_ENTRY_ATOMS="${MAX_ENTRY_ATOMS:-100000}"
MAX_FILE_MB="${MAX_FILE_MB:-64}"
MIN_SEQUENCE_LENGTH="${MIN_SEQUENCE_LENGTH:-20}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-2048}"
SEQUENCE_IDENTITY="${SEQUENCE_IDENTITY:-0.3}"
CLUSTER_COVERAGE="${CLUSTER_COVERAGE:-0.8}"

run_stage() {
  case "$1" in
    download)
      if [[ -n "${PDB_RAW_DIR:-}" ]]; then
        echo "Using existing structure mirror: ${RAW_DIR}"
      else
        args=(--output "$RAW_DIR" --limit "$PDB_LIMIT" --workers 4 \
              --max-entry-residues "$MAX_ENTRY_RESIDUES" --max-entry-atoms "$MAX_ENTRY_ATOMS")
        if [[ -n "${PDB_IDS:-}" ]]; then args+=(--ids "$PDB_IDS"); fi
        "$PYTHON" -m scripts.download_pdb "${args[@]}"
      fi
      ;;
    prepare)
      args=(--input "$RAW_DIR" --output "${DATA_ROOT}/prepared" \
        --workers "$WORKERS" --assembly first --cache-format npy \
        --max-entry-residues "$MAX_ENTRY_RESIDUES" --max-entry-atoms "$MAX_ENTRY_ATOMS" --max-file-mb "$MAX_FILE_MB" \
        --min-sequence-length "$MIN_SEQUENCE_LENGTH" --max-sequence-length "$MAX_SEQUENCE_LENGTH")
      if [[ -n "${MEMORY_BUDGET_GB:-}" ]]; then args+=(--memory-budget-gb "$MEMORY_BUDGET_GB"); fi
      if [[ -n "${PREPROCESS_WORKERS:-}" ]]; then args+=(--preprocess-workers "$PREPROCESS_WORKERS"); fi
      "$PYTHON" -m scripts.prepare_dataset "${args[@]}"
      ;;
    split)
      args=(--manifest "${DATA_ROOT}/prepared/manifest.jsonl" --val-fraction 0.02 --min-val 5 --test-fraction "${TEST_FRACTION:-0.02}"
            --workers "${SPLIT_WORKERS:-$WORKERS}")
      if [[ -n "${CLUSTERS:-}" ]]; then
        args+=(--clusters "$CLUSTERS")
      else
        args+=(--sequence-identity "$SEQUENCE_IDENTITY" --coverage "$CLUSTER_COVERAGE" \
               --threads "${CLUSTER_THREADS:-$WORKERS}" --mmseqs "${MMSEQS:-mmseqs}")
      fi
      "$PYTHON" -m scripts.split_dataset "${args[@]}"
      ;;
    embed)
      args=(--fasta "${DATA_ROOT}/prepared/sequences.fasta" --output "$EMBEDDING_DIR" \
            --backend e1 --manifest "${DATA_ROOT}/prepared/manifest.jsonl" \
            --min-sequence-length "$MIN_SEQUENCE_LENGTH" --max-sequence-length "$MAX_SEQUENCE_LENGTH" \
        --workers "${PREPROCESS_WORKERS:-$WORKERS}" \
            --device "${EMBED_DEVICE:-cuda}" --msa-mode "$MSA_MODE" \
            --shard "${EMBED_SHARD:-0}" --num-shards "${EMBED_SHARDS:-1}")
      if [[ "$MSA_MODE" != single && -n "${MSA_DIR:-}" ]]; then
        args+=(--msa-dir "$MSA_DIR")
      elif [[ "$MSA_MODE" == provided ]]; then
          echo "Set MSA_DIR to local hash-indexed A3Ms (scripts.index_msas), or explicitly set MSA_MODE=single." >&2
          exit 2
      fi
      "$PYTHON" -m scripts.prepare_embeddings "${args[@]}"
      ;;
    train)
      args=("generative=${GENERATIVE}" "data.train_manifest=${DATA_ROOT}/prepared/train.jsonl" \
            "data.val_manifest=${DATA_ROOT}/prepared/val.jsonl" "data.embedding_dir=${EMBEDDING_DIR}" \
            "data.sampling=cluster" "train.batch_size=${BATCH_SIZE}" \
            "output_dir=${OUTPUT_DIR:-outputs/pdb_trial_${GENERATIVE}}")
      # macOS Bash 3.2 treats expansion of an empty array as unset under set -u.
      if [[ ${#extra_train_args[@]} -gt 0 ]]; then args+=("${extra_train_args[@]}"); fi
      if [[ "$NPROC" -gt 1 ]]; then
        "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m src.train "${args[@]}"
      else
        "$PYTHON" -m src.train "${args[@]}"
      fi
      ;;
    *) echo "Unknown stage: $1 (choose download, prepare, split, embed, train, all)" >&2; exit 2 ;;
  esac
}
extra_train_args=("$@")
if [[ "$stage" == all ]]; then
  if [[ "$MSA_MODE" == provided && -z "${MSA_DIR:-}" ]]; then
    echo "For all stages, set MSA_DIR, or explicitly set MSA_MODE=single for a single-sequence E1 trial." >&2
    exit 2
  fi
  for part in download prepare split embed train; do run_stage "$part"; done
else
  run_stage "$stage"
fi
