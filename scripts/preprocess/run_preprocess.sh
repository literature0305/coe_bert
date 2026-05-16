#!/usr/bin/env bash
# Download Wikipedia(en) + BookCorpus and tokenise into Arrow shards ready
# for BERT pretraining.
#
# ─────────────────────────────────────────────────────────────────────────
# Usage
# ─────────────────────────────────────────────────────────────────────────
#   # Full corpus (~6-10h, hundreds of GB intermediate)
#   bash scripts/preprocess/run_preprocess.sh
#
#   # Debug preset (~3-5 minutes, fits in <2 GB) — used for local iteration:
#   PRESET=debug bash scripts/preprocess/run_preprocess.sh
#
#   # Smoke preset (~30 min) — large enough to see learning curves:
#   PRESET=smoke bash scripts/preprocess/run_preprocess.sh
#
#   # Skip BookCorpus entirely (e.g. if the HF mirror is down):
#   SKIP_BOOKS=1 bash scripts/preprocess/run_preprocess.sh
#
#   # Override output dir or tokenizer:
#   DATA_DIR=/tmp/bertdata TOKENIZER=bert-large-uncased \
#       bash scripts/preprocess/run_preprocess.sh
#
# ─────────────────────────────────────────────────────────────────────────
# Environment variables
# ─────────────────────────────────────────────────────────────────────────
#   DATA_DIR        Where to put raw and tokenized data (default: ./data)
#   TOKENIZER       HF tokenizer id (default: bert-base-uncased)
#   MAX_SEQ_LEN     Max segment length in WordPiece tokens (default: 128)
#   PRESET          One of: full (default), smoke, debug
#                     - full  : entire wiki + bookcorpus
#                     - smoke : 5000 wiki docs + 1000 book docs (~30 min)
#                     - debug : 500 wiki docs, no books (~3-5 min)
#   SMOKE=1         Legacy alias for PRESET=smoke
#   SKIP_WIKI       Set to 1 to skip Wikipedia download
#   SKIP_BOOKS      Set to 1 to skip BookCorpus download

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

DATA_DIR="${DATA_DIR:-$REPO_ROOT/data}"
TOKENIZER="${TOKENIZER:-bert-base-uncased}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-128}"

# Resolve preset (legacy SMOKE=1 → preset=smoke).
PRESET="${PRESET:-full}"
if [[ "${SMOKE:-0}" == "1" ]]; then PRESET="smoke"; fi

case "$PRESET" in
  full)   DOWNLOAD_ARGS=();                                       RAW_SUBDIR="raw";       TOK_SUBDIR="tokenized" ;;
  smoke)  DOWNLOAD_ARGS=(--max-wiki-docs 5000 --max-book-docs 1000); RAW_SUBDIR="raw-smoke"; TOK_SUBDIR="tokenized-smoke" ;;
  debug)  DOWNLOAD_ARGS=(--max-wiki-docs 500);                    RAW_SUBDIR="raw-debug"; TOK_SUBDIR="tokenized-debug" ;;
  *)      echo "ERROR: Unknown PRESET=$PRESET (expected one of: full, smoke, debug)" >&2; exit 1 ;;
esac

# debug preset always omits BookCorpus; SKIP_BOOKS forces it for other presets.
if [[ "$PRESET" == "debug" || "${SKIP_BOOKS:-0}" == "1" ]]; then
  DOWNLOAD_ARGS+=(--skip-books)
  INCLUDE_BOOKS=0
else
  INCLUDE_BOOKS=1
fi
if [[ "${SKIP_WIKI:-0}" == "1" ]]; then DOWNLOAD_ARGS+=(--skip-wiki); fi

RAW_DIR="$DATA_DIR/$RAW_SUBDIR"
TOK_DIR="$DATA_DIR/$TOK_SUBDIR"

mkdir -p "$DATA_DIR"

echo "=========================================================="
echo "Preset:    $PRESET"
echo "Raw dir:   $RAW_DIR"
echo "Tok dir:   $TOK_DIR"
echo "=========================================================="

echo ""
echo "Step 1/2  Download corpora"
echo "----------------------------------------------------------"
python -m src.preprocess.download_corpus \
  --out-dir "$DATA_DIR" \
  --raw-subdir "$RAW_SUBDIR" \
  "${DOWNLOAD_ARGS[@]}"

echo ""
echo "Step 2/2  Tokenise"
echo "----------------------------------------------------------"
RAW_GLOBS=(--raw-glob "$RAW_DIR/wikipedia/*.txt.gz")
if [[ "$INCLUDE_BOOKS" == "1" ]]; then
  RAW_GLOBS+=(--raw-glob "$RAW_DIR/bookcorpus/*.txt.gz")
fi

python -m src.preprocess.tokenize_corpus \
  "${RAW_GLOBS[@]}" \
  --tokenizer "$TOKENIZER" \
  --max-seq-length "$MAX_SEQ_LEN" \
  --out-dir "$TOK_DIR"

echo ""
echo "DONE. Tokenised dataset: $TOK_DIR"
echo "  Train: $TOK_DIR/train"
echo "  Val:   $TOK_DIR/validation"
echo ""
echo "To pretrain with this dataset:"
echo "  DATA_DIR=$DATA_DIR TOK_SUBDIR=$TOK_SUBDIR bash scripts/pretraining/run_train.sh"
