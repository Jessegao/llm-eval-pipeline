#!/bin/bash
# eval.sh - End-to-end ARC-Challenge improvement pipeline
#
# Usage:
#   bash improve/eval.sh                    # full run, 100 examples
#   bash improve/eval.sh --limit 50         # faster run
#   bash improve/eval.sh --mode baseline    # single mode

set -e

LIMIT=100
MODE="all"
MODEL="llama3.2:3b"

# Parse args
while [[ $# -gt 0 ]]; do
  case $1 in
    --limit)   LIMIT="$2";  shift 2 ;;
    --mode)    MODE="$2";   shift 2 ;;
    --model)   MODEL="$2";  shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

echo "========================================"
echo " ARC-Challenge Improvement Pipeline"
echo " Model:  $MODEL"
echo " Mode:   $MODE"
echo " Limit:  $LIMIT examples"
echo "========================================"

# Step 1: Download data if not already present
if [ ! -f "improve/data/test.json" ]; then
  echo ""
  echo "Step 1: Downloading ARC-Challenge data..."
  python improve/prepare_data.py
else
  echo ""
  echo "Step 1: Data already present, skipping download."
fi

# Step 2: Run inference
echo ""
echo "Step 2: Running inference (mode=$MODE)..."
python infer.py --model "$MODEL" --mode "$MODE" --limit "$LIMIT"
cd ..

echo ""
echo "========================================"
echo " Done. Results saved to improve/results/"
echo "========================================"
