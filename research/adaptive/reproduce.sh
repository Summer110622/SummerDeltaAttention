#!/usr/bin/env bash
# Run from the directory that contains research/. Rewrites result files in that copy.
set -euo pipefail
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ROOT=research/adaptive
JOBS="${JOBS:-6}"
mkdir -p "$ROOT/results" "$ROOT/stats"
python -m unittest -v research.adaptive.test_stream
python "$ROOT/stats/test_stats.py"
python -m research.adaptive.controls | tee "$ROOT/controls/run.log"
python "$ROOT/controls/verify.py" | tee "$ROOT/controls/verify.log"
python "$ROOT/controls/mixed.py" | tee "$ROOT/controls/mixed.log"
python -m research.adaptive.train --jobs "$JOBS" | tee "$ROOT/results/train.log"
python -m unittest -v research.adaptive.test_model
python -m research.adaptive.evaluate --jobs "$JOBS" | tee "$ROOT/results/evaluate.log"
python -m research.adaptive.stats | tee "$ROOT/stats/run.log"
python -m research.adaptive.tables
python -m research.adaptive.paper --check
python -m research.adaptive.validate | tee "$ROOT/results/validate.log"
python -m research.adaptive.example
