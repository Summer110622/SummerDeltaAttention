#!/usr/bin/env bash
# Run from a working copy of the repository root. Preserve the earlier archives.
set -euo pipefail
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DEST=research/adaptive/revision/results
JOBS="${JOBS:-6}"
mkdir -p "$DEST"
python -m unittest -v research.adaptive.test_stream research.adaptive.revision.test_report
python -u -m research.adaptive.train --jobs "$JOBS"
python -u -m research.adaptive.evaluate --jobs "$JOBS"
(cd "$DEST" && sha256sum -c frozen.sha256)
python -m research.adaptive.revision.report
python -m research.adaptive.revision.report --check
python -m unittest -v research.adaptive.test_model research.adaptive.revision.test_replication
python -m research.adaptive.validate
python -m research.adaptive.audit.probes
python -m research.adaptive.paper
python -m research.adaptive.paper --check
python -m research.adaptive.plot_positions
python -m research.adaptive.example
