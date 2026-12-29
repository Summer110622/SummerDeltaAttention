"""Independent replication of fixed-precision adaptive SDA with matched scales."""
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / 'results'
BLOCKS = (tuple(range(9_300_000, 9_300_064)), tuple(range(9_400_000, 9_400_064)))
SEEDS = BLOCKS[0] + BLOCKS[1]
METHODS = ('B', 'W', 'D', 'N', 'WD', 'WN', 'DN', 'WDN', 'KV', 'FIX')
