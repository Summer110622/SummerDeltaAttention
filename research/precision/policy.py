"""Choose a deployed layout using development losses only."""
import json
from functools import lru_cache

import pandas as pd

from .memory import Layout, read, store
from .run import OUT, checksums, key


@lru_cache(maxsize=1)
def frozen():
    if checksums() != json.loads((OUT/'freeze.json').read_text()):
        raise ValueError('Inconsistent frozen settings')
    return json.loads((OUT/'policy.json').read_text())


def choose(n, cap, bits=None, method=None):
    """Tie breaks prefer 32D, then fewer persistent bytes and K."""
    bank = frozen()
    options = []
    for ident, p in bank.items():
        count, budget, precision, d, family = ident.split('/')
        if (int(count) != n or int(budget) != cap
                or (bits is not None and int(precision) != bits)
                or (method is not None and family != method)):
            continue
        s = Layout(n, cap, int(precision), int(d), family)
        rank = (p['dev_mse'], -s.d, s.size, s.method)
        options.append((rank, s))
    if not options:
        raise ValueError('Outside the calibrated conditions')
    return min(options, key=lambda z: z[0])[1]


def write_selected(s, k, v, draws):
    return store(s, k, v, draws, frozen()[key(s)]['tuned']['beta'])


def read_selected(s, payload, queries):
    return read(s, payload, queries, frozen()[key(s)]['tuned'])


if __name__ == '__main__':
    from .run import NS, caps
    rows = []
    for n in NS:
        for cap in caps(n):
            s = choose(n, cap)
            rows.append(dict(n=n, cap=cap, bits=s.bits, method=s.method, d=s.d, b=s.b,
                             bytes=s.size, dev_mse=frozen()[key(s)]['dev_mse']))
    pd.DataFrame(rows).to_csv(OUT/'selected.csv', index=False)
