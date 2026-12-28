"""Paired seed-level summaries and consistency checks for the locked experiment."""
import itertools
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import t

from .policy import choose
from .run import ALPHA, BITS, DEV, NOISE, NS, OUT, TEST, checksums, key, layouts

INDEX = ['cohort', 'seed', 'n', 'cap', 'bits']
METRICS = ['base', 'gate_only', 'tuned', 'soft32']


def paired(d):
    d = np.asarray(d, float)
    mu = float(d.mean())
    se = d.std(ddof=1)/np.sqrt(len(d))
    h = t.ppf(.975, len(d)-1)*se
    p = 2*t.sf(abs(mu)/se, len(d)-1) if se else float(mu == 0.)
    return dict(gain=mu, lo=mu-h, hi=mu+h, p=p, wins=int((d > 0).sum()))


def holm(p):
    idx = np.argsort(p)
    adjusted = np.empty_like(p, dtype=float)
    raw = np.asarray(p)[idx] * np.arange(len(p), 0, -1)
    adjusted[idx] = np.minimum(1., np.maximum.accumulate(raw))
    return adjusted


def inputs():
    assert checksums() == json.loads((OUT/'freeze.json').read_text())
    policies = json.loads((OUT/'policy.json').read_text())
    dev = pd.read_csv(OUT/'development.csv', float_precision='round_trip')
    expected = list(itertools.chain.from_iterable(map(layouts, NS)))
    assert len(dev) == len(policies) == len(expected) == 180
    for s, r in zip(expected, dev.itertuples()):
        assert (s.n, s.cap, s.bits, s.d, s.method, s.b, s.size) == (
            r.n, r.cap, r.bits, r.d, r.method, r.b, r.bytes)
        assert policies[key(s)]['dev_mse'] == r.tuned
        assert r.tuned <= min(r.soft32, r.gate_only) <= r.base+1e-13
    parts, used = [], set(DEV)
    for cohort, ids in TEST.items():
        a = pd.read_csv(OUT/f'test_{cohort}.csv.gz', float_precision='round_trip')
        assert len(a) == len(ids)*len(dev)*len(ALPHA)*len(NOISE)
        assert set(a.seed) == set(ids) and not used.intersection(ids)
        assert set(a.cohort) == {cohort} and set(a.sigma) == set(NOISE)
        assert set(a.alpha) == set(ALPHA)
        assert not a.duplicated(INDEX+['method','d','alpha','sigma']).any()
        assert np.isfinite(a[METRICS]).all().all() and (a[METRICS] >= 0).all().all()
        assert (a.bytes <= a.cap).all()
        for s, block in a.groupby(['n','cap','bits','d','method']):
            target = dev.set_index(['n','cap','bits','d','method']).loc[s]
            assert (block.b == target.b).all() and (block.bytes == target.bytes).all()
            assert (block.state_bytes == (s[-1] == 'P')*16*(s[3]*s[2]//8 + 4*(s[2] < 32))).all()
        used.update(ids)
        parts.append(a)
    full = pd.concat(parts, ignore_index=True)
    # Select only by development performance. Stable sorting breaks ties by d=32.
    criteria = ['n', 'cap', 'bits', 'method']
    choose = (dev.sort_values(['tuned','d'], ascending=[True, False])
                 .drop_duplicates(criteria)[criteria+['d','tuned']]
                 .rename(columns={'tuned':'dev_mse'}))
    sel = full.merge(choose, validate='many_to_one')
    assert len(sel)*2 == len(full)
    return full, sel


def aggregate(sel, by):
    values = sel.groupby(INDEX+by+['method']).tuned.mean().unstack()
    rows = []
    group = ['n','cap','bits']+by
    for keys, block in values.reset_index().groupby(group):
        d = block.K-block.P
        assert len(block) == 64 and block.seed.is_unique
        row = dict(zip(group, keys))
        row.update(P=block.P.mean(), K=block.K.mean(), **paired(d))
        for label in TEST:
            sub = block[block.cohort == label]
            row.update({f'{label}_P':sub.P.mean(), f'{label}_K':sub.K.mean(),
                        f'{label}_gain':(sub.K-sub.P).mean()})
        rows.append(row)
    return pd.DataFrame(rows)


def tables():
    full, sel = inputs()
    main = sel[sel.sigma <= 1]
    summary = aggregate(main, [])
    assert len(summary) == 45
    summary['holm'] = holm(summary.p.to_numpy())
    fields = ['n','cap','bits','method','d','b','bytes','state_bytes','dev_mse']
    chosen = main[fields].drop_duplicates()
    for method in ['P','K']:
        x = chosen[chosen.method == method].drop(columns=['method'])
        x = x.rename(columns={k:f'{method}_{k}' for k in fields[4:]})
        summary = summary.merge(x, validate='one_to_one')
    assert len(summary) == 45
    same = summary[(summary.P_b == summary.n) & (summary.K_b == summary.n)
                   & (summary.P_d == summary.K_d)]
    assert (same.gain == 0).all()
    values = main.groupby(INDEX+['method']).tuned.mean().unstack('bits')
    cross = []
    for (n, cap, method), r in values.groupby(level=['n','cap','method']):
        for u, v in itertools.combinations(BITS, 2):
            cross.append(dict(n=n, cap=cap, method=method, left=u, right=v,
                              **paired(r[u]-r[v])))
    cross = pd.DataFrame(cross)
    cross['holm90'] = holm(cross.p.to_numpy())
    best = (chosen.sort_values(['dev_mse','bits'], ascending=[True,False])
            .drop_duplicates(['n','cap','method']))
    selected = main.merge(best, validate='many_to_one')
    pv = selected.groupby(['seed','n','cap','method']).tuned.mean().unstack()
    portfolio = []
    for (n, cap), group in pv.groupby(level=['n','cap']):
        row = dict(n=n, cap=cap, P=group.P.mean(), K=group.K.mean(),
                   **paired(group.K-group.P))
        for x in best[(best.n == n)&(best.cap == cap)].itertuples():
            row[x.method+'_bits'] = x.bits
        portfolio.append(row)
    # Choose the family too. A tie across families goes to the smaller payload.
    auto = []
    for (n, cap), block in main.groupby(['n','cap']):
        s = choose(int(n), int(cap))
        z = block[(block.method == s.method) & (block.bits == s.bits)]
        assert len(z) == 2*3*64 and (z.d == s.d).all()
        avg = z.groupby(['cohort','seed']).tuned.mean()
        h = t.ppf(.975, 63)*avg.sem()
        auto.append(dict(n=n, cap=cap, method=s.method, bits=s.bits, d=s.d,
                         b=s.b, bytes=s.size, A=avg.loc['A'].mean(), B=avg.loc['B'].mean(),
                         mse=avg.mean(), lo=avg.mean()-h, hi=avg.mean()+h))
    dims = ['n','cap','bits','method','d','b','bytes','alpha']
    return {
        'primary':summary, 'by_signal':aggregate(main, ['alpha']),
        'by_noise':aggregate(sel, ['sigma']), 'precision_contrasts':cross,
        'portfolio':pd.DataFrame(portfolio), 'auto':pd.DataFrame(auto),
        'dimensions':full[full.sigma <= 1].groupby(dims)[METRICS].mean().reset_index(),
        'iterations':main.groupby(['cohort','method','bits'])[METRICS].mean().reset_index(),
    }


if __name__ == '__main__':
    for name, df in tables().items():
        path = OUT / (name+'.csv')
        if '--check' in sys.argv:
            pd.testing.assert_frame_equal(df, pd.read_csv(path), rtol=1e-9, atol=1e-12)
        else:
            df.to_csv(path, index=False)
        if name == 'primary':
            print(df[df.n == 512].round(7).to_string(index=False))
            print('P significant', ((df.gain > 0) & (df.holm < .05)).sum(),
                  'K significant', ((df.gain < 0) & (df.holm < .05)).sum(),
                  'ties', (df.gain == 0).sum())
        if name in ('portfolio', 'iterations'):
            print(df.round(7).to_string(index=False))
