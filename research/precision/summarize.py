"""Paired seed-level summaries and consistency checks for the locked experiment."""
import argparse
import io
import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import t

from .integrity import policy_id, verified_raw
from .policy import choose
from .run import (ALPHA, BASE, BITS, DEV, GATES, NOISE, NS, OUT, PENALTIES, TEST,
                  checksums, key, layouts, rates)

INDEX = ['cohort', 'seed', 'n', 'cap', 'bits']
METRICS = ['base', 'gate_only', 'tuned', 'soft32']
LAYOUT = ['n', 'cap', 'bits', 'd', 'method']
DEV_COLUMNS = LAYOUT + ['b', 'bytes'] + METRICS
RAW_COLUMNS = ['cohort', 'seed', 'n', 'alpha', 'cap', 'bits', 'method', 'd', 'b',
               'bytes', 'state_bytes', 'policy_id', 'sigma'] + METRICS


def require(condition, message):
    # These are data checks and must also run under python -O.
    if not condition:
        raise ValueError(message)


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


def validate_frame(df, columns, label):
    require(list(df) == columns and isinstance(df.index, pd.RangeIndex),
            f'{label}: unexpected CSV schema')
    require(not df.isna().any().any(), f'{label}: missing values')
    for column in set(columns) & {'seed', 'n', 'cap', 'bits', 'd', 'b', 'bytes', 'state_bytes'}:
        require(pd.api.types.is_integer_dtype(df[column]), f'{label}: invalid {column}')
    require(all(df[k].dtype.kind in 'iuf' for k in METRICS)
            and np.isfinite(df[METRICS]).all().all() and (df[METRICS] >= 0).all().all(),
            f'{label}: invalid MSE')
    require((df.bytes <= df.cap).all(), f'{label}: exceeded budget')


def development(dev, policies):
    validate_frame(dev, DEV_COLUMNS, 'development')
    specs = list(itertools.chain.from_iterable(map(layouts, NS)))
    require(len(dev) == len(policies) == len(specs) == 180
            and set(policies) == {key(s) for s in specs}, 'incomplete development grid')
    expected = {}
    for s, r in zip(specs, dev.itertuples()):
        name = key(s)
        ident = (s.n, s.cap, s.bits, s.d, s.method)
        require(ident + (s.b, s.size) == (r.n, r.cap, r.bits, r.d, r.method, r.b, r.bytes),
                f'{name}: development layout mismatch')
        p = policies[name]
        require(p['dev_mse'] == r.tuned <= min(r.soft32, r.gate_only)
                and r.gate_only <= r.base, f'{name}: inconsistent development MSE')
        beta = rates(s)[0]
        require(p['base'] == dict(beta=beta, gate=list(BASE), penalty=0.)
                and p['gate_only']['beta'] == beta and p['gate_only']['penalty'] == 0.
                and tuple(p['gate_only']['gate']) in GATES, f'{name}: invalid baseline')
        tuned = p['tuned']
        equal = [(u, v) for u, v in itertools.combinations(METRICS[:-1], 2) if p[u] == p[v]]
        if tuned['gate'] == 'soft':
            equal.append(('tuned', 'soft32'))
            require(tuned['beta'] == beta and tuned['penalty'] == 0.,
                    f'{name}: invalid softmax selection')
        else:
            require(tuned['beta'] in rates(s) and tuned['penalty'] in PENALTIES
                    and tuple(tuned['gate']) in GATES, f'{name}: invalid tuned settings')
        require(all(getattr(r, u) == getattr(r, v) for u, v in equal),
                f'{name}: identical development settings disagree')
        # Derive the storage accounting independently from the codec.
        scale = 4 if s.bits < 32 else 0
        state = 16*(s.d*s.bits//8 + scale) if s.method == 'P' else 0
        pair = (s.d + 16)*s.bits//8 + 2*scale
        b = min(s.n, (s.cap - state)//pair)
        require((s.b, s.size) == (b, state + b*pair), f'{name}: invalid storage accounting')
        expected[ident] = ((b, s.size, state, policy_id(name, p)), equal)
    return expected


def read_cohort(out, cohort, ids, expected):
    raw = verified_raw(out, cohort)
    a = pd.read_csv(io.BytesIO(raw), compression='gzip', float_precision='round_trip')
    validate_frame(a, RAW_COLUMNS, cohort)
    # Valid coordinates + uniqueness + full cardinality prove Cartesian coverage,
    # including sigma=1.5 and the dimensions not chosen on development data.
    require(len(a) == len(ids)*len(expected)*len(ALPHA)*len(NOISE)
            and set(a.cohort) == {cohort} and set(a.seed) == set(ids)
            and set(a.alpha) == set(ALPHA) and set(a.sigma) == set(NOISE),
            f'{cohort}: invalid cohort grid')
    require(not a.duplicated(LAYOUT + ['seed', 'alpha', 'sigma']).any(),
            f'{cohort}: duplicate test condition')
    for ident, block in a.groupby(LAYOUT, sort=False):
        require(ident in expected, f'{cohort}: unexpected layout {ident}')
        (b, size, state, digest), equal = expected[ident]
        require((block.b == b).all() and (block.bytes == size).all()
                and (block.state_bytes == state).all(), f'{cohort}: byte mismatch {ident}')
        require((block.policy_id == digest).all(), f'{cohort}: wrong policy ID {ident}')
        for u, v in equal:
            require((block[u] == block[v]).all(),
                    f'{cohort}: identical settings disagree {ident}, {u} vs {v}')
    return a


def inputs():
    require(checksums() == json.loads((OUT/'freeze.json').read_text()),
            'development freeze mismatch')
    policies = json.loads((OUT/'policy.json').read_text())
    dev = pd.read_csv(OUT/'development.csv', float_precision='round_trip')
    expected = development(dev, policies)
    parts, used = [], set(DEV)
    require(set(TEST) == {'A', 'B'} and len(used) == 16, 'invalid seed plan')
    for cohort, ids in TEST.items():
        require(len(ids) == len(set(ids)) == 32 and used.isdisjoint(ids),
                f'{cohort}: overlapping or invalid seeds')
        parts.append(read_cohort(OUT, cohort, ids, expected))
        used.update(ids)
    full = pd.concat(parts, ignore_index=True)
    # Select only by development performance. Stable sorting breaks ties by d=32.
    criteria = ['n', 'cap', 'bits', 'method']
    dims = (dev.sort_values(['tuned','d'], ascending=[True, False])
                 .drop_duplicates(criteria)[criteria+['d','tuned']]
                 .rename(columns={'tuned':'dev_mse'}))
    sel = full.merge(dims, validate='many_to_one')
    require(len(sel)*2 == len(full), 'incomplete dimension selection')
    return full, sel


def aggregate(sel, by):
    values = sel.groupby(INDEX+by+['method']).tuned.mean().unstack()
    rows = []
    group = ['n','cap','bits']+by
    for keys, block in values.reset_index().groupby(group):
        d = block.K-block.P
        require(len(block) == 64 and block.seed.is_unique, f'incomplete paired results {keys}')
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
    require(len(summary) == 45, 'incomplete primary table')
    summary['holm'] = holm(summary.p.to_numpy())
    fields = ['n','cap','bits','method','d','b','bytes','state_bytes','dev_mse']
    chosen = main[fields].drop_duplicates()
    for method in ['P','K']:
        x = chosen[chosen.method == method].drop(columns=['method'])
        x = x.rename(columns={k:f'{method}_{k}' for k in fields[4:]})
        summary = summary.merge(x, validate='one_to_one')
    require(len(summary) == 45, 'incomplete primary table')
    same = summary[(summary.P_b == summary.n) & (summary.K_b == summary.n)
                   & (summary.P_d == summary.K_d)]
    require((same.gain == 0).all(), 'disagreement at equal full capacity')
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
    auto, deployment = [], []
    for (n, cap), block in main.groupby(['n','cap']):
        s = choose(int(n), int(cap))
        z = block[(block.method == s.method) & (block.bits == s.bits)]
        require(len(z) == 2*3*64 and (z.d == s.d).all(), 'invalid automatic selection')
        # Check the deployed choice against development loss and the documented ties.
        options = chosen[(chosen.n == n) & (chosen.cap == cap)]
        rank = min((r.dev_mse, -r.d, r.bytes, r.method) for r in options.itertuples())
        loss = z.dev_mse.iloc[0]
        require((loss, -s.d, s.size, s.method) == rank, 'incorrect deployment rank')
        deployment.append(dict(n=n, cap=cap, bits=s.bits, method=s.method, d=s.d,
                               b=s.b, bytes=s.size, dev_mse=loss))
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
        'selected':pd.DataFrame(deployment),
        'dimensions':full[full.sigma <= 1].groupby(dims)[METRICS].mean().reset_index(),
        'iterations':main.groupby(['cohort','method','bits'])[METRICS].mean().reset_index(),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--check', action='store_true', help='verify tables without writing')
    args = parser.parse_args()
    for name, df in tables().items():
        path = OUT / (name+'.csv')
        if args.check:
            saved = pd.read_csv(path, float_precision='round_trip')
            pd.testing.assert_frame_equal(df, saved, rtol=1e-9, atol=1e-12)
        else:
            df.to_csv(path, index=False)
        if name == 'primary':
            print(df[df.n == 512].round(7).to_string(index=False))
            print('P significant', ((df.gain > 0) & (df.holm < .05)).sum(),
                  'K significant', ((df.gain < 0) & (df.holm < .05)).sum(),
                  'ties', (df.gain == 0).sum())
        if name in ('portfolio', 'iterations'):
            print(df.round(7).to_string(index=False))
