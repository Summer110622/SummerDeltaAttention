"""Run from the SDA root with python -m unittest research.adaptive.test_stream."""
import itertools
import unittest

import numpy as np

from research.precision.memory import Layout, expand, store
from research.adaptive.stream import Bank, pack


def oracle(k, v, j, cap, bits, d, beta, mode, w):
    """Track integer record IDs, then replay the final permutation in V3.

    For the replay the first b records are the final reservoir and FIFO, all
    later records are rejects in exact update order, and draws are identity.
    """
    n = len(k)
    available = {m: Layout(n, cap, bits, d, m) for m in ('P', 'K')}
    old, fifo, rejects = [], [], []
    method = 'P' if mode is True else 'K'
    switched = False
    for i in range(n):
        if mode == 'auto' and i == available['K'].b:
            method, switched = 'P', True
            keep = available['P'].b-w
            rejects.extend(old[keep:])
            del old[keep:]
        fifo.append(i)
        if len(fifo) <= w:
            continue
        entering = fifo.pop(0)
        slot = int(j[entering])
        if slot < len(old):
            old[slot], entering = entering, old[slot]
        if len(old) == available[method].b-w:
            rejects.append(entering)
        else:
            old.append(entering)
    assert sorted(old + fifo + rejects) == list(range(n))
    assert fifo == list(range(max(n-w, 0), n))
    assert switched == (mode == 'auto' and n > available['K'].b)
    s = available[method]
    order = old + fifo + rejects
    assert len(old) + len(fifo) == s.b
    return s, store(s, k[order], v[order], np.arange(n), beta)


class TestBank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(88391)
        cls.k = rng.standard_normal((512, 32))
        cls.v = rng.standard_normal((512, 16))
        cls.j = rng.integers(0, np.arange(1, 513))

    def test_actual_grid(self):
        # 8 caps, 3 precisions, 2 widths, 3 modes, 3 window sizes.
        for kib, bits, d, mode in itertools.product(
                (3,4,6,8,12,16,32,96), (4,8,32), (16,32), (False,True,'auto')):
            cap = kib*1024
            limit = Layout(512, cap, bits, d, 'P' if mode else 'K').b
            for w in (0, min(64,limit//2), limit-2):
                args = (cap, bits, d, .13, mode, w)
                s, expected = oracle(self.k, self.v, self.j, *args)
                buf = pack(self.k, self.v, self.j, *args)
                self.assertTrue(buf.flags.c_contiguous)
                self.assertEqual(buf.dtype, np.uint8)
                self.assertEqual(buf.nbytes, s.size)
                self.assertLessEqual(buf.nbytes, cap)
                self.assertTrue(np.array_equal(buf, expected), args)
                self.assertTrue(all(np.isfinite(x).all() for x in expand(s,buf)))
                if not w and mode != 'auto':
                    self.assertTrue(np.array_equal(buf, store(s,self.k,self.v,self.j,.13)))
                bank = Bank(*args)
                self.assertLessEqual(bank.allocated_bytes, cap)
                a = 0
                for b in (1, 4, 16, 19, 35, 100, 260, 512):
                    bank.extend(self.k[a:b], self.v[a:b],
                                self.j[max(0,a-w):max(0,b-w)])
                    a = b
                self.assertEqual(bank.layout, s)
                self.assertTrue(np.array_equal(bank.snapshot(), buf), args)

    def test_each_prefix(self):
        for bits,d,mode,w in itertools.product((32,8,4), (16,32),
                                           (False,True,'auto'), (0,1,3)):
            base = Layout(512, 3072, bits, d, 'P')
            cap = base.state_bytes + (2+w)*base.pair_bytes + 1
            args = (cap,bits,d,1.,mode,w)
            bank = Bank(*args)
            for i in range(28):
                bank.append(self.k[i], self.v[i], self.j[i-w] if i>=w else None)
                if i == 0:
                    with self.assertRaises(ValueError):
                        bank.snapshot()
                    continue
                s, expected = oracle(self.k[:i+1], self.v[:i+1], self.j[:i+1], *args)
                self.assertEqual(bank.layout, s)
                self.assertEqual(bank.has_state, s.method=='P')
                arr = bank.snapshot()
                self.assertTrue(np.array_equal(arr, expected), (args,i))
                arr.fill(0)
                self.assertTrue(np.array_equal(bank.snapshot(),expected))
                self.assertLessEqual(bank.allocated_bytes, cap)

    def test_extreme_draws(self):
        for bits,d,w,beta in itertools.product((4,8,32),(16,32),(0,3),(.0, .99)):
            args = (3072, bits, d, beta, 'auto', w)
            for draws in [np.arange(512), np.zeros(512,dtype=int)]:
                s, expected = oracle(self.k,self.v,draws,*args)
                result = pack(self.k,self.v,draws,*args)
                self.assertTrue(np.array_equal(expected,result))
                if beta == 0.:
                    self.assertFalse(expand(s,result)[2].any())

    def test_reject_bad_inputs(self):
        args = (3072,32,32,.1,True,3)
        for i, value in enumerate((256,3,7,np.nan,1,4)):
            bad = list(args)
            bad[i] = value
            with self.assertRaises(ValueError):
                Bank(*bad)
        bank = Bank(*args)
        bank.extend(self.k[:8], self.v[:8], self.j[:5])
        before = bank.snapshot()
        for invalid in (np.array([-1]), np.array([6]), np.array([np.nan]), [],
                        np.array([1.5]), np.array([2**32], np.uint64)):
            with self.assertRaises(ValueError):
                bank.extend(self.k[8:9], self.v[8:9], invalid)
        for invalid in (np.zeros((1,32)), np.full((1,32),np.inf),
                        np.ma.masked_array(self.k[:1],mask=True)):
            with self.assertRaises(ValueError):
                bank.extend(invalid, self.v[:1], [0])
        self.assertEqual(len(bank),8)
        self.assertTrue(np.array_equal(bank.snapshot(),before))
        with self.assertRaises(ValueError):
            pack(self.k,self.v,self.j[:-1],*args)
        with self.assertRaises(ValueError):
            pack(self.k[:4],self.v[:4],self.j[:4],*args)


if __name__ == '__main__':
    unittest.main()
