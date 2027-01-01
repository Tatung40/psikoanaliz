"""Independent sparse-distribution regression values; see validation/equating/interior_inverse.md."""
import unittest

import numpy as np

from core import equating_kernel as K


class TestKernelInteriorInverse(unittest.TestCase):
    def test_identical_sparse_forms(self):
        for kernel, n in (("gaussian", 10), ("gaussian", 30),
                          ("logistic", 60), ("logistic", 200)):
            with self.subTest(kernel=kernel, gap=n):
                r = np.zeros(n + 1)
                r[[0, -1]] = .5
                y = K.kernel_equate("EG", kernel=kernel, r=r, s=r, N=100, M=100)["eqYx"]
                np.testing.assert_allclose(y, np.arange(n + 1), atol=1e-9, rtol=0)
                self.assertTrue(np.all(np.diff(y) > 0))

    def test_unequal_forms(self):
        cases = [
            ("gaussian", 10, .35, .57, [7.513280177769144, 7.990150968798605, 8.491018933275503]),
            ("logistic", 60, .246, .32, [32.21226667761118, 32.82776861222927, 33.78291612274858]),
        ]
        for kernel, n, hx, hy, expected in cases:
            with self.subTest(kernel=kernel):
                w = np.array([.25, .75])
                source = (w, np.array([0., float(n)]), hx, .75*n, .1875*n*n)
                target = (w, np.array([1., float(n+5)]), hy, 1+.75*(n+4), .1875*(n+4)**2)
                y = K._equivalent(np.array([.4, .5, .6])*n, source, target, kernel)
                np.testing.assert_allclose(y, expected, atol=1e-9, rtol=0)

    def test_ordinary_candidates_unchanged(self):
        x = np.arange(21.)
        r = np.arange(1., 22.); r /= r.sum()
        s = r[::-1].copy()
        for kernel in ("gaussian", "logistic"):
            source = (r, x, .8, *K.moments(r, x, 231))
            target = (s, x, .9, *K.moments(s, x, 231))
            points = x[2:-2]
            old = K.invert(K.cdf_at(points, *source, kernel), *target, kernel)
            np.testing.assert_array_equal(K._equivalent(points, source, target, kernel), old)

    def test_uniform_plateau_still_refused(self):
        r = np.zeros(11); r[[0, -1]] = .5
        with self.assertRaisesRegex(ValueError, "tek bir eşdeğeri yoktur"):
            K.kernel_equate("EG", kernel="uniform", r=r, s=r, N=100, M=100)

    def test_previous_extreme_tail_reference(self):
        r, s = np.zeros(51), np.zeros(51)
        r[38:49] = [1,3,9,25,60,90,60,25,9,3,1]
        s[36:47] = [2,5,9,25,60,90,60,25,9,4,1]
        n, m = r.sum(), s.sum(); r /= n; s /= m
        x = np.arange(51.)
        y = K._equivalent(x, (r,x,.5132399806761586,*K.moments(r,x,n)),
                         (s,x,.5047173083899815,*K.moments(s,x,m)), "gaussian")
        np.testing.assert_allclose(y[[0,10,20,30]],
            [-1.6467396439680965,8.2499655986737177,18.14507565575627,28.032858486847855],
            atol=1e-9, rtol=0)
