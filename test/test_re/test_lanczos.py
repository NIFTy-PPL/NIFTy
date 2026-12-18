#!/usr/bin/env python3

# SPDX-License-Identifier: GPL-2.0+ OR BSD-2-Clause

import sys
from functools import partial
from operator import matmul

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse.linalg as ssl
from jax import random
from numpy.testing import assert_allclose
from scipy.spatial import distance_matrix

import nifty.re as jft
from nifty.re.num.lanczos import (
    _gauss_unit,
    _lanczos_tridiag,
    _radau_unit,
    _slq_gauss_radau,
    lanczos_eigsh,
)

jax.config.update("jax_enable_x64", True)

pmp = pytest.mark.parametrize


def matern_kernel(distance, scale, cutoff, dof):
    from jax.scipy.special import gammaln
    from scipy.special import kv

    reg_dist = jnp.sqrt(2 * dof) * distance / cutoff
    cov = (
        scale**2
        * 2 ** (1 - dof)
        / jnp.exp(gammaln(dof))
        * (reg_dist) ** dof
        * kv(dof, reg_dist)
    )
    # NOTE, this is not safe for differentiating because `cov` still may
    # contain NaNs
    return jnp.where(distance < 1e-8 * cutoff, scale**2, cov)


@pmp("seed", tuple(range(12, 44, 5)))
@pmp("shape0", (128, 64))
def test_lanczos_tridiag(seed, shape0):
    rng = np.random.default_rng(seed)
    rng_key = random.PRNGKey(rng.integers(12, 42))

    m = rng.normal(size=(shape0,) * 2)
    m = m @ m.T  # ensure positive-definiteness

    v = random.rademacher(rng_key, (shape0,), float)
    tridiag, vecs = jft.lanczos.lanczos_tridiag(partial(matmul, m), v, order=shape0)
    m_est = vecs.T @ tridiag @ vecs

    assert_allclose(m_est, m, atol=1e-13, rtol=1e-13)


def test_lanczos_tridiag_pads_after_breakdown_and_preserves_shape():
    v = jnp.arange(1.0, 5.0).reshape((2, 2))
    tridiag, vecs = jft.lanczos.lanczos_tridiag(lambda x: 2.0 * x, v, order=4)

    assert tridiag.shape == (4, 4)
    assert vecs.shape == (4, 2, 2)
    assert_allclose(tridiag, jnp.diag(jnp.array([2.0, 0.0, 0.0, 0.0])))
    assert_allclose(vecs[0], v / jnp.linalg.norm(v))
    assert_allclose(vecs[1:], 0.0)


def _random_pd_matrix(n, min_eigenvalue=0.1, *, seed=None):
    """
    Generates a random n x n positive definite matrix with stable slogdet.
    Ensures minimum eigenvalue is at least min_eigenvalue for stability.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, n))
    tril = np.tril(x)
    diag = np.diag(tril).clip(min_eigenvalue, None)
    np.fill_diagonal(tril, diag)
    sym = tril @ tril.T
    return sym


@pmp("seed", tuple(range(12, 44, 5)))
@pmp("shape0", (128, 64))
def test_stochastic_lq_logdet(seed, shape0, lq_order=15, n_lq_samples=10):
    rng = np.random.default_rng(seed)
    rng_key = random.PRNGKey(rng.integers(12, 42))
    m = _random_pd_matrix(shape0, min_eigenvalue=1.0, seed=rng.integers(0, 10))
    m *= 10  # make eigenvalues a bit larger

    _, logdet = jnp.linalg.slogdet(m)
    logdet_est = jft.stochastic_lq_logdet(m, lq_order, n_lq_samples, rng_key)
    assert_allclose(logdet_est, logdet, rtol=0.8, atol=10.0)
    print(f"{logdet=} :: {logdet_est=}", file=sys.stderr)


def test_stochastic_logdet_from_lanczos_uses_shared_quadrature():
    tridiag = jnp.array([[2.0, 0.5], [0.5, 3.0]])
    evals, evecs = jnp.linalg.eigh(tridiag)
    expected = 2.0 * jnp.sum(evecs[0] ** 2 * jnp.log(evals))

    estimate = jft.stochastic_logdet_from_lanczos(
        jnp.stack((tridiag, tridiag)), matrix_shape0=2
    )

    assert_allclose(estimate, expected, atol=1e-12)


def test_stochastic_lq_logdet_callable_preserves_dtype_and_cmap():
    diagonal = jnp.array([1.25, 2.0, 3.5], dtype=jnp.float32)
    matrix = jnp.diag(diagonal)
    cmap_calls = []

    def cmap(fn):
        cmap_calls.append(fn)
        return jax.vmap(fn)

    estimate = jft.stochastic_lq_logdet(
        lambda x: matrix @ x,
        order=3,
        n_samples=5,
        key=random.PRNGKey(11),
        shape0=3,
        dtype=jnp.float32,
        cmap=cmap,
    )

    assert estimate.dtype == jnp.float32
    assert cmap_calls
    assert_allclose(estimate, jnp.sum(jnp.log(diagonal)), rtol=2e-6)


@pmp("as_callable", [False, True])
def test_slq_exact_diagonal_with_extra_function_and_remainder_batch(as_callable):
    diagonal = jnp.array([1.25, 2.0, 3.5, 6.0])
    matrix = jnp.diag(diagonal)
    operator = (lambda x: matrix @ x) if as_callable else matrix
    kwargs = {"n": diagonal.size} if as_callable else {}

    result = _slq_gauss_radau(
        operator,
        jnp.log,
        order=diagonal.size,
        num_samples=5,
        key=random.PRNGKey(0),
        probe_batch_size=2,
        extra_fns={"inv": lambda x: 1.0 / x - 1.0},
        **kwargs,
    )

    assert_allclose(result["estimate"], jnp.sum(jnp.log(diagonal)), atol=1e-12)
    assert_allclose(
        result["extra_inv_estimate"],
        jnp.sum(1.0 / diagonal - 1.0),
        atol=1e-12,
    )
    assert_allclose(result["stochastic_se"], 0.0, atol=1e-12)
    assert "radau_lo" not in result


def test_slq_single_probe_with_extra_function():
    diagonal = jnp.array([1.5, 2.5, 4.0])
    result = _slq_gauss_radau(
        jnp.diag(diagonal),
        jnp.log,
        order=diagonal.size,
        num_samples=1,
        key=random.PRNGKey(10),
        extra_fns={"inv": lambda x: 1.0 / x - 1.0},
    )

    assert_allclose(result["estimate"], jnp.sum(jnp.log(diagonal)), atol=1e-12)
    assert_allclose(
        result["extra_inv_estimate"],
        jnp.sum(1.0 / diagonal - 1.0),
        atol=1e-12,
    )
    assert jnp.isnan(result["stochastic_se"])
    assert jnp.isnan(result["extra_inv_se"])


def test_slq_handles_early_breakdown():
    diagonal = jnp.full((4,), 2.5)
    result = _slq_gauss_radau(
        jnp.diag(diagonal),
        jnp.log,
        order=4,
        num_samples=3,
        key=random.PRNGKey(1),
    )
    assert_allclose(result["estimate"], 4 * jnp.log(2.5), atol=1e-12)


def test_slq_deflates_exact_eigenvector():
    diagonal = jnp.array([1.5, 2.5, 4.0, 7.0])
    deflate = jnp.eye(4)[:, -1:]
    result = _slq_gauss_radau(
        jnp.diag(diagonal),
        jnp.log,
        order=3,
        num_samples=4,
        key=random.PRNGKey(2),
        deflate_eigvecs=deflate,
    )
    assert_allclose(result["estimate"], jnp.sum(jnp.log(diagonal[:-1])), atol=1e-12)


def test_slq_jit_matches_eager():
    matrix = jnp.diag(jnp.array([1.25, 2.0, 3.5]))

    def run(key):
        return _slq_gauss_radau(
            matrix,
            jnp.log,
            order=3,
            num_samples=5,
            key=key,
            probe_batch_size=2,
        )

    key = random.PRNGKey(3)
    eager = run(key)
    compiled = jax.jit(run)(key)
    for name in eager:
        assert_allclose(compiled[name], eager[name], atol=1e-12)


def test_slq_uses_float32_when_x64_is_disabled():
    x64_enabled = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", False)
    try:
        diagonal = jnp.ones(4, dtype=jnp.float32)
        result = _slq_gauss_radau(
            jnp.diag(diagonal),
            jnp.log,
            order=4,
            num_samples=2,
            key=random.PRNGKey(4),
        )
        assert result["estimate"].dtype == jnp.float32
        assert jnp.isfinite(result["estimate"])
        assert_allclose(result["estimate"], jnp.sum(jnp.log(diagonal)), rtol=2e-6)
    finally:
        jax.config.update("jax_enable_x64", x64_enabled)


@pmp("reorthogonalize", ["partial", "full"])
def test_slq_reorthogonalization_modes_are_traceable(reorthogonalize):
    diagonal = jnp.array([1.25, 2.0, 3.5, 6.0])

    def run(key):
        return _slq_gauss_radau(
            jnp.diag(diagonal),
            jnp.log,
            order=diagonal.size,
            num_samples=3,
            key=key,
            reorthogonalize=reorthogonalize,
            reorth_k=2,
        )

    key = random.PRNGKey(5)
    eager = run(key)
    compiled = jax.jit(run)(key)
    expected = jnp.sum(jnp.log(diagonal))

    assert_allclose(eager["estimate"], expected, atol=1e-12)
    assert_allclose(compiled["estimate"], expected, atol=1e-12)


def test_slq_order_one_radau_uses_forced_endpoints():
    result = _slq_gauss_radau(
        jnp.diag(jnp.array([1.0, 4.0])),
        jnp.log,
        order=1,
        num_samples=3,
        key=random.PRNGKey(6),
        lam_min=1.0,
        lam_max=4.0,
        compute_radau=True,
    )

    assert_allclose(result["radau_lo"], 0.0, atol=1e-12)
    assert_allclose(result["radau_hi"], 2.0 * jnp.log(4.0), atol=1e-12)
    assert result["quadrature_width"] > 0.0


def test_radau_reports_endpoint_too_close_to_leading_spectrum():
    value = _radau_unit(
        alpha=jnp.array([2.0 - 1e-14, 1.5]),
        off=jnp.array([0.25]),
        mu=jnp.asarray(2.0),
        f=jnp.log,
        eps=1e-12,
        clip_eigs=True,
        eig_clip=1e-300,
        clip_eigs_max=None,
        nan_to_num=False,
    )

    assert jnp.isnan(value)


@pmp("f, shift", [(jnp.log, 1.0), (jnp.log1p, 0.0)])
def test_radau_lower_endpoint_and_gauss_bracket_each_probe(f, shift):
    # Golub-Meurant: for log and log1p, Radau(lam_min) <= z^T f(A) z <= Gauss.
    rng = np.random.default_rng(0)
    n, order = 80, 6
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    spectrum = shift + 1e2 / np.arange(1, n + 1) ** 1.5
    matrix = (q * spectrum) @ q.T
    f_matrix = (q * np.asarray(f(spectrum))) @ q.T
    kw = dict(clip_eigs=True, eig_clip=1e-300, clip_eigs_max=None, nan_to_num=False)
    for _ in range(10):
        z = rng.choice([-1.0, 1.0], n)
        alpha, off, _ = _lanczos_tridiag(
            jnp.asarray(z / np.sqrt(n)),
            lambda v: jnp.asarray(matrix) @ v,
            order=order,
            eps=1e-12,
            reorth_mode=2,
            reorth_k=6,
        )
        exact = z @ f_matrix @ z
        gauss = n * float(_gauss_unit(alpha, off, f, **kw))
        lower = n * float(_radau_unit(alpha, off, shift, f, eps=1e-12, **kw))
        lam_max = 1.01 * spectrum.max()
        upper = n * float(_radau_unit(alpha, off, lam_max, f, eps=1e-12, **kw))
        assert lower < exact < gauss <= upper


def test_radau_is_exact_when_its_nodes_are_the_spectrum():
    # Five distinct eigenvalues including lam_min: the 5-node Radau rule with a
    # node fixed at lam_min reproduces the spectral measure exactly.
    rng = np.random.default_rng(1)
    spectrum = np.repeat([1.0, 2.0, 3.0, 5.0, 8.0], 8)
    n = spectrum.size
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    matrix = (q * spectrum) @ q.T
    z = rng.choice([-1.0, 1.0], n)
    alpha, off, _ = _lanczos_tridiag(
        jnp.asarray(z / np.sqrt(n)),
        lambda v: jnp.asarray(matrix) @ v,
        order=5,
        eps=1e-12,
        reorth_mode=2,
        reorth_k=6,
    )
    kw = dict(clip_eigs=True, eig_clip=1e-300, clip_eigs_max=None, nan_to_num=False)
    exact = z @ ((q * np.log(spectrum)) @ q.T) @ z
    radau = n * float(_radau_unit(alpha, off, 1.0, jnp.log, eps=1e-12, **kw))
    assert_allclose(radau, exact, rtol=1e-10)


def test_slq_radau_brackets_extra_functions_from_the_other_side():
    # Rademacher probes on a diagonal matrix see the exact trace. With fewer
    # Lanczos steps than distinct eigenvalues, Gauss and Radau(lam_min) bracket
    # it: from above for log, from below for 1/x.
    spectrum = jnp.repeat(jnp.array([1.0, 2.0, 3.0, 5.0, 8.0]), 8)
    kwargs = dict(
        num_samples=3,
        key=random.PRNGKey(0),
        lam_min=1.0,
        lam_max=10.0,
        compute_radau=True,
        reorthogonalize="full",
    )
    inv = lambda x: 1.0 / x
    result = _slq_gauss_radau(
        jnp.diag(spectrum), jnp.log, 3, extra_fns={"inv": inv}, **kwargs
    )
    inv_only = _slq_gauss_radau(jnp.diag(spectrum), inv, 3, **kwargs)

    exact_log = float(jnp.sum(jnp.log(spectrum)))
    exact_inv = float(jnp.sum(1.0 / spectrum))
    assert result["radau_lo"] < exact_log < result["estimate"]
    assert result["extra_inv_estimate"] < exact_inv < result["extra_inv_radau_lo"]
    assert_allclose(result["extra_inv_radau_lo"], inv_only["radau_lo"], rtol=1e-12)


def test_slq_radau_is_opt_in_without_an_extra_lanczos_pass():
    matrix = jnp.diag(jnp.array([1.25, 2.0, 3.5]))

    def run(*, compute_radau):
        calls = []

        def count_matvec(x):
            jax.debug.callback(lambda _: calls.append(None), x)
            return matrix @ x

        result = _slq_gauss_radau(
            count_matvec,
            jnp.log,
            order=3,
            num_samples=3,
            key=random.PRNGKey(5),
            n=3,
            probe_batch_size=2,
            lam_min=1.25,
            lam_max=3.5,
            compute_radau=compute_radau,
        )
        result["estimate"].block_until_ready()
        return result, len(calls)

    gauss, gauss_calls = run(compute_radau=False)
    radau, radau_calls = run(compute_radau=True)

    assert "radau_lo" not in gauss
    assert "radau_lo" in radau
    assert radau_calls == gauss_calls


def _spd(eigenvalues, seed=0):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((eigenvalues.size,) * 2))
    return (q * eigenvalues) @ q.T, q


_N_EIGSH = 300
_SPECTRA = {
    "decaying": 1 + 1e4 * np.exp(-np.arange(_N_EIGSH) / 8),
    "clustered": np.concatenate(
        [
            101 + 1e-4 * np.arange(5),
            51 + 1e-4 * np.arange(5),
            1 + 10 * np.random.default_rng(1).random(_N_EIGSH - 10),
        ]
    ),
    "gap_free": np.linspace(1, 2, _N_EIGSH),
}


def _check_eigenpairs(A, vals, vecs, info, true, atol):
    k = true.size
    vals, vecs = np.asarray(vals, np.float64), np.asarray(vecs, np.float64)
    assert int(info["n_converged"]) == k
    assert_allclose(vals, true, rtol=0, atol=atol)
    residuals = np.linalg.norm(A @ vecs.T - vecs.T * vals, axis=0)
    assert np.all(residuals <= atol)
    assert_allclose(info["residuals"], residuals, rtol=0, atol=atol)
    assert_allclose(vecs @ vecs.T, np.eye(k), atol=atol / np.max(true))


@pmp("dtype", (np.float64, np.float32))
@pmp("spectrum", tuple(_SPECTRA))
def test_lanczos_eigsh_matches_arpack(spectrum, dtype):
    k, lam = 10, _SPECTRA[spectrum]
    A, _ = _spd(lam)
    A_dt = A.astype(dtype)
    v0 = np.random.default_rng(2).standard_normal(_N_EIGSH).astype(dtype)
    n_arpack = [0]

    def counted(x):
        n_arpack[0] += 1
        return A_dt @ x

    op = ssl.LinearOperator(A.shape, matvec=counted, dtype=dtype)
    ref = np.sort(ssl.eigsh(op, k, which="LA", v0=v0, tol=0)[0])[::-1]
    mat = partial(matmul, jnp.asarray(A_dt))
    vals, vecs, info = lanczos_eigsh(mat, jnp.asarray(v0), k)

    assert vals.dtype == vecs.dtype == dtype
    # Rounding A to float32 moves its eigenvalues by up to eps * ||A||.
    atol = 30 * np.finfo(dtype).eps * np.max(lam)
    true = np.sort(lam)[::-1][:k]
    assert_allclose(ref, true, rtol=0, atol=atol)
    _check_eigenpairs(A, vals, vecs, info, true, atol)
    assert int(info["n_matvec"]) <= 1.25 * n_arpack[0]


def test_lanczos_eigsh_in_chunks_matches_arpack_in_batches():
    # ARPACK in batches of `chunk` pairs, with the eigenvectors of earlier
    # batches projected out, as `estimate_evidence_lower_bound` calls it.
    k, chunk, lam = 12, 4, _SPECTRA["clustered"]
    A, _ = _spd(lam)
    v0 = np.random.default_rng(10).standard_normal(_N_EIGSH)
    found, n_arpack = np.zeros((_N_EIGSH, 0)), [0]
    for _ in range(k // chunk):

        def projected(x, F=found):
            n_arpack[0] += 1
            y = A @ (x - F @ (F.T @ x))
            return y - F @ (F.T @ y)

        op = ssl.LinearOperator(A.shape, matvec=projected, dtype=float)
        found = np.hstack((found, ssl.eigsh(op, chunk, which="LA", v0=v0, tol=0)[1]))
    calls = []
    vals, vecs, info = lanczos_eigsh(
        partial(matmul, jnp.asarray(A)),
        jnp.asarray(v0),
        k,
        chunk=chunk,
        callback=lambda vals, vecs, info: calls.append((vals.size, vecs.shape[0])),
    )
    assert calls == [(4, 4), (8, 8), (12, 12)]
    true = np.sort(lam)[::-1][:k]
    _check_eigenpairs(A, vals, vecs, info, true, 30 * np.finfo(float).eps * true[0])
    assert int(info["n_matvec"]) <= n_arpack[0]


def test_lanczos_eigsh_callback_stops_the_solve():
    k, lam = 10, _SPECTRA["decaying"]
    A, _ = _spd(lam)
    v0 = np.random.default_rng(8).standard_normal(_N_EIGSH)
    sizes = []

    def callback(vals, vecs, info):
        sizes.append(int(info["n_converged"]))
        return vals.size >= 4

    vals, vecs, info = lanczos_eigsh(
        partial(matmul, jnp.asarray(A)), jnp.asarray(v0), k, chunk=2, callback=callback
    )
    assert sizes == [2, 4]
    _check_eigenpairs(A, vals, vecs, info, lam[:4], 1e-12 * lam[0])


def test_lanczos_eigsh_matches_arpack_on_a_nifty_metric():
    cfm = jft.CorrelatedFieldMaker("cf")
    cfm.set_amplitude_total_offset(offset_mean=0.0, offset_std=(1e-3, 1e-4))
    cfm.add_fluctuations(
        (64,),
        distances=1.0 / 64,
        fluctuations=(1.0, 0.1),
        loglogavgslope=(-3.0, 0.1),
        flexibility=None,
        asperity=None,
        prefix="ax",
    )
    cf = cfm.finalize()
    forward = jft.Model(lambda x: jnp.exp(cf(x)), init=cf.init)
    pos = jft.random_like(random.PRNGKey(5), forward.domain)
    lh = jft.Gaussian(forward(pos), lambda x: x / 0.01**2).amend(forward)
    flat, unravel = jax.flatten_util.ravel_pytree(pos)

    @jax.jit
    def metric(x):
        return jax.flatten_util.ravel_pytree(lh.metric(pos, unravel(x)))[0] + x

    n, k = flat.size, 8
    A = np.column_stack([metric(e) for e in np.eye(n)])
    true = np.linalg.eigvalsh(A)[::-1][:k]
    v0 = np.random.default_rng(3).standard_normal(n)
    op = ssl.LinearOperator((n, n), lambda x: np.asarray(metric(x)), dtype=float)
    ref = np.sort(ssl.eigsh(op, k, which="LA", v0=v0, tol=0)[0])[::-1]
    vals, vecs, info = lanczos_eigsh(metric, jnp.asarray(v0), k)

    atol = 30 * np.finfo(np.float64).eps * true[0]
    assert_allclose(ref, true, rtol=0, atol=atol)
    _check_eigenpairs(A, vals, vecs, info, true, atol)


def test_lanczos_eigsh_multiple_eigenvalue():
    # 1 + J^T J has the eigenvalue 1 with multiplicity n - rank; the Krylov
    # space of one vector holds a single copy, the others need fresh vectors.
    rng = np.random.default_rng(4)
    n, rank, k = 60, 5, 12
    J = rng.standard_normal((rank, n))
    A = np.eye(n) + J.T @ J
    vals, vecs, info = lanczos_eigsh(
        partial(matmul, jnp.asarray(A)), jnp.asarray(rng.standard_normal(n)), k
    )
    true = np.linalg.eigvalsh(A)[::-1][:k]
    _check_eigenpairs(A, vals, vecs, info, true, 1e-12 * true[0])


def test_lanczos_eigsh_repeated_largest_eigenvalue():
    # Without deflating the copies found so far, their residual estimates stay
    # above tol while further copies grow in, and nothing converges.
    n, k = 200, 20
    lam = np.concatenate([np.full(15, 5.0), np.linspace(1, 4, n - 15)])
    A, _ = _spd(lam, seed=1)
    v0 = np.random.default_rng(11).standard_normal(n)
    vals, vecs, info = lanczos_eigsh(
        partial(matmul, jnp.asarray(A)), jnp.asarray(v0), k, chunk=5, maxiter=100
    )
    true = np.sort(lam)[::-1][:k]
    _check_eigenpairs(A, vals, vecs, info, true, 1e-12 * true[0])


def test_lanczos_eigsh_dense_tail_below_a_large_eigenvalue():
    # Ritz values of the wanted tail lie closer than m * eps * ||A||: they
    # must not be grouped as copies of one eigenvalue and locked unconverged.
    n, k, top = 300, 10, 1e10
    lam = np.concatenate([[top, top / 2, top / 5], 3.0 - 1e-6 * np.arange(n - 3)])
    A, _ = _spd(lam)
    v0 = np.random.default_rng(2).standard_normal(n)
    vals, vecs, info = lanczos_eigsh(
        partial(matmul, jnp.asarray(A)), jnp.asarray(v0), k
    )
    floor = np.finfo(np.float64).eps * top
    res = np.linalg.norm(A @ vecs.T - vecs.T * vals, axis=0)
    assert np.max(np.abs(vals - np.linalg.eigvalsh(A)[::-1][:k])) <= 4 * floor
    assert np.max(res) <= 10 * floor


def test_lanczos_eigsh_float32_basis_stays_orthogonal_at_large_n():
    # Summed in float32, the Gram-Schmidt coefficients lose about sqrt(n) eps,
    # and so does the orthogonality of the basis and the eigenvectors.
    n, k = 300_000, 10
    rng = np.random.default_rng(0)
    d = rng.permutation(1 + 1e4 * np.exp(-np.arange(n) / 30.0)).astype(np.float32)
    dj, v0 = jnp.asarray(d), jnp.asarray(rng.standard_normal(n), jnp.float32)
    vals, vecs, _ = lanczos_eigsh(lambda x: dj * x, v0, k)
    v, eps = vecs.astype(np.float64), np.finfo(np.float32).eps
    assert np.max(np.abs(v @ v.T - np.eye(k))) < 20 * eps
    res = np.linalg.norm(v * d - vals[:, None].astype(np.float64) * v, axis=1)
    assert np.max(res) < 20 * eps * vals[0]


@pmp("k, chunk, ncv", ((8, 2, 10), (9, 1, 10), (11, 3, 6)))
def test_lanczos_eigsh_exhausted_space(k, chunk, ncv):
    # Locked pairs plus basis vectors exceed the 12 dimensions: the zero rows
    # of the basis must not pass for Ritz values 0 above the wanted negative
    # eigenvalues nor be kept at a restart, and a cycle that starts from a
    # zero row needs a fresh vector.
    lam = np.array([5.0, 4.0, 3.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6, -7, -8, -9])
    A, _ = _spd(lam, seed=7)
    rng = np.random.default_rng(7)
    vals, vecs, info = lanczos_eigsh(
        partial(matmul, jnp.asarray(A)),
        jnp.asarray(rng.standard_normal(12)),
        k,
        chunk=chunk,
        ncv=ncv,
    )
    _check_eigenpairs(A, vals, vecs, info, lam[:k], 1e-12 * lam[0])


def test_lanczos_eigsh_invariant_start_subspace():
    # Starting from two eigenvectors of a diagonal matrix, the Krylov space
    # stays exactly in their span; only fresh random vectors find the rest.
    lam = np.linspace(10, 1, 50)
    A = np.diag(lam)
    vals, vecs, info = lanczos_eigsh(
        partial(matmul, jnp.asarray(A)), jnp.asarray(np.eye(50)[[2, 5]]), 5
    )
    _check_eigenpairs(A, vals, vecs, info, lam[:5], 1e-12 * lam[0])


def test_lanczos_eigsh_full_basis():
    rng = np.random.default_rng(5)
    n, k = 20, 5
    A, _ = _spd(rng.uniform(1, 10, n))
    vals, vecs, info = lanczos_eigsh(
        partial(matmul, jnp.asarray(A)), jnp.asarray(rng.standard_normal(n)), k, ncv=n
    )
    assert int(info["n_matvec"]) == n and int(info["n_restarts"]) == 1
    true = np.linalg.eigvalsh(A)[::-1][:k]
    _check_eigenpairs(A, vals, vecs, info, true, 1e-12 * true[0])


def test_lanczos_eigsh_warm_start():
    k, lam = 10, _SPECTRA["decaying"]
    A, q = _spd(lam)
    mat = partial(matmul, jnp.asarray(A))
    v0 = np.random.default_rng(6).standard_normal(_N_EIGSH)
    *_, cold = lanczos_eigsh(mat, jnp.asarray(v0), k)
    vals, vecs, warm = lanczos_eigsh(mat, jnp.asarray(q[:, :k].T), k)
    # The first k Lanczos steps span the given eigenvectors: all converge at
    # the first restart.
    assert int(warm["n_restarts"]) == 1 < int(cold["n_restarts"])
    assert int(warm["n_matvec"]) < int(cold["n_matvec"])
    *_, capped = lanczos_eigsh(mat, jnp.asarray(v0), k, maxiter=1)
    assert int(capped["n_restarts"]) == 1 and int(capped["n_converged"]) < k
    _check_eigenpairs(A, vals, vecs, warm, lam[:k], 1e-12 * lam[0])


@pmp("chunk", (None, 3))
def test_lanczos_eigsh_residual_estimates(chunk):
    # A loose tol leaves residuals well above rounding, so each estimate can
    # be matched to its own pair, including the coupling to pairs locked
    # before it, which locking leaves out of the basis.
    k, tol, lam = 10, 1e-6, _SPECTRA["gap_free"]
    A, _ = _spd(lam)
    v0 = np.random.default_rng(9).standard_normal(_N_EIGSH)
    vals, vecs, info = lanczos_eigsh(
        partial(matmul, jnp.asarray(A)), jnp.asarray(v0), k, chunk=chunk, tol=tol
    )
    residuals = np.linalg.norm(A @ vecs.T - vecs.T * vals, axis=0)
    assert np.ptp(residuals) > 0.1 * np.max(residuals) > 1e3 * np.finfo(float).eps
    atol = 30 * np.finfo(np.float64).eps * lam.max()
    assert_allclose(info["residuals"], residuals, rtol=1e-3, atol=atol)


def _first_cycle(monkeypatch, n, k, dtype=float, **kwargs):
    """Jaxpr and compiled memory of the first restart cycle of a solve."""
    seen, jit = [], jax.jit

    def spy(f, **options):
        jitted = jit(f, **options)

        def call(*args):
            if f.__name__ == "cycle" and not seen:
                memory = jitted.lower(*args).compile().memory_analysis()
                seen.append((str(jax.make_jaxpr(f)(*args)), memory))
            return jitted(*args)

        return call

    monkeypatch.setattr(jax, "jit", spy)
    d = jnp.linspace(1.0, 100.0, n, dtype=dtype)
    lanczos_eigsh(lambda x: d * x, jnp.ones(n, dtype), k, maxiter=1, **kwargs)
    return seen[0]


def test_lanczos_eigsh_compiles_one_cycle(monkeypatch):
    # The chunks fill the slots of a fixed signature, so that one compilation
    # (and one trace of the operator) serves the whole solve.
    traces, jit = [], jax.jit

    def spy(f, **options):
        def traced(*args):
            traces.append(f.__name__)
            return f(*args)

        return jit(traced, **options)

    monkeypatch.setattr(jax, "jit", spy)
    A, _ = _spd(_SPECTRA["decaying"])
    *_, info = lanczos_eigsh(
        partial(matmul, jnp.asarray(A)), jnp.ones(_N_EIGSH), 12, chunk=4
    )
    assert int(info["n_converged"]) == 12 and traces.count("cycle") == 1


@pmp("dtype", (np.float32, np.float64))
@pmp("k, chunk", ((10, 10), (40, 4)))
def test_lanczos_eigsh_updates_the_basis_in_place(monkeypatch, dtype, k, chunk):
    n, ncv = 20_000, 21
    _, memory = _first_cycle(monkeypatch, n, k, dtype, ncv=ncv, chunk=chunk)
    # The basis and the current chunk are donated and updated in place; the
    # temporaries are a few vectors, also with many chunks, while a copy of
    # the basis alone would be 22.
    vector = n * np.dtype(dtype).itemsize
    vectors = (ncv + 1 + chunk) * vector
    assert memory.alias_size_in_bytes >= vectors
    assert memory.temp_size_in_bytes < 8 * vector
    # The array the operator closes over is an argument, not a constant.
    assert memory.argument_size_in_bytes >= vectors + vector


def test_lanczos_eigsh_products_use_highest_precision(monkeypatch):
    # TF32 matmuls (the float32 default on recent NVIDIA GPUs) would lose
    # orthogonality; the operator here has no products of its own.
    jaxpr, _ = _first_cycle(monkeypatch, 50, 4, chunk=2)
    n_dots = jaxpr.count("dot_general[")
    assert n_dots > 0
    assert jaxpr.count("precision=(Precision.HIGHEST, Precision.HIGHEST)") == n_dots


@pmp(
    "k, chunk, ncv",
    ((0, None, 5), (5, None, 5), (5, None, 31), (5, 6, 20), (30, None, 30)),
)
def test_lanczos_eigsh_rejects_bad_sizes(k, chunk, ncv):
    with pytest.raises(ValueError, match="ncv"):
        lanczos_eigsh(lambda x: x, jnp.ones(30), k, chunk=chunk, ncv=ncv)


def test_lanczos_eigsh_rejects_non_finite_values():
    with pytest.raises(ValueError, match="nonzero"):
        lanczos_eigsh(lambda x: x, jnp.zeros(30), 5)
    # Raised after the first restart cycle, not after maxiter.
    with pytest.raises(FloatingPointError):
        lanczos_eigsh(lambda x: x * jnp.nan, jnp.ones(30), 5, maxiter=2)
