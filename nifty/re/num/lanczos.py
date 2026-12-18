# SPDX-License-Identifier: GPL-2.0+ OR BSD-2-Clause
from __future__ import annotations

from functools import partial
from typing import Callable, Dict, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax import random

Array = jnp.ndarray
Matvec = Callable[[Array], Array]


def lanczos_tridiag(
    mat: Callable[[jnp.ndarray], jnp.ndarray],
    v: jnp.ndarray,
    *,
    order: int,
    tol: float = 1e-12,
    # n_reortho_steps: int = 10,
):
    """Compute a Lanczos tridiagonal and its orthonormal projection matrix.

    The tridiagonal matrix is of shape (order x order) and the stack of vectors
    has shape ``(order,) + v.shape``. The output is padded with zeros after an
    early Lanczos breakdown.
    """
    if order < 1:
        raise ValueError("order must be >= 1")
    v = jnp.asarray(v)
    shape = v.shape
    n = v.size

    def flat_matvec(v_flat):
        result = jnp.asarray(mat(v_flat.reshape(shape)))
        if result.shape != shape:
            raise ValueError(
                f"shape of `mat(v)` {result.shape!r} incompatible with {shape!r}"
            )
        return result.reshape((n,))

    norm = jnp.linalg.norm(v)
    v1 = (v / norm).reshape((n,))
    alpha, off, _, basis = _lanczos_tridiag(
        v1,
        flat_matvec,
        order=order,
        eps=tol,
        reorth_mode=2,
        reorth_k=order,
        return_basis=True,
    )
    return _dense_tridiag(alpha, off), basis.reshape((order,) + shape)


def stochastic_logdet_from_lanczos(
    tridiag_stack: jnp.ndarray,
    matrix_shape0: int,
    func: Callable = jnp.log,
    *,
    tol=1e-14,
):
    """Estimate a matrix trace from a stack of Lanczos tridiagonals."""
    tridiag_stack = jnp.asarray(tridiag_stack)
    if tridiag_stack.ndim != 3 or tridiag_stack.shape[-2] != tridiag_stack.shape[-1]:
        raise ValueError("tridiag_stack must have shape (num_samples, order, order)")

    alpha = jnp.diagonal(tridiag_stack, axis1=-2, axis2=-1)
    off = jnp.diagonal(tridiag_stack, offset=1, axis1=-2, axis2=-1)
    estimates = jax.vmap(
        lambda a, o: _gauss_unit(
            a,
            o,
            func,
            clip_eigs=False,
            eig_clip=tol,
            clip_eigs_max=None,
            nan_to_num=False,
            discard_eigs_below=tol,
        )
    )(alpha, off)
    return jnp.asarray(matrix_shape0, estimates.dtype) * jnp.mean(estimates)


def stochastic_lq_logdet(
    mat: Union[jnp.ndarray, Callable],
    order: int,
    n_samples: int,
    key: Union[int, jnp.ndarray],
    *,
    shape0: Optional[int] = None,
    dtype=None,
    cmap=jax.vmap,
):
    """Estimate a log-determinant with stochastic Lanczos quadrature."""
    if not isinstance(key, jnp.ndarray):
        key = random.PRNGKey(key)

    if callable(mat) and shape0 is None:
        msg = "shape0 must be provided if `mat` is callable or has no shape attribute"
        raise ValueError(msg)
    if not callable(mat):
        mat = jnp.asarray(mat)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError("mat must be a square matrix")
        if shape0 is not None and shape0 != mat.shape[0]:
            raise ValueError("shape0 does not match the matrix dimension")
        shape0 = mat.shape[0]

    result = _slq_gauss_radau(
        mat,
        jnp.log,
        order,
        n_samples,
        key=key,
        n=shape0,
        dtype=dtype,
        cmap=cmap,
        probe_batch_size=n_samples,
        reorthogonalize="full",
    )
    return result["estimate"]


def lanczos_eigsh(
    mat: Matvec,
    v0: Array,
    k: int,
    *,
    ncv: Optional[int] = None,
    chunk: Optional[int] = None,
    tol: float = 0.0,
    maxiter: Optional[int] = None,
    callback: Optional[Callable] = None,
):
    """Largest eigenpairs of a symmetric operator by thick-restart Lanczos.

    Matrix-free counterpart of ``scipy.sparse.linalg.eigsh(A, k, which="LA")``
    in JAX (Wu & Simon 2000; for symmetric operators equivalent to ARPACK's
    implicitly restarted Lanczos with exact shifts and to Krylov-Schur).
    Converged pairs are locked: they leave the Lanczos basis for a separate
    store that grows in chunks of `chunk` vectors, and every new Lanczos
    vector is orthogonalized twice (classical Gram-Schmidt) against both. A
    vector that is numerically in their span is replaced by a random one, as
    in ARPACK. Each restart cycle is one jitted call that updates the basis
    and the current chunk in place; the loop over the cycles runs in Python,
    so `callback` can save, log or stop after each chunk. All products of
    vectors use ``lax.Precision.HIGHEST``, so float32 solves keep their
    precision on GPUs that default to TF32; in float32, the second
    Gram-Schmidt pass sums its products in float64 if x64 is enabled, which
    keeps the basis orthogonal to a few eps also at large n.

    As for ARPACK, the Krylov space of one start vector holds one copy of a
    repeated eigenvalue; further copies grow in from rounding errors and
    random restarts only. Copies of an exactly repeated eigenvalue among the
    wanted ones can therefore be missed, and smaller eigenvalues returned in
    their place with small residuals, when the solve converges first; ARPACK
    in batches, each from a new random vector, is more robust there. With
    ``tol=0`` and a small `ncv`, such copies can also stall the solve until
    `maxiter`; a small positive `tol` or a larger `ncv` avoids that.

    Parameters
    ----------
    mat :
        Symmetric linear map on flat vectors of the shape and dtype of `v0`;
        it is traced once per solve. Arrays it closes over are passed to the
        compiled restart cycle as arguments, not compiled into it (except
        those closed over inside a jitted function). If it returns non-finite
        values, the solve raises a `FloatingPointError`.
    v0 :
        Start vector of shape ``(n,)``. Its real floating dtype is the working
        precision. A stack of shape ``(p, n)`` is a warm start: its rows are
        normalized and summed, so the first ``p`` Lanczos steps span them if
        they are (close to) eigenvectors of `mat`.
    k :
        Number of wanted eigenpairs, ``k < n``.
    ncv :
        Number of Lanczos basis vectors, ``chunk < ncv <= n``. The basis is
        one ``(ncv + 1, n)`` array; with the locked pairs, the solver holds
        ``ncv + 1`` vectors plus the allocated chunks. Defaults to ARPACK's
        ``min(n, max(2 * chunk + 1, 20))``.
    chunk :
        Locked pairs are stored in ``(chunk, n)`` arrays, allocated as they
        fill, and at most `chunk` pairs are sought at a time. Defaults to `k`.
        The compiled restart cycle grows with the number of chunks: hundreds
        of chunks take long to compile.
    tol :
        ARPACK's convergence test: a Ritz pair (θ, y) converges once its
        Lanczos residual estimate is at most ``tol * max(eps**(2/3), |θ|)``.
        Zero means the machine precision ``eps`` of the dtype. Converged pairs
        are locked as a leading block: a converged pair below an unconverged
        one waits, as the latter may still be overtaken by an eigenvalue the
        basis has not resolved.
    maxiter :
        Maximum number of restarts. Defaults to ``10 * n`` as in SciPy.
    callback :
        Called as ``callback(eigenvalues, eigenvectors, info)``, with the
        return values for all pairs locked so far, each time a chunk is full
        and when the solve ends. If it returns true, the solve stops.

    Returns
    -------
    eigenvalues :
        NumPy array of the ``n_converged <= k`` converged eigenvalues, in
        descending order; fewer than `k` if `maxiter` or `callback` ended the
        solve early.
    eigenvectors :
        NumPy array of shape ``(n_converged, n)``, one orthonormal eigenvector
        per row, in the same order.
    info :
        ``n_converged``, ``n_matvec``, ``n_restarts`` and ``residuals``, the
        norms ``||A y - θ y||`` of the returned pairs from the Lanczos
        relation when they were locked, including their coupling to pairs
        locked earlier, up to rounding errors of order ``eps * ||A||``.
    """
    v0 = jnp.asarray(v0)
    if v0.ndim == 2:
        v0 = jnp.sum(v0 / jnp.linalg.norm(v0, axis=1, keepdims=True), axis=0)
    if v0.ndim != 1 or not jnp.issubdtype(v0.dtype, jnp.floating):
        raise ValueError("v0 must be a real vector or a stack of real vectors")
    if not np.isfinite(norm := float(jnp.linalg.norm(v0))) or norm == 0:
        raise ValueError("v0 must be finite and nonzero")
    n, dtype = v0.shape[0], v0.dtype
    b = k if chunk is None else chunk
    m = min(n, max(2 * b + 1, 20)) if ncv is None else ncv
    if not (0 < b <= k < n and b < m <= n):
        raise ValueError(
            "need 0 < chunk <= k < n and chunk < ncv <= n; "
            f"got k={k}, chunk={b}, ncv={m}, n={n}"
        )
    maxiter = 10 * n if maxiter is None else maxiter
    eps = jnp.finfo(dtype).eps
    tol = eps if tol <= 0 else tol
    # ARPACK's nev adjustment in dsaup2 for a single wanted pair.
    keep_one = m // 2 if m >= 6 else min(2, m - 1)
    rows = jnp.arange(m + 1)
    cols = max(1, n // (m + 1))  # restart temporaries of about one vector
    key = random.PRNGKey(0)
    dot = partial(jnp.dot, precision=lax.Precision.HIGHEST)
    # XLA's matrix-vector products sum in the working precision, which in
    # float32 leaves the basis only about sqrt(n) eps orthogonal. The second
    # Gram-Schmidt pass, which sets the orthogonality, sums its products in
    # float64 instead, where enabled.
    wide = jnp.float64 if jax.config.jax_enable_x64 else dtype

    def exact(X, w):
        if jnp.finfo(dtype).bits >= 64:
            return dot(X, w)
        return jnp.sum((X * w).astype(wide), axis=-1).astype(dtype)

    # Arrays closed over by a jitted function become constants of its
    # program: hand those of mat to the cycle as arguments instead.
    closed = jax.make_jaxpr(mat)(v0)
    consts = [jnp.asarray(c) for c in closed.consts]

    def cycle(V, tail, head, T, C, j0, nlock, it, consts):
        # One restart cycle. V: (m + 1, n) Lanczos basis, rows < j0 kept Ritz
        # vectors and row j0 the residual. head: the n_chunks - 1 slots for
        # full chunks of locked vectors, of which the first nlock // b are
        # filled (the others stand in for them, so that one compilation
        # serves the whole solve); tail: the current chunk, rows < nt locked.
        # C: couplings x^T A v of the locked vectors x to the basis, which
        # locking leaves out of T; they only enter the reported residuals.
        nt = nlock % b
        filled = [i < nlock // b for i in range(len(head))]
        tail_rows = jnp.arange(b) < nt

        def orthogonalize(w, V, j):
            # Two classical Gram-Schmidt passes against the locked vectors and
            # basis rows 0..j. If the second pass still removes a large part
            # (DGKS), w is in their span.
            coefs = []
            zeros_b = jnp.zeros(b, dtype)
            for vdot in (dot, exact):
                hl = [
                    lax.cond(f, lambda H: vdot(H, w), lambda H: zeros_b, H)
                    for f, H in zip(filled, head)
                ]
                ht = jnp.where(tail_rows, vdot(tail, w), 0)
                hv = jnp.where(rows <= j, vdot(V, w), 0)
                w = w - dot(hv, V) - dot(ht, tail)
                # Chained through w, so that XLA does not keep one vector per
                # chunk alive at once.
                for f, c, H in zip(filled, hl, head):
                    w = lax.cond(f, lambda w: w - dot(c, H), lambda w: w, w)
                # The tail's coefficients go to the rows of its slot.
                hl = jnp.concatenate(hl + [zeros_b])
                hl = lax.dynamic_update_slice(hl, ht, (nlock - nt,))
                coefs.append((hl, hv, jnp.linalg.norm(w)))
            (l1, h1, b1), (l2, h2, b2) = coefs
            return w, l1 + l2, h1 + h2, b2, b2 <= 0.717 * b1

        def fresh(V, j, salt):
            # A random unit vector orthogonal to the locked vectors and basis
            # rows 0..j, as ARPACK continues; zero if they span the space.
            r = random.fold_in(key, it * (m + 1) + salt)
            r = random.uniform(r, (n,), dtype, -1, 1)
            r, *_, rn, empty = orthogonalize(r, V, j)
            return jnp.where(empty, 0, r / jnp.where(empty, 1, rn)), empty

        # The branches of lax.cond only read the basis; updating it inside
        # them would make XLA copy it. After a cycle that exhausted the space,
        # the start row is zero: start afresh.
        v, dead = lax.cond(
            jnp.any(V[j0] != 0),
            lambda _: (V[j0], jnp.zeros((), bool)),
            lambda _: fresh(V, j0 - 1, m),
            None,
        )
        V = V.at[j0].set(v)

        def lanczos_step(j, carry):
            V, T, C, _, jd = carry
            w = jax.core.eval_jaxpr(closed.jaxpr, consts, V[j])[0]
            w = jnp.asarray(w, dtype=dtype)
            w, hl, h, bn, in_span = orthogonalize(w, V, j)

            def restart_here(_):
                r, empty = fresh(V, j, j)
                return r, jnp.zeros_like(bn), empty

            v, bn, empty = lax.cond(
                in_span, restart_here, lambda _: (w / bn, bn, jnp.zeros((), bool)), None
            )
            T = T.at[j, j].set(h[j])
            T = T.at[j, j + 1].set(bn, mode="drop").at[j + 1, j].set(bn, mode="drop")
            jd = jnp.where(empty, jnp.minimum(jd, j + 1), jd)
            return V.at[j + 1].set(v), T, C.at[:, j].set(hl), bn, jd

        jd = jnp.where(dead, j0, m + 1)  # rows from jd on are zero
        beta = jnp.zeros((), dtype)
        V, T, C, beta, jd = lax.fori_loop(j0, m, lanczos_step, (V, T, C, beta, jd))
        idx = jnp.arange(m)
        # Zero rows of an exhausted space hold no Ritz pairs: shift them below
        # the spectrum so that eigh keeps them apart.
        sentinel = 2 * (jnp.max(jnp.sum(jnp.abs(T), axis=1)) + 1)
        theta, S = jnp.linalg.eigh(T - jnp.diag(jnp.where(idx < jd, 0, sentinel)))
        theta, S = theta[::-1], S[:, ::-1]
        # eigh returns arbitrary vectors for Ritz values that agree to rounding
        # errors, which spreads the coupling to the residual over all copies
        # of a repeated eigenvalue, so that none converges while further
        # copies grow in. Rotate each such group so that only its last member
        # couples (Krylov-Schur deflation). Neighbours within eps * max|θ|
        # form a group; a wider threshold swept dense bands of unconverged
        # values below a large eigenvalue into one group.
        split = theta[:-1] - theta[1:] > eps * jnp.max(jnp.abs(theta))
        group = jnp.cumsum(jnp.concatenate((jnp.zeros(1, split.dtype), split)))
        same = (group[:, None] == group[None, :]).astype(dtype)
        s = S[m - 1]
        sign = jnp.where(s >= 0, 1, -1)
        u = s + jnp.where(jnp.append(split, True), sign * jnp.sqrt(dot(same, s**2)), 0)
        uu = dot(same, u**2)
        H = jnp.eye(m, dtype=dtype) - 2 * same * jnp.outer(
            u, u / jnp.where(uu > 0, uu, 1)
        )
        S, theta = dot(S, H), dot(H.T**2, theta)
        res = jnp.abs(beta * S[m - 1])
        conv = res <= tol * jnp.maximum(eps ** (2 / 3), jnp.abs(theta))
        CS = dot(C, S)
        res_full = jnp.sqrt(res**2 + jnp.sum(CS**2, axis=0))
        # Lock a leading block of the wanted pairs (at most the room left in
        # the current chunk), then keep ARPACK's dsaup2 number of Ritz vectors
        # for the kw2 pairs wanted next: kw2 + min(converged, (m - kw2) // 2),
        # where converged counts the locked pairs, as ARPACK's nconv does.
        kw = jnp.minimum(b - nt, k - nlock)
        t = jnp.sum(jnp.cumprod(conv & (idx < kw)))
        kw2 = jnp.minimum(b - (nt + t) % b, k - nlock - t)
        nc2 = nlock + jnp.sum(conv & (idx < t + kw2))
        keep = jnp.where(kw2 == 1, keep_one, kw2 + jnp.minimum(nc2, (m - kw2) // 2))
        keep = jnp.minimum(keep, jnp.minimum(jd, m) - t)  # live Ritz vectors only
        keep = jnp.minimum(keep, m - 1).astype(j0.dtype)
        # Ritz vectors 0..t-1 to the chunk, t..t+keep-1 to basis rows
        # 0..keep-1 and the residual to row keep, one block of columns at a
        # time, so that the basis and the chunk are updated in place.
        Q = jnp.pad(S, ((0, 1), (0, 1))).at[m, m].set(1)
        to_v = (
            jnp.where((rows >= t) & (rows < t + keep), rows - t, m + 1).at[m].set(keep)
        )
        to_tail = jnp.where(rows < t, nt + rows, b)

        def rotate(carry, start, size):
            V, tail = carry
            Vb = lax.dynamic_slice_in_dim(V, start, size, axis=1)
            Y = dot(Q.T, Vb)
            Tb = lax.dynamic_slice_in_dim(tail, start, size, axis=1)
            Vb = Vb.at[to_v].set(Y, mode="drop")
            Tb = Tb.at[to_tail].set(Y, mode="drop")
            return (
                lax.dynamic_update_slice_in_dim(V, Vb, start, axis=1),
                lax.dynamic_update_slice_in_dim(tail, Tb, start, axis=1),
            )

        n_blocks, rest = divmod(n, cols)
        V, tail = lax.fori_loop(
            0, n_blocks, lambda i, c: rotate(c, i * cols, cols), (V, tail)
        )
        if rest:
            V, tail = rotate((V, tail), n_blocks * cols, rest)
        # Thick restart: the kept Ritz vectors couple to the residual only.
        kept = idx < keep
        pos = jnp.minimum(idx + t, m - 1)
        coupling = jnp.where(kept, beta * S[m - 1][pos], 0)
        T = jnp.diag(jnp.where(kept, theta[pos], 0))
        T = T.at[keep].add(coupling).at[:, keep].add(coupling)
        C = jnp.where(kept, CS[:, pos], 0)
        return V, tail, T, C, beta, keep, t, theta, res_full

    cycle = jax.jit(cycle, donate_argnums=(0, 1))
    V = jnp.zeros((m + 1, n), dtype).at[0].set(v0 / norm)
    T = jnp.zeros((m, m), dtype)
    n_chunks = -(-k // b)
    tail, C = jnp.zeros((b, n), dtype), jnp.zeros((n_chunks * b, m), dtype)
    # Slots for the full chunks; until the first one is full, the empty ones
    # point to one zero chunk, then to the first full one.
    head = (jnp.zeros_like(tail),) * (n_chunks - 1)
    host = []  # the full chunks as NumPy views
    vals, res = np.zeros(0, dtype), np.zeros(0, dtype)
    j0, it, nmv = 0, 0, 0

    def result():
        # The current chunk, unless it is a new empty one: no copy to the host.
        chunks = host + ([np.asarray(tail)] if vals.size > len(host) * b else [])
        order = np.argsort(-vals, kind="stable")
        vecs = [chunks[i // b][i % b] for i in order]
        info = {
            "n_converged": vals.size,
            "n_matvec": nmv,
            "n_restarts": it,
            "residuals": res[order],
        }
        return vals[order], np.stack(vecs) if vecs else np.zeros((0, n), dtype), info

    while True:
        out = cycle(V, tail, head, T, C, j0, vals.size, it, consts)
        V, tail, T, C, beta, j1, t, theta, res_full = out
        if not np.isfinite(beta):
            raise FloatingPointError("lanczos_eigsh: mat returned non-finite values")
        nmv, it, j0, t = nmv + m - j0, it + 1, int(j1), int(t)
        vals = np.append(vals, np.asarray(theta[:t]))
        res = np.append(res, np.asarray(res_full[:t]))
        done = vals.size >= k or it >= maxiter
        full = vals.size == (len(host) + 1) * b
        if full and not done:
            i = len(host)
            if i == 0:  # free the zero chunk
                head = (tail,) * len(head)
            head = head[:i] + (tail,) + head[i + 1 :]
            host.append(np.asarray(tail))
            tail = jnp.zeros_like(tail)
        if done or (full and callback is not None):
            r = result()
            if (callback is not None and callback(*r)) or done:
                return r


def _apply_f_safely(
    f: Callable[[Array], Array],
    x: Array,
    *,
    clip_eigs: bool,
    eig_clip: float,
    clip_eigs_max: Optional[float],
    nan_to_num: bool,
) -> Array:
    """Apply scalar function elementwise with optional clipping/sanitization."""
    if clip_eigs:
        eig_floor = jnp.maximum(
            jnp.asarray(eig_clip, dtype=x.dtype),
            jnp.asarray(jnp.finfo(x.dtype).tiny, dtype=x.dtype),
        )
        x = jnp.clip(x, min=eig_floor)
        if clip_eigs_max is not None:
            x = jnp.clip(x, max=jnp.asarray(clip_eigs_max, dtype=x.dtype))
    y = f(x)
    if nan_to_num:
        y = jnp.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    return y


def _dense_tridiag(alpha: Array, off: Array) -> Array:
    """Dense symmetric tridiagonal from diagonal/off-diagonal."""
    return jnp.diag(alpha) + jnp.diag(off, 1) + jnp.diag(off, -1)


def _quadrature_from_eigh(
    evals: Array,
    first_evec_components: Array,
    f: Callable[[Array], Array],
    *,
    clip_eigs: bool,
    eig_clip: float,
    clip_eigs_max: Optional[float],
    nan_to_num: bool,
    discard_eigs_below: Optional[float] = None,
) -> Array:
    """Evaluate an ``e1.T @ f(T) @ e1`` quadrature from an eigendecomposition."""
    if discard_eigs_below is not None:
        threshold = jnp.asarray(discard_eigs_below, dtype=evals.dtype)
        evals = jnp.where(evals < threshold, jnp.nan, evals)
    fe = _apply_f_safely(
        f,
        evals,
        clip_eigs=clip_eigs,
        eig_clip=eig_clip,
        clip_eigs_max=clip_eigs_max,
        nan_to_num=nan_to_num,
    )
    terms = first_evec_components**2 * fe
    if discard_eigs_below is not None:
        return jnp.nansum(terms)
    return jnp.sum(terms)


# -----------------------------------------------------------------------------
# Quadrature kernels (unit-vector versions)
# -----------------------------------------------------------------------------
def _gauss_unit(
    alpha: Array,
    off: Array,
    f: Callable[[Array], Array],
    *,
    clip_eigs: bool,
    eig_clip: float,
    clip_eigs_max: Optional[float],
    nan_to_num: bool,
    discard_eigs_below: Optional[float] = None,
) -> Array:
    """Compute e1^T f(T) e1 for symmetric tridiagonal T with diag=alpha, offdiag=off."""
    return _gauss_unit_multi(
        alpha,
        off,
        (f,),
        clip_eigs=clip_eigs,
        eig_clip=eig_clip,
        clip_eigs_max=clip_eigs_max,
        nan_to_num=nan_to_num,
        discard_eigs_below=discard_eigs_below,
    )[0]


def _radau_unit(
    alpha: Array,
    off: Array,
    mu: Array,
    f: Callable[[Array], Array],
    *,
    eps: float,
    clip_eigs: bool,
    eig_clip: float,
    clip_eigs_max: Optional[float],
    nan_to_num: bool,
) -> Array:
    """
    Compute e1^T f(T_hat) e1 where T_hat is the Gauss–Radau modified tridiagonal
    that forces mu to be a quadrature node.

    Uses the spectral representation of the leading tridiagonal block to
    compute the last diagonal modification.
    """
    m = alpha.shape[0]
    if m == 1:
        fe = _apply_f_safely(
            f,
            jnp.reshape(jnp.asarray(mu, dtype=alpha.dtype), (1,)),
            clip_eigs=clip_eigs,
            eig_clip=eig_clip,
            clip_eigs_max=clip_eigs_max,
            nan_to_num=nan_to_num,
        )
        return fe[0]

    beta_last = off[-1]

    def gauss_after_breakdown(_):
        return _gauss_unit(
            alpha,
            off,
            f,
            clip_eigs=clip_eigs,
            eig_clip=eig_clip,
            clip_eigs_max=clip_eigs_max,
            nan_to_num=nan_to_num,
        )

    def radau_with_extension(_):
        leading = _dense_tridiag(alpha[:-1], off[:-1])
        leading_evals, leading_evecs = jnp.linalg.eigh(leading)
        denominator = leading_evals - mu
        separation = jnp.asarray(eps, alpha.dtype) * (1.0 + jnp.abs(mu))
        separated = jnp.all(jnp.abs(denominator) > separation)
        safe_denominator = jnp.where(separated, denominator, 1.0)
        last_weights = leading_evecs[-1, :] ** 2
        g = jnp.sum(last_weights / safe_denominator)

        alpha_last_hat = mu + (beta_last**2) * g
        alpha_hat = alpha.at[m - 1].set(alpha_last_hat)
        T_hat = _dense_tridiag(alpha_hat, off)
        evals, evecs = jnp.linalg.eigh(T_hat)
        value = _quadrature_from_eigh(
            evals,
            evecs[0, :],
            f,
            clip_eigs=clip_eigs,
            eig_clip=eig_clip,
            clip_eigs_max=clip_eigs_max,
            nan_to_num=nan_to_num,
        )
        return jnp.where(separated, value, jnp.asarray(jnp.nan, alpha.dtype))

    return lax.cond(beta_last > eps, radau_with_extension, gauss_after_breakdown, None)


# -----------------------------------------------------------------------------
# Lanczos (single probe)
# -----------------------------------------------------------------------------
def _lanczos_tridiag(
    v1: Array,
    matvec: Matvec,
    *,
    order: int,
    eps: float,
    reorth_mode: int,  # 0 none, 1 partial, 2 full
    reorth_k: int,
    return_basis: bool = False,
):
    """
    Canonical Lanczos recurrence for one normalized, flat starting vector.

    Returns:
      alpha: (order,) diagonal of T
      off:   (order-1,) off-diagonal of T
      beta_full: (order,) residual norms after each step (diagnostics)
      basis: (order, n) only when return_basis=True
    """
    if return_basis and reorth_mode != 2:
        raise ValueError("return_basis requires full reorthogonalization")

    n = v1.shape[0]
    dtype = v1.dtype
    alpha = jnp.zeros((order,), dtype=dtype)
    beta_full = jnp.zeros((order,), dtype=dtype)

    v_prev = jnp.zeros((n,), dtype=dtype)
    v_curr = v1.astype(dtype)

    # reorth buffers
    if reorth_mode == 0:
        Vbuf = jnp.zeros((1, 1), dtype=dtype)
        ptr = jnp.array(0, dtype=jnp.int32)
        count = jnp.array(0, dtype=jnp.int32)
        kmax_partial = 1
    elif reorth_mode == 1:
        kmax_partial = int(max(1, reorth_k))
        Vbuf = jnp.zeros((kmax_partial, n), dtype=dtype).at[0].set(v_curr)
        ptr = jnp.array(1 % kmax_partial, dtype=jnp.int32)
        count = jnp.array(1, dtype=jnp.int32)
    else:
        kmax_partial = 1
        Vbuf = jnp.zeros((order, n), dtype=dtype).at[0].set(v_curr)
        ptr = jnp.array(1, dtype=jnp.int32)
        count = jnp.array(1, dtype=jnp.int32)

    alive = jnp.array(True)

    def orthogonalize(vecs, w):
        proj = vecs @ w
        return w - (proj[:, None] * vecs).sum(axis=0)

    def step(i, state):
        alpha_, beta_full_, v_prev_, v_curr_, Vbuf_, ptr_, count_, alive_ = state

        def do_step(st):
            (
                alpha__,
                beta_full__,
                v_prev__,
                v_curr__,
                Vbuf__,
                ptr__,
                count__,
                alive__,
            ) = st

            w = matvec(v_curr__)
            a = jnp.dot(v_curr__, w)
            w = w - a * v_curr__ - jnp.where(i > 0, beta_full__[i - 1] * v_prev__, 0.0)

            # optional reorth
            if reorth_mode != 0:
                if reorth_mode == 2:
                    valid = jnp.arange(order, dtype=jnp.int32) < count__
                    vecs = jnp.where(valid[:, None], Vbuf__, 0.0)
                else:
                    slots = jnp.arange(kmax_partial, dtype=jnp.int32)
                    idx = (ptr__ - 1 - slots) % kmax_partial
                    valid = slots < count__
                    vecs = jnp.where(valid[:, None], Vbuf__[idx, :], 0.0)
                w = orthogonalize(vecs, w)

            b = jnp.linalg.norm(w)
            good = b > eps
            b = jnp.where(good, b, 0.0)
            denom = jnp.where(good, b, 1.0)
            v_next = jnp.where(good, w / denom, v_curr__)
            v_store = jnp.where(good, v_next, jnp.zeros_like(v_next))

            alpha__ = alpha__.at[i].set(a)
            beta_full__ = beta_full__.at[i].set(b)

            v_prev2 = v_curr__
            v_curr2 = v_next

            def store(st2):
                Vb, p, c = st2
                if reorth_mode == 0:
                    return Vb, p, c
                if reorth_mode == 1:
                    Vb2 = Vb.at[p].set(v_store)
                    p2 = (p + 1) % kmax_partial
                    c2 = jnp.minimum(c + 1, kmax_partial)
                    return Vb2, p2, c2
                # full
                Vb2 = lax.cond(
                    i + 1 < order,
                    lambda vb: vb.at[i + 1].set(v_store),
                    lambda vb: vb,
                    Vb,
                )
                return Vb2, p + 1, jnp.minimum(c + 1, order)

            Vbuf2, ptr2, count2 = store((Vbuf__, ptr__, count__))
            alive2 = alive__ & good
            return (alpha__, beta_full__, v_prev2, v_curr2, Vbuf2, ptr2, count2, alive2)

        return lax.cond(alive_, do_step, lambda st: st, state)

    state0 = (alpha, beta_full, v_prev, v_curr, Vbuf, ptr, count, alive)
    alpha, beta_full, _, _, Vbuf, _, _, _ = lax.fori_loop(0, order, step, state0)

    off = beta_full[:-1]
    if return_basis:
        return alpha, off, beta_full, Vbuf
    return alpha, off, beta_full


# -----------------------------------------------------------------------------
# Online statistics (Welford)
# -----------------------------------------------------------------------------
def _welford_init(dtype: jnp.dtype, shape=()):
    mean = jnp.zeros(shape, dtype=dtype)
    m2 = jnp.zeros(shape, dtype=dtype)
    count = jnp.asarray(0, dtype=jnp.int32)
    return mean, m2, count


def _welford_from_samples(x: Array):
    n = jnp.asarray(x.shape[0], dtype=jnp.int32)
    mean = jnp.mean(x, axis=0, dtype=x.dtype)
    m2 = jnp.sum((x - mean) * (x - mean), axis=0, dtype=x.dtype)
    return mean, m2, n


def _gauss_unit_multi(
    alpha: Array,
    off: Array,
    fns: Tuple[Callable[[Array], Array], ...],
    *,
    clip_eigs: bool,
    eig_clip: float,
    clip_eigs_max: Optional[float],
    nan_to_num: bool,
    discard_eigs_below: Optional[float] = None,
) -> Array:
    """Compute e1^T f(T) e1 for multiple scalar functions."""
    T = _dense_tridiag(alpha, off)
    evals, evecs = jnp.linalg.eigh(T)

    def apply_fn(fn):
        return _quadrature_from_eigh(
            evals,
            evecs[0, :],
            fn,
            clip_eigs=clip_eigs,
            eig_clip=eig_clip,
            clip_eigs_max=clip_eigs_max,
            nan_to_num=nan_to_num,
            discard_eigs_below=discard_eigs_below,
        )

    return jnp.stack([apply_fn(fn) for fn in fns])


def _welford_merge(a, b):
    # merge (mean_a, m2_a, n_a) with (mean_b, m2_b, n_b)
    mean_a, m2_a, n_a = a
    mean_b, m2_b, n_b = b
    n = n_a + n_b
    mean = jnp.where(n > 0, (n_a * mean_a + n_b * mean_b) / n, 0.0)
    delta = mean_b - mean_a
    m2 = m2_a + m2_b + delta * delta * (n_a * n_b) / jnp.where(n > 0, n, 1)
    return mean, m2, n


def _welford_finalize(mean, m2, count):
    # sample variance with ddof=1
    var = jnp.where(count > 1, m2 / (count - 1), 0.0)
    return mean, var, count


# -----------------------------------------------------------------------------
# Stochastic Lanczos quadrature
# -----------------------------------------------------------------------------
def _slq_gauss_radau(
    A: Union[Array, Matvec],
    f: Callable[[Array], Array],
    order: int,
    num_samples: int = 1,
    *,
    key: Array,
    n: Optional[int] = None,
    dtype=None,
    cmap=jax.vmap,
    deflate_eigvecs: Optional[Array] = None,
    lam_min: Optional[float] = None,
    lam_max: Optional[float] = None,
    extra_fns: Optional[Dict[str, Callable[[Array], Array]]] = None,
    compute_radau: bool = False,
    # robustness knobs
    eps: float = 1e-12,
    jitter: float = 0.0,
    clip_eigs: bool = True,
    eig_clip: float = 1e-300,
    clip_eigs_max: Optional[float] = None,
    nan_to_num: bool = False,
    # orthogonality
    reorthogonalize: str = "none",  # "none" | "partial" | "full"
    reorth_k: int = 6,
    # micro-batching of probes
    probe_batch_size: Optional[int] = None,
) -> Dict[str, Array]:
    """
    Estimate tr(f(A)) for symmetric (S)PD A using Stochastic Lanczos Quadrature (SLQ),
    with optional Gauss–Radau diagnostics.

    Parameters
    ----------
    A:
        Either a dense SPD matrix (n,n) or a JAX-pure matvec(v)->A@v callable.
        If callable, pass `n=` or `deflate_eigvecs` (for dimension inference).
    f:
        Scalar function applied to eigenvalues (vectorized), e.g. jnp.log.
        For JIT you must pass f as a static argument.
    order:
        Lanczos steps / quadrature order (small, e.g. 20–200).
        If the Krylov space saturates early, the tridiagonal is padded with zeros.
    num_samples:
        Number of Hutchinson probe vectors (Rademacher). With one probe, the
        point estimate is returned but its stochastic standard error is NaN.
    key:
        PRNGKey.
    dtype:
        Probe and computation dtype. Defaults to JAX's current floating dtype.
    cmap:
        JAX mapping transform used for each micro-batch of probes.
    extra_fns:
        Optional dict of additional scalar functions evaluated with the same
        Lanczos tridiagonals. These are reported via
        `extra_{name}_estimate` and `extra_{name}_se` in the output. With
        `compute_radau`, the lower-endpoint Radau estimate is also reported
        as `extra_{name}_radau_lo`.
    compute_radau:
        Whether to compute two-endpoint Gauss-Radau diagnostics. This requires
        both `lam_min` and `lam_max`. If False, only the Gauss estimate and
        optional `extra_fns` are evaluated.

    Deflation
    ---------
    deflate_eigvecs:
        Optional (n,p) orthonormal eigenvectors to project out of probes:
            z <- z - Q(Q^T z)

    Gauss / Radau outputs
    ---------------------
    - "estimate" / "gauss_estimate": Gauss SLQ point estimate (mean of z^T f(A) z)
    - "stochastic_se" / "gauss_se": standard error of the Hutchinson estimator
    - For each entry in extra_fns: "extra_{name}_estimate", "extra_{name}_se"
    - If Radau diagnostics are requested:
        "radau_lo", "radau_hi", "quadrature_width", and
        "extra_{name}_radau_lo" for each entry in extra_fns

    Robustness knobs
    ----------------
    eps:
        Breakdown guard and tiny shifts in tridiagonal solves.
    jitter:
        Adds jitter*I to A in matvec (off by default).
    clip_eigs/eig_clip/clip_eigs_max/nan_to_num:
        Protect f(eigs), especially for f=log near 0.

    Performance / memory
    --------------------
    - Probes are generated streaming in micro-batches: no (num_samples,n) allocations.
    - probe_batch_size controls memory vs speed. Larger is faster if it fits.
      If None: defaults to 32 for dense A, 8 for callable A.

    Returns
    -------
    dict of JAX arrays with estimates and diagnostics.
    """
    if (lam_min is None) ^ (lam_max is None):
        raise ValueError("Provide both lam_min and lam_max, or neither.")
    if compute_radau and lam_min is None:
        raise ValueError("compute_radau=True requires lam_min and lam_max.")
    if reorthogonalize not in ("none", "partial", "full"):
        raise ValueError("reorthogonalize must be 'none', 'partial', or 'full'.")
    if order < 1:
        raise ValueError("order must be >= 1.")
    if num_samples < 1:
        raise ValueError("num_samples must be >= 1.")

    reorth_mode = {"none": 0, "partial": 1, "full": 2}[reorthogonalize]
    dtype = jnp.asarray(0.0, dtype=dtype).dtype

    if extra_fns is not None and not isinstance(extra_fns, dict):
        raise ValueError("extra_fns must be a dict of name -> callable.")
    extra_items = tuple(extra_fns.items()) if extra_fns else ()
    extra_names = tuple(name for name, _ in extra_items)
    fns_all = (f,) + tuple(fn for _, fn in extra_items)

    # --- matvec & dimension ---
    if callable(A):
        matvec_base = A
        if n is None:
            if deflate_eigvecs is None:
                raise ValueError("If A is callable, provide n=... or deflate_eigvecs.")
            n = int(deflate_eigvecs.shape[0])
        else:
            n = int(n)

        def matvec(v: Array) -> Array:
            y = matvec_base(v).astype(dtype)
            if jitter != 0.0:
                y = y + jnp.asarray(jitter, dtype=dtype) * v
            return y

        default_B = 8
    else:
        A = jnp.asarray(A, dtype=dtype)
        n = int(A.shape[0])

        def matvec(v: Array) -> Array:
            y = jnp.matmul(v, A)
            if jitter != 0.0:
                y = y + jnp.asarray(jitter, dtype=dtype) * v
            return y

        default_B = 32

    # --- choose micro-batch size ---
    if probe_batch_size is None:
        B = min(default_B, num_samples)
    else:
        if probe_batch_size < 1:
            raise ValueError("probe_batch_size must be >= 1.")
        B = min(int(probe_batch_size), num_samples)

    # --- deflation matrix (kept in memory if provided) ---
    Q = None if deflate_eigvecs is None else jnp.asarray(deflate_eigvecs, dtype=dtype)

    mu_lo = jnp.asarray(lam_min, dtype=dtype) if compute_radau else None
    mu_hi = jnp.asarray(lam_max, dtype=dtype) if compute_radau else None

    # --- per-probe lanczos function ---
    def one_probe(v1):
        return _lanczos_tridiag(
            v1,
            matvec,
            order=order,
            eps=eps,
            reorth_mode=reorth_mode,
            reorth_k=reorth_k,
        )

    def gauss_one(alpha, off):
        return _gauss_unit_multi(
            alpha,
            off,
            fns_all,
            clip_eigs=clip_eigs,
            eig_clip=eig_clip,
            clip_eigs_max=clip_eigs_max,
            nan_to_num=nan_to_num,
        )

    def radau_one(alpha, off, mu, fns):
        return jnp.stack(
            [
                _radau_unit(
                    alpha,
                    off,
                    mu,
                    fn,
                    eps=eps,
                    clip_eigs=clip_eigs,
                    eig_clip=eig_clip,
                    clip_eigs_max=clip_eigs_max,
                    nan_to_num=nan_to_num,
                )
                for fn in fns
            ]
        )

    def make_batch_probes(batch_key: Array, bsz: int) -> Tuple[Array, Array]:
        """Generate, deflate, and normalize one batch of probes."""
        z = jax.random.rademacher(batch_key, shape=(bsz, n), dtype=dtype)
        if Q is not None:
            z = z - (Q @ (Q.T @ z.T)).T

        norm2 = jnp.sum(z * z, axis=1)
        denom = jnp.where(norm2 > eps, norm2, 1.0)
        v0 = z / jnp.sqrt(denom)[:, None]
        return v0, norm2

    def lanczos_batch(batch_key, bsz):
        probes, norm2 = make_batch_probes(batch_key, bsz)
        alpha, off, _ = cmap(one_probe)(probes)
        return alpha, off, norm2

    def update_radau(state, alpha, off, norm2, endpoint, fns):
        values = cmap(lambda a, o: radau_one(a, o, endpoint, fns))(alpha, off)
        values = values * norm2[:, None]
        return _welford_merge(state, _welford_from_samples(values))

    def process_first_pass(carry, batch_key, bsz):
        ga_state, lo_state, hi_state = carry
        alpha, off, norm2 = lanczos_batch(batch_key, bsz)

        gauss_values = cmap(gauss_one)(alpha, off) * norm2[:, None]
        ga_state = _welford_merge(ga_state, _welford_from_samples(gauss_values))

        if compute_radau:
            lo_state = update_radau(lo_state, alpha, off, norm2, mu_lo, fns_all)
            hi_state = update_radau(hi_state, alpha, off, norm2, mu_hi, (f,))

        return ga_state, lo_state, hi_state

    num_batches, rem = divmod(num_samples, B)
    keys = jax.random.split(key, num_batches + 1)
    batch_keys = keys[:num_batches]
    rem_key = keys[num_batches]

    def batch_body(carry, batch_key):
        return process_first_pass(carry, batch_key, B), None

    carry0 = (
        _welford_init(dtype, shape=(len(fns_all),)),
        _welford_init(dtype, shape=(len(fns_all),)),
        _welford_init(dtype, shape=(1,)),
    )
    carry, _ = lax.scan(batch_body, carry0, batch_keys)
    if rem > 0:
        carry = process_first_pass(carry, rem_key, rem)
    ga_state, lo_state, hi_state = carry

    def mean_and_se(state):
        mean, variance, _ = _welford_finalize(*state)
        if num_samples == 1:
            return mean, jnp.full_like(variance, jnp.nan)
        return mean, jnp.sqrt(variance / num_samples)

    ga_mean, ga_se = mean_and_se(ga_state)
    out: Dict[str, Array] = {
        "estimate": ga_mean[0],
        "stochastic_se": ga_se[0],
        "gauss_estimate": ga_mean[0],
        "gauss_se": ga_se[0],
    }
    for idx, name in enumerate(extra_names, start=1):
        out[f"extra_{name}_estimate"] = ga_mean[idx]
        out[f"extra_{name}_se"] = ga_se[idx]

    if compute_radau:
        lm, _, _ = _welford_finalize(*lo_state)
        hm, _, _ = _welford_finalize(*hi_state)
        out["radau_lo"] = lm[0]
        out["radau_hi"] = hm[0]
        out["quadrature_width"] = jnp.abs(hm[0] - lm[0])
        for idx, name in enumerate(extra_names, start=1):
            out[f"extra_{name}_radau_lo"] = lm[idx]
        out["lam_min"] = mu_lo
        out["lam_max"] = mu_hi

    return out
