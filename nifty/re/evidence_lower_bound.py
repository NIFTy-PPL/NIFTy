#!/usr/bin/env python3

# SPDX-License-Identifier: GPL-2.0+ OR BSD-2-Clause

import math
import os
from functools import partial

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
import scipy.linalg as slg
import scipy.sparse.linalg as ssl
from jax.tree_util import tree_leaves, tree_map

from . import conjugate_gradient
from .evi import Samples, _parse_jit
from .likelihood import Likelihood, _parse_point_estimates
from .logger import logger
from .num.lanczos import _slq_gauss_radau, lanczos_eigsh
from .optimize_kl import _StandardHamiltonian as StandardHamiltonian
from .tree_math.vector_math import vdot

_DEFAULT_SLQ_ORDER = 64
_DEFAULT_SLQ_NUM_SAMPLES = 8


class _Projector(ssl.LinearOperator):
    """Computes the projector of a Matrix or LinearOperator as a LinearOperator
    given the eigenvectors of the complementary space.

    Parameters
    ----------
    eigenvectors : ndarray
        The eigenvectors representing the directions to project out.
    """

    def __init__(self, eigenvectors):
        super().__init__(eigenvectors.dtype, 2 * (eigenvectors.shape[0],))
        self.eigenvectors = eigenvectors

    def _matvec(self, x):
        V = self.eigenvectors
        # coefficients (k,)
        c = V.T.conj() @ x
        # projection
        return x - V @ c

    def _rmatvec(self, x):
        return self._matvec(x)


class _ProjectedMetric(ssl.LinearOperator):
    def __init__(self, metric, projector):
        super().__init__(dtype=metric.dtype, shape=metric.shape)
        self.metric = metric
        self.projector = projector

    def _matvec(self, x):
        px = self.projector.matvec(x)
        mpx = self.metric.matvec(px)
        return self.projector.matvec(mpx)

    def _rmatvec(self, x):
        return self._matvec(x)


class _ShiftedMetric(ssl.LinearOperator):
    def __init__(self, metric, shift):
        super().__init__(dtype=metric.dtype, shape=metric.shape)
        self.metric = metric
        self.shift = shift

    def _matvec(self, x):
        return self.metric.matvec(x) + self.shift * x

    def _rmatvec(self, x):
        return self._matvec(x)


def _explicify(M):
    identity = np.identity(M.shape[0], dtype=np.float64)
    return np.column_stack([M.matvec(v) for v in identity])


def _estimate_eigenvalues(metric, eigenvectors):
    eigenvalues = np.empty(eigenvectors.shape[1], dtype=np.float64)
    for i, vec in enumerate(eigenvectors.T):
        eigenvalues[i] = np.vdot(vec, metric.matvec(vec))
    return np.real_if_close(eigenvalues)


def _orthonormalize_columns(eigenvectors):
    if eigenvectors.size == 0:
        return eigenvectors
    q, _ = np.linalg.qr(eigenvectors)
    return q


def _orthonormality_error(eigenvectors, n_probes):
    if eigenvectors.size == 0:
        return 0.0
    n_vectors = eigenvectors.shape[1]
    n_probes = min(n_probes, n_vectors)
    rng = np.random.default_rng(0)
    probes = rng.standard_normal((n_vectors, n_probes))
    projected = eigenvectors.conj().T @ (eigenvectors @ probes)
    diff = projected - probes
    return float(np.max(np.abs(diff)))


def _save_eigensystem(output_directory, prefix, eigenvalues, eigenvectors, *, verbose):
    if output_directory is None:
        return
    if output_directory == "":
        output_directory = "."
    os.makedirs(output_directory, exist_ok=True)
    base = os.path.join(output_directory, prefix)
    if verbose:
        logger.info(
            f"Saving metric eigensystem to "
            f"{base}_eigenvalues.npy and {base}_eigenvectors.npy."
        )
    np.save(f"{base}_eigenvalues.npy", eigenvalues)
    if eigenvectors is not None:
        np.save(f"{base}_eigenvectors.npy", eigenvectors)


def _make_linop(matvec, shape, dtype):
    def mv(x):
        return np.asarray(matvec(jnp.asarray(x)))

    return ssl.LinearOperator(shape=shape, dtype=dtype, matvec=mv)


def _ravel(x):
    return jax.flatten_util.ravel_pytree(x)[0]


def _ravel_metric(metric, position, dtype, metric_jit):
    shp, unravel = jax.flatten_util.ravel_pytree(position)
    shape = 2 * (shp.size,)

    def met(x, *, position):
        # Solvers hand in float64 vectors under x64; unravel at the position's
        # own precision so float32 models work.
        return _ravel(metric(position, unravel(jnp.asarray(x, dtype=shp.dtype))))

    metric_jit = _parse_jit(metric_jit)
    met = partial(metric_jit(met), position=position)

    linop = _make_linop(met, shape, dtype)
    return linop, met, shp.size


def _realify(tree):
    """Represent every complex leaf as a stacked (real, imag) pair."""
    return tree_map(
        lambda x: jnp.stack((x.real, x.imag)) if jnp.iscomplexobj(x) else x, tree
    )


def _n_real_dofs(shapes):
    return sum(
        s.size * (2 if jnp.issubdtype(s.dtype, jnp.complexfloating) else 1)
        for s in jax.tree_util.tree_leaves(shapes)
    )


def _make_data_operator(likelihood, position, metric_jit):
    if likelihood.lsm_tangents_shape is None:
        raise ValueError("lsm_tangents_shape is required for data-space projection.")

    data_zeros = tree_map(
        lambda s: jnp.zeros(s.shape, dtype=s.dtype), likelihood.lsm_tangents_shape
    )
    # Work in the realified data space. JAX transposes w.r.t. the real bilinear
    # form Re(y^T x) and `_functional_conj` turns that into the adjoint under
    # Re<z, w>, so LSM is the Re<z, w>-adjoint of RSM for any R-linear Jacobian
    # (non-holomorphic forwards included). Stacking (Re, Im) is an isometry onto
    # (R^2n, dot), hence RSM o LSM is real-symmetric here, also for mixed
    # real/complex data.
    data_flat, data_unravel = jax.flatten_util.ravel_pytree(_realify(data_zeros))

    def data_op(x, *, position):
        u = tree_map(
            lambda r, z: r[0] + 1j * r[1] if jnp.iscomplexobj(z) else r,
            data_unravel(jnp.asarray(x, dtype=data_flat.dtype)),
            data_zeros,
        )
        v = likelihood.left_sqrt_metric(position, u)
        w = likelihood.right_sqrt_metric(position, v)
        return _ravel(_realify(w))

    metric_jit = _parse_jit(metric_jit)
    data_op = partial(metric_jit(data_op), position=position)

    linop = _make_linop(data_op, 2 * (data_flat.size,), data_flat.dtype)
    return linop, data_op, data_flat.size


def _geovi_entropy_correction(
    likelihood, samples, point_estimates, n_probes, antithetic, metric_jit
):
    """Per-sample estimates of log det Λ̄ - log det G(ξᵢ) for geoVI samples.

    G(ξ) = 1 + Āᵀ ∂T(ξ) is the Jacobian of the geoVI map at ξ, Ā = ∂T(ξ̄), and
    Λ̄ = G(ξ̄). With G(ξᵢ) = Λ̄ (1 + Eᵢ), Eᵢ = Λ̄⁻¹ Āᵀ (∂T(ξᵢ) - Ā), the
    difference is -log det(1 + Eᵢ) ≈ -tr Eᵢ + tr Eᵢ² / 2, estimated with
    `n_probes` Rademacher probes, shared by the two members of an antithetic
    pair so the first-order probe noise cancels in the pair mean.

    The CG solves are not preconditioned with the metric eigenpairs: in split
    form, P Λ̄ P with P = Λ̄^(-1/2) on their span, CG stalls on rounding above
    the target residual for ill-conditioned Λ̄ and biases the result.

    A solve-free alternative, not implemented, is log|det Gᵢ| = ½ log det
    GᵢᵀGᵢ by SLQ: GᵢᵀGᵢ is the operator the geoVI sampler applies
    (`evi._nonlinear_residual_metric`), but SLQ on it gets no deflation.
    """
    lh, pos = likelihood.freeze(point_estimates=point_estimates, primals=samples.pos)
    pos_flat, unravel = jax.flatten_util.ravel_pytree(pos)

    def rsm(x, v):
        return lh.right_sqrt_metric(x, unravel(v))

    def lsm(t):
        return _ravel(lh.left_sqrt_metric(pos, t))

    def apply_e(x, v):
        w = lsm(tree_map(jnp.subtract, rsm(x, v), rsm(pos, v)))
        # Target the residual relative to |v|, not to the possibly much larger
        # |w|. For ill-conditioned Λ̄, CG usually ends on its rounding stop
        # above this target, but the leftover residual lies in stiff directions
        # that Λ̄⁻¹ damps (checked against dense solves in the tests). CG's
        # fallback maxiter without its cap of 200.
        tol = jnp.finfo(pos_flat.dtype).eps ** 0.5
        y, info = conjugate_gradient.static_cg(
            lambda y: y + lsm(rsm(pos, y)),
            w,
            resnorm=tol * jnp.linalg.norm(v),
            maxiter=20 * pos_flat.size,
        )
        return y, info

    def estimate(x, probes):
        def one(z):
            ez, info1 = apply_e(x, z)
            eez, info2 = apply_e(x, ez)
            return -z @ ez + 0.5 * (z @ eez), jnp.maximum(info1, info2)

        est, info = jax.vmap(one)(probes)
        return jnp.mean(est), jnp.max(info)

    estimate = _parse_jit(metric_jit)(estimate)
    # A stream disjoint from the default SLQ probes, so the two errors are independent.
    keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(0), 1), len(samples))
    if antithetic:
        keys = keys[np.arange(len(samples)) // 2]
    out = []
    for key, s in zip(keys, samples):
        probes = jax.random.rademacher(
            key, (n_probes, pos_flat.size), dtype=pos_flat.dtype
        )
        x = likelihood.freeze(point_estimates=point_estimates, primals=s)[1]
        est, info = estimate(x, probes)
        if info > 0:  # -1 is CG's rounding stop on an SPD operator
            logger.warning(f"geoVI entropy correction: CG did not converge ({info}).")
        out.append(float(est))
    return np.array(out)


def _lanczos_eigsh(
    matvec,
    size,
    k,
    chunk,
    shift,
    tol,
    ncv,
    eigenvalues,
    eigenvectors,
    stop,
    save,
    verbose,
):
    """`lanczos_eigsh` for `_eigsh`: the `k` next eigenpairs of A + shift in
    chunks, with the columns of `eigenvectors` (resumed, with `eigenvalues`)
    projected out. After each chunk, the cumulative eigensystem is passed to
    `save`. `stop(eigenvalues)` is the number of cumulative eigenvalues to
    keep where the solve ends, or 0 to go on."""
    dtype = jax.eval_shape(matvec, jax.ShapeDtypeStruct((size,), jnp.float32)).dtype
    Q = None if eigenvectors is None else jnp.asarray(eigenvectors.T, dtype)
    dot = partial(jnp.dot, precision=jax.lax.Precision.HIGHEST)

    def project(x):
        return x if Q is None else x - dot(dot(Q, x), Q)

    def op(x):
        x = project(x)
        return project(matvec(x) + shift * x)

    def cumulative(vals, vecs):
        vals, vecs = np.asarray(vals, np.float64) - shift, vecs.T
        if eigenvalues is not None:
            vals = np.concatenate((eigenvalues, vals))
            vecs = np.hstack((eigenvectors, vecs))
        # Chunks may run past the point where the solve stops.
        n = stop(vals) or vals.size
        return vals[:n], vecs[:, :n]

    def callback(vals, vecs, info):
        vals, vecs = cumulative(vals, vecs)
        save(vals, vecs)
        if verbose and vals.size:
            residual = np.max(info["residuals"], initial=0) / (vals[0] + shift)
            total = k + (0 if eigenvalues is None else eigenvalues.size)
            logger.info(
                f"Eigenvalue progress: {vals.size}/{total} from "
                f"{info['n_matvec']} matvecs and {info['n_restarts']} restarts; "
                f"largest Ritz residual {residual:.1e} of the largest eigenvalue."
            )
        return stop(vals) > 0

    v0 = project(jax.random.normal(jax.random.PRNGKey(0), (size,), dtype))
    vals, vecs, info = lanczos_eigsh(
        op, v0, k, ncv=ncv, chunk=chunk, tol=tol, callback=callback
    )
    vals, vecs = cumulative(vals, vecs)
    if info["n_converged"] < k and not stop(vals):
        raise RuntimeError(
            f"lanczos_eigsh converged {info['n_converged']} of {k} eigenpairs; "
            "increase `tol`."
        )
    return vals, vecs


def _eigsh(
    metric,
    metric_size,
    n_eigenvalues,
    tot_dofs,
    min_lh_eval=1e-4,
    eigenvalue_shift=1.0,
    solver_shift=0.0,
    n_batches=10,
    tol=0.0,
    eigensolver="arpack",
    matvec=None,
    ncv=None,
    early_stop=True,
    verbose=True,
    output_directory=None,
    save_eigensystem_prefix="metric",
    resume_eigenvectors=None,
    resume_eigenvalues=None,
    orthonormalize_eigenvectors=True,
    orthonormalize_every_n_batches=5,
    orthonormalize_threshold=1e-6,
    orthonormalize_n_probes=2,
):
    eigenvectors = None
    eigenvalues = None
    if resume_eigenvalues is not None and resume_eigenvectors is None:
        raise ValueError("resume_eigenvalues requires resume_eigenvectors.")
    if orthonormalize_eigenvectors:
        if (
            not isinstance(orthonormalize_every_n_batches, int)
            or orthonormalize_every_n_batches < 1
        ):
            raise ValueError(
                "orthonormalize_every_n_batches must be a positive integer."
            )
        if orthonormalize_threshold is not None and orthonormalize_threshold <= 0:
            raise ValueError("orthonormalize_threshold must be positive.")
        if not isinstance(orthonormalize_n_probes, int) or orthonormalize_n_probes < 1:
            raise ValueError("orthonormalize_n_probes must be a positive integer.")
        if resume_eigenvectors is not None and resume_eigenvalues is None:
            raise ValueError(
                "resume_eigenvalues is required when orthonormalize_eigenvectors=True."
            )
    if n_eigenvalues > tot_dofs:
        raise ValueError(
            "Number of requested eigenvalues "
            "exceeds the number of relevant degrees of freedom!"
        )

    batch_counter = 0
    if resume_eigenvectors is not None:
        eigenvectors = np.asarray(resume_eigenvectors)
        if eigenvectors.ndim != 2:
            raise ValueError("resume_eigenvectors must be a 2D array.")
        if eigenvectors.shape[0] != metric_size:
            raise ValueError("resume_eigenvectors does not match the operator size.")
        if resume_eigenvalues is None:
            eigenvalues = _estimate_eigenvalues(metric, eigenvectors)
        else:
            eigenvalues = np.asarray(resume_eigenvalues)
        if eigenvalues.ndim != 1:
            raise ValueError("resume_eigenvalues must be a 1D array.")
        if eigenvalues.size != eigenvectors.shape[1]:
            raise ValueError(
                "resume_eigenvalues and resume_eigenvectors have mismatched sizes."
            )
        estimated_eigenvalues = _estimate_eigenvalues(metric, eigenvectors)
        if not np.allclose(eigenvalues, estimated_eigenvalues, rtol=1e-5, atol=1e-8):
            raise ValueError(
                "The resumed eigensystem does not match the selected operator. "
                "Check trace_log_space and the eigensystem source."
            )
        order = np.argsort(-eigenvalues)
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]
        if eigenvalues.size > n_eigenvalues:
            eigenvalues = eigenvalues[:n_eigenvalues]
            eigenvectors = eigenvectors[:, :n_eigenvalues]
        if orthonormalize_eigenvectors and eigenvectors is not None:
            error = (
                _orthonormality_error(eigenvectors, orthonormalize_n_probes)
                if orthonormalize_threshold is not None
                else None
            )
            if error is not None and error > orthonormalize_threshold:
                if verbose:
                    logger.info(
                        "Re-orthonormalizing eigenvectors ("
                        f"orthonormality error {error:.2e} > "
                        f"{orthonormalize_threshold:.2e})."
                    )
                eigenvectors = _orthonormalize_columns(eigenvectors)
        if verbose:
            logger.info(
                f"Resuming eigenvalue computation with {eigenvalues.size} "
                f"precomputed eigenvalues."
            )

    if eigenvalues is not None and eigenvalues.size > tot_dofs:
        raise ValueError(
            "Number of provided eigenvectors exceeds relevant degrees of freedom."
        )

    if (
        early_stop
        and eigenvalues is not None
        and abs(eigenvalue_shift - np.min(eigenvalues)) < min_lh_eval
    ):
        return eigenvalues, eigenvectors

    n_precomputed = 0 if eigenvalues is None else eigenvalues.size
    remaining_eigenvalues = n_eigenvalues - n_precomputed
    if remaining_eigenvalues <= 0:
        return eigenvalues, eigenvectors

    if tot_dofs == n_eigenvalues and n_precomputed == 0:
        # Compute exact eigensystem
        if verbose:
            logger.info(f"Computing all {tot_dofs} relevant eigenvalues.")
        if output_directory is None:
            eigenvalues = slg.eigh(
                _explicify(metric),
                eigvals_only=True,
                subset_by_index=[metric_size - tot_dofs, metric_size - 1],
            )
            eigenvalues = np.flip(eigenvalues)
        else:
            eigvals, eigvecs = slg.eigh(
                _explicify(metric),
                eigvals_only=False,
                subset_by_index=[metric_size - tot_dofs, metric_size - 1],
            )
            idx = np.argsort(-eigvals)
            eigenvalues = eigvals[idx]
            eigenvectors = eigvecs[:, idx]
            _save_eigensystem(
                output_directory,
                save_eigensystem_prefix,
                eigenvalues,
                eigenvectors,
                verbose=verbose,
            )
    else:
        # Set up batches based on total n_eigenvalues, then skip precomputed.
        base = n_eigenvalues // n_batches
        remainder = n_eigenvalues % n_batches
        full_batches = [base + 1] * remainder + [base] * (n_batches - remainder)
        full_batches = [batch for batch in full_batches if batch > 0]
        batches = []
        skip = n_precomputed
        for batch in full_batches:
            if skip >= batch:
                skip -= batch
                continue
            if skip > 0:
                batch -= skip
                skip = 0
            batches.append(batch)
        ends = n_precomputed + np.cumsum(batches)

        def stop(ev):
            # Where the batches below would stop, for any chunk size.
            for end in ends[ends <= ev.size]:
                if (
                    early_stop
                    and abs(eigenvalue_shift - np.min(ev[:end])) < min_lh_eval
                ):
                    return end
            return 0

        if eigensolver == "lanczos":
            return _lanczos_eigsh(
                matvec,
                metric_size,
                sum(batches),
                max(batches),
                solver_shift,
                tol,
                ncv,
                eigenvalues,
                eigenvectors,
                stop,
                partial(
                    _save_eigensystem,
                    output_directory,
                    save_eigensystem_prefix,
                    verbose=verbose,
                ),
                verbose,
            )
        solver_metric = (
            metric if solver_shift == 0.0 else _ShiftedMetric(metric, solver_shift)
        )
        projected_metric = solver_metric
        if eigenvectors is not None:
            if orthonormalize_eigenvectors:
                error = (
                    _orthonormality_error(eigenvectors, orthonormalize_n_probes)
                    if orthonormalize_threshold is not None
                    else None
                )
                if error is not None and error > orthonormalize_threshold:
                    if verbose:
                        logger.info(
                            "Re-orthonormalizing eigenvectors ("
                            f"orthonormality error {error:.2e} > "
                            f"{orthonormalize_threshold:.2e})."
                        )
                    eigenvectors = _orthonormalize_columns(eigenvectors)
            projector = _Projector(eigenvectors)
            projected_metric = _ProjectedMetric(solver_metric, projector)

        for batch in batches:
            if verbose:
                logger.info(f"\nNumber of eigenvalues being computed: {batch}")
            # Get eigensystem for current batch
            eigvals, eigvecs = ssl.eigsh(
                projected_metric,
                k=batch,
                ncv=ncv,
                tol=tol,
                return_eigenvectors=True,
                which="LM",
            )
            eigvals = np.real_if_close(eigvals - solver_shift)
            i = np.argsort(-eigvals)
            eigvals, eigvecs = eigvals[i], eigvecs[:, i]
            eigenvalues = (
                eigvals
                if eigenvalues is None
                else np.concatenate((eigenvalues, eigvals))
            )
            eigenvectors = (
                eigvecs if eigenvectors is None else np.hstack((eigenvectors, eigvecs))
            )
            batch_counter += 1
            if orthonormalize_eigenvectors:
                error = (
                    _orthonormality_error(eigenvectors, orthonormalize_n_probes)
                    if orthonormalize_threshold is not None
                    else None
                )
                cadence = batch_counter % orthonormalize_every_n_batches == 0
                if (error is not None and error > orthonormalize_threshold) or cadence:
                    if verbose:
                        reason = (
                            f"orthonormality error {error:.2e} > "
                            f"{orthonormalize_threshold:.2e}"
                            if error is not None and error > orthonormalize_threshold
                            else f"batch cadence every {orthonormalize_every_n_batches}"
                        )
                        logger.info(f"Re-orthonormalizing eigenvectors ({reason}).")
                    eigenvectors = _orthonormalize_columns(eigenvectors)
            _save_eigensystem(
                output_directory,
                save_eigensystem_prefix,
                eigenvalues,
                eigenvectors,
                verbose=verbose,
            )
            if verbose:
                done = eigenvalues.size
                pct = math.ceil(100.0 * done / n_eigenvalues)
                logger.info(f"Eigenvalue progress: {done}/{n_eigenvalues} ({pct}%)")

            if stop(eigenvalues):
                break
            # Project out subspace of already computed eigenvalues
            projector = _Projector(eigenvectors)
            projected_metric = _ProjectedMetric(solver_metric, projector)
    return eigenvalues, eigenvectors


_mirrored = jax.jit(lambda x: jnp.allclose(x[::2], -x[1::2]))


def _log_weight_stats(log_w, antithetic, slq_se):
    """Control-variate ELBO, variational gap and importance-sampled evidence
    from log importance weights, with standard errors over antithetic pairs."""
    units = log_w.reshape(-1, 2) if antithetic else log_w[:, None]
    k = units.shape[0]

    def se(x):
        return np.std(x, ddof=1) / np.sqrt(k)

    means = units.mean(axis=1)
    # Var(log w) = E[variance within a pair] + Var(pair mean); unbiased also for
    # correlated pair members.
    var_terms = units.var(axis=1) + (means - means.mean()) ** 2 * k / (k - 1)
    w = np.exp(units - log_w.max())
    w_means = w.mean(axis=1)
    return {
        "elbo_cv": float(means.mean()),
        "elbo_cv_se": float(np.hypot(se(means), slq_se)),
        "kl_gap": float(0.5 * var_terms.mean()),
        "kl_gap_se": float(0.5 * se(var_terms)),
        "log_evidence_is": float(log_w.max() + np.log(w.mean())),
        "log_evidence_is_se": float(np.hypot(se(w_means) / w.mean(), slq_se)),
        "is_ess": float(w.sum() ** 2 / np.sum(w**2)),
    }


def estimate_evidence_lower_bound(
    likelihood,
    samples,
    n_eigenvalues,
    *,
    compute_all=False,
    min_lh_eval=1e-3,
    n_batches=10,
    tol=0.0,
    eigensolver="arpack",
    ncv=None,
    verbose=True,
    metric_jit=True,
    output_directory=None,
    save_eigensystem_prefix="metric",
    resume_eigenvectors=None,
    resume_eigenvalues=None,
    orthonormalize_eigenvectors=True,
    orthonormalize_every_n_batches=8,
    orthonormalize_threshold=1e-6,
    orthonormalize_n_probes=2,
    trace_log_method="eigsh",
    trace_log_space="signal",
    slq_order=_DEFAULT_SLQ_ORDER,
    slq_num_samples=_DEFAULT_SLQ_NUM_SAMPLES,
    slq_key=None,
    slq_kwargs=None,
    use_radau_as_bound=False,
    slq_jit=False,
    analytic_prior_term=False,
    point_estimates=(),
    geovi_entropy_probes=0,
):
    """Provides an estimate for the Evidence Lower Bound (ELBO).

    Statistical inference deals with the problem of hypothesis testing, given
    some data and models that can describe it. In general, it is hard to find a
    good metric to discern between different models. In Bayesian Inference, the
    Bayes factor can serve this purpose. To compute the Bayes factor it is
    necessary to calculate the evidence, given the specific model :math:`p(
    d|\\text{model})` at hand. Then, the ratio between the evidence of a model
    A and the one of a model B represents how much more likely it is that model
    A represents the data better than model B.

    The evidence for an approximated-inference problem can in principle be
    calculated. However, this is only practically feasible in a low-dimensional
    setting. What often can be computed is

    .. math ::
        \\log(p(d)) - D_\\text{KL} \\left[ Q(\\theta(\\xi)|d) || p(\\theta(\\xi) | d) \\right] = -\\langle H(\\theta(
        \\xi), d)\\rangle + \\frac1 2 \\left( N + \\text{Tr } \\log\\Lambda\\right),

    where :math:`D_\\text{KL} \\left[ Q || p \\right]` is the Kullback-Leibler
    (KL) divergence between the approximating posterior distribution :math:`Q`
    and the actual posterior :math:`p`. Since the Kullback-Leibler divergence
    :math:`D_\\text{KL} [\\cdot, \\cdot] \\geq 0` is positive definite, it is
    convenient to consider the lower bound

    .. math ::
        \\log(p(d)) \\geq -\\langle H(\\theta(\\xi), d)\\rangle + \\frac1 2 \\left(N + \\text{Tr } \\log\\Lambda
        \\right),

    which takes the name of Evidence Lower Bound (ELBO).

    If the KL divergence is well minimized (which should always be the case
    when a Variational Inference approach is followed), then it is possible to
    utilize the ELBO (as a proxy for the actual evidences) and calculate the
    Bayes factors for model comparison.

    Parameters
    ----------
    likelihood : :class:`nifty.re.likelihood.Likelihood`
        Log-likelihood of the model.
    samples : :class:`nifty.re.evi.Samples`
        Collection of samples from the posterior distribution.
    n_eigenvalues : int
        Maximum number of eigenvalues to compute exactly. If
        `trace_log_method="slq"`, the remaining trace-log term is estimated
        via stochastic Lanczos quadrature. If `trace_log_method="eigsh"`, the
        remainder is approximated using the smallest computed eigenvalue and
        at least one exact eigenvalue is therefore required. Zero exact
        eigenvalues are supported in SLQ mode.
        Note that if `n_eigenvalues` equals the total number
        of relevant degrees of freedom of the problem, all relevant eigenvalues
        are always computed irrespective of other stopping criteria.
    compute_all : bool
        If True, compute all eigenvalues and eigenvectors of the relevant
        metric subspace. Overrides `n_eigenvalues`.
    min_lh_eval : float
        Smallest eigenvalue of the likelihood to be considered. If the
        estimated eigenvalues become smaller than 1 + `min_lh_eval`, the
        eigenvalue estimation terminates and uses the smallest eigenvalue as a
        proxy for all remaining eigenvalues in the trace-log estimation.
        Default is 1e-3.
    n_batches : int
        Number of batches into which the eigenvalue estimation gets subdivided.
        The batch schedule is defined for the total `n_eigenvalues`; when
        resuming, the remaining work continues with the tail of this schedule.
        Only after completing one batch the early stopping criterion based on
        `min_lh_eval` is checked for. With `eigensolver="lanczos"`, the locked
        eigenpairs are stored in chunks of the largest batch size, and the
        eigensystem is saved and `min_lh_eval` checked after each chunk; the
        eigenpairs past the batch where the check first holds are dropped,
        so that both solvers stop at the same batch. Each chunk adds to the
        compiled restart cycle: hundreds of batches take long to compile.
    tol : Optional[float]
        Tolerance on the eigenvalue calculation. Zero indicates machine
        precision. Default is 0.
    eigensolver : {"arpack", "lanczos"}
        "arpack" calls SciPy's `eigsh` on the host for each batch, with the
        eigenvectors of earlier batches projected out. "lanczos" uses the
        thick-restart Lanczos :func:`nifty.re.num.lanczos.lanczos_eigsh` on
        the device: one solve with ARPACK's convergence test, in which
        converged pairs are locked into chunks of the batch size instead of
        projected out, so the Krylov space carries over from one batch to the
        next. Each restart cycle is one jitted call, in the precision of the
        operator (float32 for a float32 model); eigenvectors resumed from a
        file are projected out, and `orthonormalize_*` apply to them only.
        Unlike "arpack" in batches, each from a new random vector, it can
        miss copies of an exactly repeated eigenvalue (for example of an
        exactly diagonal metric) and return smaller eigenvalues in their
        place, with small residuals and no warning, so a wrong ELBO; with
        `tol=0` and a small `ncv`, such copies can also stall the solve until
        its restart limit, which a small `tol` or a larger `ncv` avoids.
        `compute_all` without resumed eigenpairs uses a dense
        eigendecomposition either way. Default is "arpack".
    ncv : Optional[int]
        Number of Lanczos basis vectors per batch, larger than the batch
        size. With "lanczos", `ncv + 1` vectors of the operator size plus the
        locked chunks stay on the device. Default is ARPACK's
        `min(n, max(2 * b + 1, 20))` for batches of `b` eigenvalues.
    verbose : Optional[bool]
        Print list of eigenvalues and summary of evidence calculation. Default
        is True.
    metric_jit : bool or callable
        Whether to jit the metric. Default is True.
    output_directory : Optional[str]
        If set, saves the cumulative metric eigenvalues and eigenvectors after
        each batch to `{output_directory}/{prefix}_eigenvalues.npy` and
        `{output_directory}/{prefix}_eigenvectors.npy`. An empty string
        saves into the current working directory. Default is None (nothing
        is saved).
    save_eigensystem_prefix : str
        Prefix for eigensystem filenames. A suffix `_signal` or `_data` is
        appended automatically depending on the selected trace-log space.
        Default is "metric".
    resume_eigenvectors : Optional[np.ndarray]
        Precomputed eigenvectors to resume the eigenvalue calculation. The
        array is expected to be shaped `(metric_size, n_vectors)`.
    resume_eigenvalues : Optional[np.ndarray]
        Eigenvalues corresponding to `resume_eigenvectors`. If not provided,
        they are estimated via the metric. Required when
        `orthonormalize_eigenvectors` is True and `resume_eigenvectors` is set.
        Supplied eigenvalues are validated against the selected signal- or
        data-space operator.
    orthonormalize_eigenvectors : bool
        If True, re-orthonormalize the cumulative eigenvector basis before
        projecting out the corresponding subspace. Default is True.
    orthonormalize_every_n_batches : int
        Re-orthonormalize every N batches when `orthonormalize_eigenvectors`
        is True. Default is 8.
    orthonormalize_threshold : Optional[float]
        Re-orthonormalize whenever a randomized probe of `V.T @ V` deviates
        from the identity by more than this threshold. Set to `None` to disable
        this check. Default is 1e-6.
    orthonormalize_n_probes : int
        Number of randomized probe vectors used to estimate the orthonormality
        error. Default is 2.
    trace_log_method : {"eigsh", "slq"}
        Strategy for estimating the trace-log term. "eigsh" uses exact
        eigenvalues plus a minimum-eigenvalue approximation for the remainder.
        "slq" uses exact eigenvalues plus stochastic Lanczos Gauss quadrature
        for the remainder. Radau diagnostics are computed only when
        `use_radau_as_bound=True`.
    trace_log_space : {"auto", "signal", "data"}
        Space in which to estimate the trace-log term. "signal" uses the full
        metric in signal space with f=log. "data" uses the implicit
        data-space operator LSM^T LSM with f=log1p. "auto" selects the smaller
        of data- and signal-space dimensions (falls back to "signal" if
        data-space shapes are unavailable). Complex data leaves are split into
        (Re, Im) pairs and count as two real degrees of freedom; the latent
        parameters themselves must be real. Default is "signal".
    slq_order : int
        Lanczos order for SLQ (only used when trace_log_method="slq").
    slq_num_samples : int
        Number of Hutchinson probes for SLQ (only used when
        trace_log_method="slq"). At least two probes are required whenever
        an SLQ remainder is estimated so its stochastic uncertainty is defined.
    slq_key : int or jax.Array
        PRNG seed or key for SLQ. If None, a deterministic default is used.
    slq_kwargs : Optional[dict]
        Additional kwargs forwarded to the internal SLQ implementation
        (excluding A, f, order, num_samples, key, n, deflate_eigvecs, lam_min,
        lam_max, extra_fns, and compute_radau).
    use_radau_as_bound : bool
        If True, compute two-endpoint Gauss–Radau diagnostics for the
        *remaining* trace-log and report `upper_error`, which widens `elbo_up`.
        For f = log and f = log1p, the Gauss rule over-estimates each probe's
        quadratic form and Radau with the lower endpoint under-estimates it
        (Golub–Meurant), so the Gauss SLQ estimate already makes the ELBO
        conservative and only the upper side needs a deterministic envelope.
        With `analytic_prior_term=True`, the trace of the inverse goes the
        other way (Gauss under-, Radau over-estimates), so half that gap is
        added to `lower_error`.
        These per-probe bounds are rigorous in exact arithmetic, given that
        the spectrum of the deflated operator lies within the endpoints. The
        lower endpoint is just below 1 in signal space (1 - 1e-8, which
        needs float64) and 0 in data space
        (a data-space null space makes the quadrature fail); the upper one
        is the smallest computed eigenvalue and is valid only if the
        eigensolver found the true leading eigenvalues. Lanczos without
        reorthogonalization does not give strict bounds. At least one exact
        eigenvalue is required. Default is False. The SLQ standard error enters `elbo_se` either way.
    slq_jit : bool
        If True, JIT-compile the SLQ computation. This closes over `A`, `f`,
        `order`, and `num_samples` so they are treated as static. Compilation
        is local to this estimator invocation and is not cached across calls;
        for one-off runs the compile cost may outweigh the speedup. Default is
        False.
    analytic_prior_term : bool
        If True, compute the quadratic prior term
        :math:`\\frac{1}{2}\\langle \\xi^\\dagger \\xi \\rangle_q` analytically
        as :math:`\\frac{1}{2}(\\mathrm{Tr}\\,\\Sigma + \\bar\\xi^\\dagger\\bar\\xi)`
        with :math:`\\Sigma = \\Lambda^{-1}`. The trace is estimated from the
        exact eigenvalues plus (if needed) a centered SLQ remainder using
        :math:`f(x)=1/x-1` (signal space) or
        :math:`f(x)=1/(1+x)-1` (data space). The removed identity contribution
        is added back explicitly.
        Requires `trace_log_method="slq"` or `compute_all=True` when not all
        eigenvalues are computed. Cannot be combined with `point_estimates`.
        Default is False.
    point_estimates : tree-like structure or tuple of str
        Parameters the samples were drawn with as point estimates, in the
        same format as for :func:`draw_linear_residual` and `optimize_kl`
        (a tuple of keys or a boolean tree). Their residuals are zero, so
        only the sampled dofs count towards :math:`N`. The trace-log stays
        over the full metric :math:`M` (the inverse of the latent covariance
        above); since :math:`\\log\\det M = \\log\\det M_{aa} +
        \\log\\det(M/M_{aa})` for sampled dofs :math:`a`, with the Schur
        complement :math:`M/M_{aa}`, the result is the ELBO over the
        sampled block plus a Laplace approximation over the point-estimated
        block. It is therefore an approximation of the evidence, not a strict
        lower bound. For nonlinear models the KL-optimal point estimate need
        not be the marginal mode the Laplace term assumes. Default is no
        point estimates.
    geovi_entropy_probes : int
        Number of Rademacher probes per sample for the opt-in geoVI entropy
        diagnostic `geovi_entropy_correction`; 0 (default) skips it. The
        ELBO above uses the MGVI entropy :math:`-\\frac12 \\log\\det\\bar\\Lambda`
        at the expansion point :math:`\\bar\\xi`. For geoVI samples, the exact
        entropy adds :math:`\\Delta = \\log\\det\\bar\\Lambda - \\langle
        \\log\\det G(\\xi)\\rangle_q`, where :math:`G = 1 + \\bar A^\\dagger
        \\partial T(\\xi)` is the Jacobian of the geoVI map, :math:`T` the
        likelihood transformation and :math:`\\bar A = \\partial T(\\bar\\xi)`
        (Frank et al. 2021, Sec. 5.1). :math:`\\Delta` vanishes for linear
        models and its first-order part cancels between antithetic samples,
        so it is a second-order bias, not a bound. Per sample,
        :math:`G(\\xi_i) = \\bar\\Lambda(1 + E_i)` with :math:`E_i =
        \\bar\\Lambda^{-1}\\bar A^\\dagger(\\partial T(\\xi_i) - \\bar A)`, and
        :math:`-\\log\\det(1 + E_i) \\approx -\\mathrm{tr}\\,E_i +
        \\frac12\\mathrm{tr}\\,E_i^2` is estimated with Hutchinson probes,
        shared within antithetic pairs, neglecting third-order terms. The
        series needs the eigenvalues of :math:`E_i` well inside the unit
        circle; for strongly nonlinear models the truncation error is not
        part of the SE and can exceed it. Each probe costs two CG solves with
        :math:`\\bar\\Lambda` per sample. They are unpreconditioned: at high
        signal-to-noise each can take up to 20 metric applications per sampled
        dof, and a warning is logged when a solve hits that limit.
        The samples must be geoVI samples drawn at `samples.pos` (the
        expansion point). `optimize_kl` returns samples drawn at the previous
        iterate; redraw them at `samples.pos` (e.g. with `draw_residual`) to be
        safe. MGVI samples (whose entropy above is exact) give a meaningless
        value. With point estimates, :math:`\\Delta` covers the sampled block
        only. Requires float64 latents: in single precision the CG solves stop
        early and the result is wrong.

    Returns
    -------
    `elbo_samples` : np.array
        List of elbo samples from the posterior distribution. The samples are
        returned to allow for more accurate elbo statistics.
    stats : dict
        Dictionary with a summary of the statistics of the estimated ELBO.
        The keys of this dictionary are:

        - `elbo_mean`: mean of the ELBO samples. For `trace_log_method="eigsh"`
          the metric eigenvalues that were not computed are taken as 1
          (0 for the data-space operator), which overestimates the ELBO; only
          `elbo_lw` accounts for them.
        - `elbo_std`: standard deviation of the ELBO samples. This is the
          spread of the energy (the likelihood energy if
          `analytic_prior_term=True`) under the approximate posterior (about
          `sqrt(N/2)` for a quadratic Hamiltonian), not an error of
          `elbo_mean`.
        - `mc_se`: Monte Carlo standard error of `elbo_mean`. If the samples
          are antithetic pairs, i.e. `samples.keys` holds one key per pair and
          the members of a pair are adjacent as produced by `optimize_kl`,
          it is the standard error of the pair means; otherwise
          `elbo_std / sqrt(n_samples)`. NaN for a single pair or sample.
        - `elbo_se`: total standard error of `elbo_mean`,
          `sqrt(mc_se**2 + slq_se**2)`, where `slq_se` (also returned) is the SLQ standard
          error of the ELBO's trace terms: `trace_log_se / 2`, or with
          `analytic_prior_term=True` the error of
          `(trace-log + trace-inverse) / 2` over the shared probes (smaller
          than the sum of both errors, as the two are anti-correlated). It is
          zero without an SLQ remainder. Use `elbo_se` to propagate errors
          into Bayes factors.
        - `elbo_up`: `elbo_mean + elbo_se + upper_error`.
        - `elbo_lw`: `elbo_mean - elbo_se - lower_error`.
        - `lower_error`: deterministic correction towards lower values. For
          `trace_log_method="eigsh"` this is the legacy lower-bound term
          based on the smallest computed eigenvalue. For
          `trace_log_method="slq"` it is zero; with `use_radau_as_bound=True`
          and `analytic_prior_term=True` it is half the gap between the
          lower-endpoint Radau and the Gauss estimate of the trace of the
          inverse. The SLQ standard errors are part of `elbo_se`.
        - `upper_error`: half the gap between the Gauss and the lower-endpoint
          Radau estimates of the remaining trace-log. It bounds the quadrature
          error of that remainder only, not its stochastic (Hutchinson) error.
          Zero unless `use_radau_as_bound=True`.
        - `sample_quality`: mean of `r^T Lambda r / N` over the sample
          residuals `r`, with the metric `Lambda` at `samples.pos` and `N`
          the number of sampled (not point-estimated) dofs. It is 1 in
          expectation for exact samples of `N(0, Lambda^{-1})`. For a
          quadratic energy and `analytic_prior_term=False`, `elbo_mean` is off by
          `N / 2 * (1 - sample_quality)` from the ELBO of exact samples, so
          values far from 1 flag under-converged sampling (e.g. truncated
          CG). The variational gap KL(q||p) is not part of any error above.
        - `elbo_cv`, `elbo_cv_se`, `kl_gap`, `kl_gap_se`, `log_evidence_is`,
          `log_evidence_is_se`, `is_ess`: statistics of the log importance
          weights :math:`\\log w_i = -H(\\xi_i) + \\frac12 r_i^\\dagger
          \\Lambda r_i - \\frac12 \\log\\det\\Lambda`, i.e. :math:`\\log p(d,
          \\xi_i) - \\log q(\\xi_i)` for :math:`q = \\mathcal{N}(\\bar\\xi,
          \\Lambda^{-1})`. `elbo_cv` is their mean, a control-variate ELBO:
          it has the expectation of `elbo_mean`, differs from it by
          `N / 2 * (sample_quality - 1)` unless `analytic_prior_term=True`,
          and the quadratic part of :math:`H` cancels, so its spread is
          zero for a Wiener filter and small for near-Gaussian posteriors.
          `kl_gap` is :math:`\\frac12 \\mathrm{Var}(\\log w)`, the
          second-cumulant estimate of KL(q||p) (exact if :math:`\\log w` is
          Gaussian). `log_evidence_is` is :math:`\\log \\frac1n \\sum_i w_i`,
          a lower bound of the evidence in expectation, and `is_ess` the
          effective sample size :math:`(\\sum w)^2 / \\sum w^2` of the `n`
          samples. The `_se` keys are standard errors over antithetic pairs
          as for `mc_se`; `elbo_cv_se` and `log_evidence_is_se` include the
          SLQ error of the trace-log, and the deterministic trace-log errors
          in `lower_error` and `upper_error` apply as for `elbo_mean` (with
          `analytic_prior_term=True`, `lower_error` also holds the
          trace-inverse Radau gap, which does not apply to `elbo_cv`). The
          standard errors assume a light-tailed :math:`\\log w`, but
          :math:`\\log w` is often strongly skewed even for near-Gaussian
          posteriors. Then, with 10-20 pairs, `kl_gap_se` and
          `log_evidence_is_se` can be an order of magnitude too small,
          `kl_gap` usually underestimates the gap, and `elbo_cv_se` is a few
          times too small; with about 1000 pairs `elbo_cv_se` is reliable and
          the other two are still about 1.5-2 times too small. `kl_gap` and
          the `_se` keys are NaN for a single pair or sample. The keys are
          valid only for linear (MGVI) samples: for geoVI samples,
          :math:`\\log q` needs the per-sample :math:`\\log|\\det \\partial g
          / \\partial \\xi|`, which is not included. A warning is logged
          unless the samples are exact antithetic pairs with pair keys. With
          truncated CG, or with residuals drawn at an earlier position (as
          `optimize_kl` returns them, moved to the position after the last
          KL step), the samples do not follow :math:`q`, and `elbo_cv` is
          then not a strict lower bound and `log_evidence_is` is biased. With
          `point_estimates` the weights cover the sampled block and carry the
          same Laplace term of the point-estimated block as `elbo_mean`.
        - `trace_inv_exact`, `trace_inv_slq`, `trace_inv_const`, `trace_inv_se`,
          `trace_inv_total`, `prior_mean_sq`, `prior_term`: returned when
          `analytic_prior_term=True`.
        - `geovi_entropy_correction`, `geovi_entropy_correction_se`,
          `geovi_elbo_se`: returned when `geovi_entropy_probes > 0`. The
          estimate of :math:`\\Delta` (add it to `elbo_mean` to correct for
          the geoVI entropy; it is not added by default), its standard error
          over samples and probes (from pair means for antithetic samples, as
          `mc_se`), and the total standard error of the corrected
          `elbo_mean + geovi_entropy_correction`, which combines the
          per-sample sums with `slq_se` like `elbo_se`.

    Warning
    -------
    To perform Variational Inference there is no need to take into account
    quantities that are not explicitly dependent on the inferred parameters.
    Explicitly calculating these terms can be expensive, therefore they are
    neglected in NIFTy. Since in most cases they are also not required for model
    comparison, the provided estimate may not include terms which are constant
    in these parameters. Only when comparing models for which the likelihood
    includes (possibly data-dependent) constants (or when the ELBO is needed
    to approximate the true evidence) these contributions have to be considered.
    For example, for a Gaussian distributed signal and a linear problem
    (Wiener Filter problem) the only term missing is
    :math:`-\\frac1 2 \\log \\det |2 \\pi N|`,
    where :math:`N` is the noise covariance matrix. For complex data,
    :math:`N` is the variance of each real component and the determinant runs
    over the (Re, Im)-split data, so a complex datum with noise variance
    :math:`\\sigma^2` per component contributes
    :math:`-\\log(2 \\pi \\sigma^2)` to the missing term.

    See also
    --------
    For further details we refer to:

    - Conceptualization: M. Guardiani et al., Towards Moment-constrained
        Causal Modeling <https://doi.org/10.3390/psf2022005007> (Sec. 3.7).
    - Analytic geoVI parametrization: P. Frank et al., Geometric Variational
        Inference <https://doi.org/10.3390/e23070853> (Sec. 5.1)
    """
    if not isinstance(samples, Samples):
        raise TypeError("samples attribute should be of type `Samples`.")
    if not isinstance(likelihood, Likelihood):
        raise TypeError("likelhood is not an instance of `Likelihood`.")
    if len(samples) == 0:
        raise ValueError("estimate_evidence_lower_bound needs posterior samples.")

    trace_log_method = trace_log_method.lower()
    if trace_log_method not in ("eigsh", "slq"):
        raise ValueError("trace_log_method must be 'eigsh' or 'slq'.")
    trace_log_space = trace_log_space.lower()
    if trace_log_space not in ("auto", "signal", "data"):
        raise ValueError("trace_log_space must be 'auto', 'signal', or 'data'.")
    if eigensolver not in ("arpack", "lanczos"):
        raise ValueError("eigensolver must be 'arpack' or 'lanczos'.")

    if (
        not isinstance(geovi_entropy_probes, (int, np.integer))
        or geovi_entropy_probes < 0
    ):
        raise ValueError("geovi_entropy_probes must be a non-negative integer.")
    if geovi_entropy_probes and _ravel(samples.pos).dtype != np.float64:
        raise ValueError("geovi_entropy_probes needs float64 latents.")

    if trace_log_method == "eigsh":
        slq_only_options = [
            name
            for name, is_set in (
                ("slq_order", slq_order != _DEFAULT_SLQ_ORDER),
                ("slq_num_samples", slq_num_samples != _DEFAULT_SLQ_NUM_SAMPLES),
                ("slq_key", slq_key is not None),
                ("slq_kwargs", bool(slq_kwargs)),
                ("use_radau_as_bound", use_radau_as_bound),
                ("slq_jit", slq_jit),
            )
            if is_set
        ]
        if slq_only_options:
            raise ValueError(
                f"SLQ-only options {slq_only_options} require "
                "trace_log_method='slq'."
            )

    hamiltonian = StandardHamiltonian(likelihood)
    metric = hamiltonian.metric
    metric_linop, metric_matvec, metric_size = _ravel_metric(
        metric, samples.pos, dtype=likelihood.target.dtype, metric_jit=metric_jit
    )
    n_sampled_dofs = metric_size
    if point_estimates:
        _, _, p_frozen = _parse_point_estimates(point_estimates, samples.pos)
        n_sampled_dofs -= _ravel(p_frozen).size
        if samples._samples is not None:
            _, _, r_frozen = _parse_point_estimates(point_estimates, samples._samples)
            if any(np.any(np.asarray(r) != 0) for r in r_frozen):
                raise ValueError(
                    "samples have nonzero residuals in leaves marked as point_estimates."
                )
    if n_sampled_dofs < metric_size and analytic_prior_term:
        # The prior term would need the conditional covariance of the sampled block.
        raise ValueError("analytic_prior_term cannot be combined with point_estimates.")
    n_data_points = (
        _n_real_dofs(likelihood.lsm_tangents_shape)
        if likelihood.lsm_tangents_shape is not None
        else metric_size
    )
    n_relevant_dofs = min(n_data_points, metric_size)

    if trace_log_space == "data" and likelihood.lsm_tangents_shape is None:
        raise ValueError("trace_log_space='data' requires lsm_tangents_shape.")

    if trace_log_space == "data":
        use_data_space = True
    elif trace_log_space == "signal":
        use_data_space = False
    else:
        use_data_space = (
            likelihood.lsm_tangents_shape is not None and n_data_points <= metric_size
        )

    if use_data_space and verbose:
        logger.info(
            f"\nProjecting metric into data space for trace-log: "
            f"n_data={n_data_points}, n_signal={metric_size}."
        )

    space_suffix = "data" if use_data_space else "signal"
    save_eigensystem_prefix = f"{save_eigensystem_prefix}_{space_suffix}"

    if use_data_space:
        op_label = "data-space"
        op_linop, op_matvec, op_size = _make_data_operator(
            likelihood, samples.pos, metric_jit=metric_jit
        )
        eigenvalue_shift = 0.0
        solver_shift = 1.0
        log_np = np.log1p
        log_f = jnp.log1p
    else:
        op_label = "metric"
        op_linop, op_matvec, op_size = metric_linop, metric_matvec, metric_size
        eigenvalue_shift = 1.0
        solver_shift = 0.0
        log_np = np.log
        log_f = jnp.log
    if compute_all:
        if verbose:
            logger.info(
                f"compute_all=True; computing all {n_relevant_dofs} relevant "
                f"eigenvalues."
            )
        n_eigenvalues = n_relevant_dofs
    if not isinstance(n_eigenvalues, (int, np.integer)):
        raise TypeError("n_eigenvalues must be an integer.")
    if n_eigenvalues < 0:
        raise ValueError("n_eigenvalues must be non-negative.")
    if trace_log_method == "eigsh" and n_relevant_dofs > 0 and n_eigenvalues == 0:
        raise ValueError(
            "trace_log_method='eigsh' requires at least one eigenvalue. "
            "Use trace_log_method='slq' to estimate the full trace stochastically."
        )
    if (
        trace_log_method == "slq"
        and n_eigenvalues < n_relevant_dofs
        and slq_num_samples < 2
    ):
        raise ValueError(
            "Estimating an SLQ remainder requires at least two probes "
            "to quantify stochastic uncertainty."
        )

    eigenvalues, eigenvectors = _eigsh(
        op_linop,
        op_size,
        n_eigenvalues,
        tot_dofs=n_relevant_dofs,
        min_lh_eval=min_lh_eval,
        eigenvalue_shift=eigenvalue_shift,
        solver_shift=solver_shift,
        n_batches=n_batches,
        tol=tol,
        eigensolver=eigensolver,
        matvec=op_matvec,
        ncv=ncv,
        early_stop=not compute_all,
        verbose=verbose,
        output_directory=output_directory,
        save_eigensystem_prefix=save_eigensystem_prefix,
        resume_eigenvectors=resume_eigenvectors,
        resume_eigenvalues=resume_eigenvalues,
        orthonormalize_eigenvectors=orthonormalize_eigenvectors,
        orthonormalize_every_n_batches=orthonormalize_every_n_batches,
        orthonormalize_threshold=orthonormalize_threshold,
        orthonormalize_n_probes=orthonormalize_n_probes,
    )
    # Sums over the eigenvalues in float64, also for single-precision solves.
    eigenvalues = np.asarray([] if eigenvalues is None else eigenvalues, np.float64)
    if verbose:
        logger.info(
            f"\nComputed {eigenvalues.size} largest eigenvalues "
            f"in {op_label} space "
            f"(out of {n_relevant_dofs} relevant degrees of freedom)."
        )
        if not use_data_space and metric_size > n_relevant_dofs:
            logger.info(
                f"\nThe remaining {metric_size - n_relevant_dofs} metric "
                f"eigenvalues (out of {metric_size}) are equal to 1."
            )
        if eigenvalues.size > 0:
            logger.info(f"\n{eigenvalues}.")

    # Return a list of ELBO samples and a summary of the ELBO statistics
    log_eigenvalues = log_np(eigenvalues)
    tr_log_lat_cov_lower = 0.0
    tr_log_lat_cov_upper = 0.0
    exact_log = np.sum(log_eigenvalues)
    slq_remainder = 0.0
    slq_remainder_se = 0.0
    slq_elbo_se = 0.0

    tail_lo = None
    tail_hi = None

    trace_inv_exact = 0.0
    trace_inv_remainder = 0.0
    trace_inv_remainder_se = 0.0
    trace_inv_radau_gap = 0.0
    trace_inv_const = float(metric_size - n_relevant_dofs)
    prior_mean_sq = 0.0

    if analytic_prior_term:
        if trace_log_method == "eigsh" and n_relevant_dofs > log_eigenvalues.size:
            raise ValueError(
                "analytic_prior_term requires trace_log_method='slq' or "
                "compute_all=True when not all eigenvalues are computed."
            )
        if samples.pos is not None:
            mean = samples.pos
        elif len(samples) > 0:
            mean = tree_map(lambda x: jnp.mean(x, axis=0), samples.samples)
        else:
            mean = None
        if mean is not None:
            prior_mean_sq = float(np.asarray(vdot(mean, mean)))
        inv_eigs = 1.0 / (eigenvalues + float(use_data_space))
        trace_inv_exact = float(np.sum(inv_eigs))

    if trace_log_method == "eigsh":
        tr_log_lat_cov = -0.5 * exact_log
        if log_eigenvalues.size > 0:
            tr_log_lat_cov_lower = (
                0.5 * (n_relevant_dofs - log_eigenvalues.size) * np.min(log_eigenvalues)
            )
    else:
        if n_relevant_dofs > log_eigenvalues.size:
            if slq_num_samples < 2:
                raise ValueError(
                    "Estimating an SLQ remainder requires at least two probes "
                    "to quantify stochastic uncertainty."
                )
            if verbose:
                remaining = n_relevant_dofs - log_eigenvalues.size
                logger.info(
                    f"\nEstimating trace-log term for {remaining} eigenvalues "
                    f"via SLQ in {op_label} space."
                )
            if slq_key is None:
                slq_key = jax.random.PRNGKey(0)
            elif isinstance(slq_key, (int, np.integer)):
                slq_key = jax.random.PRNGKey(int(slq_key))
            else:
                slq_key = jnp.asarray(slq_key)
            if slq_order > op_size:
                if verbose:
                    logger.info(
                        f"slq_order={slq_order} exceeds operator size {op_size}; "
                        f"using slq_order={op_size}."
                    )
                slq_order = op_size
            slq_kwargs = {} if slq_kwargs is None else dict(slq_kwargs)
            forbidden = {
                "A",
                "f",
                "order",
                "num_samples",
                "key",
                "n",
                "deflate_eigvecs",
                "lam_min",
                "lam_max",
                "extra_fns",
                "compute_radau",
            }
            overlap = forbidden.intersection(slq_kwargs)
            if overlap:
                raise ValueError(
                    f"slq_kwargs must not contain {sorted(overlap)}; "
                    "use the dedicated parameters instead."
                )
            radau_kwargs = {}
            if use_radau_as_bound:
                # Any endpoint <= λ_min keeps the bound; stepping just below 1
                # avoids a Ritz value landing on a multiple eigenvalue 1.
                lam_min = float(eigenvalue_shift) * (1.0 - 1e-8)
                lam_max = float(np.min(eigenvalues)) if eigenvalues.size else np.nan
                if not np.isfinite(lam_max):
                    raise ValueError(
                        "use_radau_as_bound=True requires a valid upper spectral "
                        "endpoint from at least one exact eigenvalue."
                    )
                radau_kwargs = {"lam_min": lam_min, "lam_max": max(lam_min, lam_max)}
            deflate = None if eigenvectors is None else jnp.asarray(eigenvectors)
            extra_fns = None
            if analytic_prior_term:
                inv_shift = float(use_data_space)
                inv_f = lambda x: 1.0 / (inv_shift + x) - 1.0
                # Both terms enter the ELBO with -1/2 and are anti-correlated
                # over the shared probes: take the error of their sum per probe.
                extra_fns = {"inv": inv_f, "elbo": lambda x: log_f(x) + inv_f(x)}

            slq_call_kwargs = dict(
                n=op_size,
                extra_fns=extra_fns,
                compute_radau=use_radau_as_bound,
                **slq_kwargs,
                **radau_kwargs,
            )

            def _call_slq(key, deflate_eigvecs):
                return _slq_gauss_radau(
                    op_matvec,
                    log_f,
                    slq_order,
                    num_samples=slq_num_samples,
                    key=key,
                    deflate_eigvecs=deflate_eigvecs,
                    **slq_call_kwargs,
                )

            if slq_jit:
                if deflate is None:
                    # JIT requires a concrete array; an empty basis means "no deflation".
                    deflate = jnp.zeros((op_size, 0), dtype=jnp.asarray(0.0).dtype)
                slq_out = jax.jit(_call_slq)(slq_key, deflate)
            else:
                slq_out = _call_slq(slq_key, deflate)
            slq_remainder = float(np.asarray(slq_out["estimate"]))
            slq_remainder_se = float(np.asarray(slq_out["stochastic_se"]))
            slq_elbo_se = 0.5 * slq_remainder_se
            if analytic_prior_term:
                centered_inv_remainder = float(
                    np.asarray(slq_out["extra_inv_estimate"])
                )
                trace_inv_remainder = (
                    n_relevant_dofs - log_eigenvalues.size + centered_inv_remainder
                )
                trace_inv_remainder_se = float(np.asarray(slq_out["extra_inv_se"]))
                slq_elbo_se = 0.5 * float(np.asarray(slq_out["extra_elbo_se"]))
            if use_radau_as_bound:
                lo = float(np.asarray(slq_out["radau_lo"]))
                hi = float(np.asarray(slq_out["radau_hi"]))
                # Only the lower endpoint feeds a bound; a NaN upper one stays a
                # diagnostic, e.g. when eigsh stops inside a repeated eigenvalue.
                inv_lo = (
                    float(np.asarray(slq_out["extra_inv_radau_lo"]))
                    if analytic_prior_term
                    else 0.0
                )
                if not (np.isfinite(lo) and np.isfinite(inv_lo)):
                    hint = (
                        " If the data-space operator has a null space, use "
                        "trace_log_space='signal'."
                        if use_data_space
                        else ""
                    )
                    raise ValueError(
                        "Gauss-Radau quadrature failed because an endpoint is "
                        "too close to the Lanczos spectrum." + hint
                    )
                tail_lo, tail_hi = lo, hi
                if analytic_prior_term:
                    # For 1/x, Gauss under- and Radau(λ_min) over-estimates.
                    trace_inv_radau_gap = max(0.0, inv_lo - centered_inv_remainder)
            if verbose:
                logger.info(
                    f"\nTrace-log exact contribution: {exact_log:.4e}; "
                    f"SLQ remainder: {slq_remainder:.4e} "
                    f"(SE {slq_remainder_se:.2e})."
                )
        tr_log_lat_cov = -0.5 * (exact_log + slq_remainder)
        # Gauss over-estimates zᵀlog(A)z (ELBO side is conservative); Radau(λ_min)
        # under-estimates it, which bounds how much higher the ELBO can be.
        if tail_lo is not None:
            tr_log_lat_cov_upper = 0.5 * max(0.0, slq_remainder - tail_lo)
    trace_inv_total = 0.0
    prior_term = 0.0
    if analytic_prior_term:
        trace_inv_total = trace_inv_exact + trace_inv_remainder + trace_inv_const
        prior_term = 0.5 * (trace_inv_total + prior_mean_sq)
        tr_log_lat_cov_lower += 0.5 * trace_inv_radau_gap
    posterior_contribution = tr_log_lat_cov + 0.5 * n_sampled_dofs
    sample_energy = likelihood if analytic_prior_term else hamiltonian
    elbo_samples = np.array(
        list(posterior_contribution - sample_energy(s) - prior_term for s in samples)
    )

    stats = {"lower_error": tr_log_lat_cov_lower, "upper_error": tr_log_lat_cov_upper}
    if analytic_prior_term:
        stats.update(
            {
                "trace_inv_exact": float(trace_inv_exact),
                "trace_inv_slq": float(trace_inv_remainder),
                "trace_inv_const": float(trace_inv_const),
                "trace_inv_se": float(trace_inv_remainder_se),
                "trace_inv_total": float(trace_inv_total),
                "prior_mean_sq": float(prior_mean_sq),
                "prior_term": float(prior_term),
            }
        )
    if trace_log_method == "slq":
        stats.update(
            {
                "trace_log_exact": float(exact_log),
                "trace_log_slq": float(slq_remainder),
                "trace_log_se": float(slq_remainder_se),
            }
        )
        if tail_lo is not None and tail_hi is not None:
            stats["trace_log_tail_lo"] = float(tail_lo)
            stats["trace_log_tail_hi"] = float(tail_hi)
            stats["trace_log_quadrature_width"] = float(tail_hi - tail_lo)
            stats["trace_log_total_est"] = float(exact_log + slq_remainder)
            stats["trace_log_total_lo"] = float(exact_log + tail_lo)
            stats["trace_log_total_hi"] = float(exact_log + tail_hi)
    elbo_mean = np.mean(elbo_samples)
    elbo_std = np.std(elbo_samples, ddof=1)
    # `optimize_kl` stores antithetic samples as adjacent (+, -) pairs with one
    # key per pair; the two members are correlated, so average them first.
    antithetic = samples.keys is not None and 2 * len(samples.keys) == len(samples)
    mc_draws = elbo_samples.reshape(-1, 2).mean(axis=1) if antithetic else elbo_samples
    mc_se = np.std(mc_draws, ddof=1) / np.sqrt(len(mc_draws))
    elbo_se = np.sqrt(mc_se**2 + slq_elbo_se**2)
    stats["slq_se"] = slq_elbo_se
    elbo_up = elbo_mean + elbo_se + stats["upper_error"]
    elbo_lw = elbo_mean - elbo_se - stats["lower_error"]
    stats["elbo_lw"], stats["elbo_mean"], stats["elbo_up"] = (
        elbo_lw,
        elbo_mean,
        elbo_up,
    )
    stats["elbo_std"] = elbo_std
    stats["elbo_se"] = elbo_se
    stats["mc_se"] = mc_se
    # Point-estimated leaves are stored as zeros of shape (1,) * ndim.
    residuals = (
        _ravel(
            tree_map(
                lambda r, p: jnp.broadcast_to(r[i], jnp.shape(p)),
                samples._samples,
                samples.pos,
            )
        )
        for i in range(len(samples))
    )
    quad = np.array([np.vdot(r, metric_matvec(r)) for r in residuals])
    stats["sample_quality"] = float(np.mean(quad) / n_sampled_dofs)
    # log w = log p(d, ξ) - log q(ξ) = elbo_sample + (rᵀΛr - N) / 2
    log_w = elbo_samples + 0.5 * (quad - n_sampled_dofs)
    if analytic_prior_term:  # elbo_samples hold the prior term's expectation
        log_w += prior_term - 0.5 * np.array([float(vdot(s, s)) for s in samples])
    exact_pairs = antithetic and all(
        _mirrored(x) for x in tree_leaves(samples._samples)
    )
    if not exact_pairs:
        logger.warning(
            "elbo_cv, kl_gap and log_evidence_is are valid only for linear "
            "(MGVI) samples; these samples are not exact antithetic pairs with "
            "pair keys (e.g. geoVI samples, or samples without keys)."
        )
    stats.update(_log_weight_stats(log_w, antithetic, 0.5 * slq_remainder_se))
    if geovi_entropy_probes:
        delta = _geovi_entropy_correction(
            likelihood,
            samples,
            point_estimates,
            geovi_entropy_probes,
            antithetic,
            metric_jit,
        )
        pairs = lambda a: a.reshape(-1, 2).mean(axis=1) if antithetic else a
        se = lambda a: np.std(pairs(a), ddof=1) / np.sqrt(len(pairs(a)))
        stats["geovi_entropy_correction"] = float(np.mean(delta))
        stats["geovi_entropy_correction_se"] = float(se(delta))
        stats["geovi_elbo_se"] = float(np.hypot(se(elbo_samples + delta), slq_elbo_se))
    if verbose:
        trace_msg = (
            f"\nTrace-log decomposition (in log units)"
            f"\nExact eigensum : {exact_log:.4e}"
        )
        if trace_log_method == "eigsh":
            remainder = n_relevant_dofs - log_eigenvalues.size
            tail = (
                remainder * np.min(log_eigenvalues) if log_eigenvalues.size > 0 else 0.0
            )
            trace_msg += f"\nTail approx    : {tail:.4e} (n={remainder})"
        else:
            trace_msg += (
                f"\nSLQ remainder  : {slq_remainder:.4e} (SE {slq_remainder_se:.2e})"
            )
            if tail_lo is not None and tail_hi is not None:
                trace_msg += f"\nTail bounds    : [{tail_lo:.4e}, {tail_hi:.4e}]"
        logger.info(trace_msg)

        if analytic_prior_term:
            prior_msg = (
                f"\nAnalytic prior term (in log units)"
                f"\nTrace(inv) : {trace_inv_total:.4e} "
                f"(exact {trace_inv_exact:.4e}, "
                f"SLQ {trace_inv_remainder:.4e}, "
                f"const {trace_inv_const:.4e})"
                f"\nMean^2     : {prior_mean_sq:.4e}"
            )
            logger.info(prior_msg)

        s = (
            f"\nELBO decomposition (in log units)"
            f"\nELBO mean : {elbo_mean:.4e} (lower: {elbo_lw:.4e}, "
            f"upper: {elbo_up:.4e})"
            f"\nELBO se   : {elbo_se:.4e} (Monte Carlo: {mc_se:.4e})"
            f"\nE spread  : {elbo_std:.4e} (posterior std of the energy)"
            f"\nSample quality <r^T Lambda r>/N: {stats['sample_quality']:.4f}"
            f"\nControl-variate ELBO: {stats['elbo_cv']:.4e} "
            f"(se {stats['elbo_cv_se']:.4e}), KL gap ~ {stats['kl_gap']:.4e}"
        )
        if geovi_entropy_probes:
            s += (
                f"\ngeoVI entropy correction (not in ELBO mean): "
                f"{stats['geovi_entropy_correction']:.4e} "
                f"(SE {stats['geovi_entropy_correction_se']:.2e})"
            )
        logger.info(s)

    return elbo_samples, stats
