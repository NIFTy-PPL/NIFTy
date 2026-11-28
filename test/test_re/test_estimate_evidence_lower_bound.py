#!/usr/bin/env python3

# SPDX-License-Identifier: GPL-2.0+ OR BSD-2-Clause
# Author: Matteo Guardiani

import importlib

import jax
import jax.numpy as jnp
import jax.random as random
import numpy as np
import pytest
from jax.tree_util import tree_map
from numpy.testing import assert_allclose

import nifty.cl as ift
import nifty.re as jft

jax.config.update("jax_enable_x64", True)

pmp = pytest.mark.parametrize


def _make_simple_likelihood_and_samples(*, seed=0, dim=3, n_samples=2):
    key = random.PRNGKey(seed)
    key, subkey = random.split(key)
    data = random.normal(subkey, shape=(dim,))
    likelihood = jft.Gaussian(data)
    key, subkey = random.split(key)
    samples = random.normal(subkey, shape=(n_samples, dim))
    pos = jnp.zeros_like(data)
    return likelihood, jft.Samples(pos=pos, samples=samples)


def _make_linear_likelihood_and_samples(response, *, n_samples=2):
    response = jnp.asarray(response, dtype=jnp.float64)
    domain = jax.ShapeDtypeStruct((response.shape[1],), jnp.float64)
    forward = jft.Model(lambda x: response @ x, domain=domain)
    likelihood = jft.Gaussian(jnp.zeros(response.shape[0])).amend(forward)
    pos = jnp.zeros(response.shape[1])
    residuals = jnp.zeros((n_samples, response.shape[1]))
    return likelihood, jft.Samples(pos=pos, samples=residuals)


def _explicify(M, position):
    dim = 0
    for _ in position.values():
        dim += 1
    ravel = lambda x: jax.flatten_util.ravel_pytree(x)[0]
    unravel = lambda x: jax.linear_transpose(ravel, position)(x)[0]
    mat = lambda x: M(unravel(x))
    identity = np.identity(dim, dtype=np.float64)
    return np.column_stack([mat(v) for v in identity])


def get_linear_response(slope_op, intercept_op, sampling_points):
    response = lambda x: slope_op(x) * sampling_points + intercept_op(x)
    return jft.Model(response, domain=slope_op.domain | intercept_op.domain)


@pmp("seed", [0, 42])
def test_estimate_evidence_lower_bound(seed):
    # Set up signal
    n_datapoints = 8

    key = random.PRNGKey(seed)
    key, subkey = random.split(key)

    q = 0.0
    m_slope = 1.5

    sigma_q = 1.5
    sigma_m = 1.8

    intercept = jft.NormalPrior(0.0, sigma_q, name="intercept")
    slope = jft.NormalPrior(0.0, sigma_m, name="slope")

    x = random.uniform(subkey, shape=(n_datapoints,), minval=0.0, maxval=10.0)
    y = q + m_slope * x

    linear_response = get_linear_response(slope, intercept, x)
    key, subkey = random.split(key)
    rp = jft.random_like(subkey, linear_response.domain)

    R = _explicify(linear_response, rp)
    noise_level = 0.8

    noise = random.normal(subkey, shape=(n_datapoints,)) * noise_level
    data = y + noise

    N_inv = np.diag(np.ones_like(data) * (1.0 / noise_level**2))

    S = np.identity(2)
    S_inv = np.identity(2)

    D_inv = R.T @ N_inv @ R + S_inv
    D = np.linalg.inv(D_inv)

    j = R.T @ (N_inv @ data)
    m = D @ j
    m_dag_j = np.dot(m, j)

    det_2pi_D = np.linalg.det(2 * np.pi * D)
    det_2pi_S = np.linalg.det(2 * np.pi * S)

    H_0 = 0.5 * (
        np.vdot(data, (N_inv @ data))
        + n_datapoints * np.log(2 * np.pi * noise_level**2)
        + np.log(det_2pi_S)
        - m_dag_j
    )

    evidence = -H_0 + 0.5 * np.log(det_2pi_D)
    nifty_adjusted_evidence = evidence + 0.5 * n_datapoints * np.log(
        2 * np.pi * noise_level**2
    )
    likelihood_energy = jft.Gaussian(
        data=data, noise_cov_inv=lambda x: (1.0 / noise_level**2) * x
    ).amend(linear_response)

    # Minimization parameters
    n_iterations = 4
    n_samples = 10
    delta = 1e-3
    absdelta = 1e-4

    # Minimize
    samples, _ = jft.optimize_kl(
        likelihood_energy,
        jft.Vector(rp),
        n_total_iterations=n_iterations,
        n_samples=n_samples,
        # Source for the stochasticity for sampling
        key=key,
        draw_linear_kwargs=dict(
            cg_name="SL", cg_kwargs=dict(absdelta=absdelta / 10.0, maxiter=100)
        ),
        nonlinearly_update_kwargs=dict(
            minimize_kwargs=dict(
                name="SN",
                xtol=delta,
                cg_kwargs=dict(name=None),
                maxiter=5,
            )
        ),
        kl_kwargs=dict(
            minimize_kwargs=dict(
                name="M", absdelta=absdelta, cg_kwargs=dict(name="MCG"), maxiter=35
            )
        ),
        sample_mode="nonlinear_resample",
        resume=False,
    )

    # Estimate the ELBO
    elbo, stats = jft.estimate_evidence_lower_bound(likelihood_energy, samples, 2)

    assert stats["elbo_lw"] <= nifty_adjusted_evidence <= stats["elbo_up"]


@pmp("seed", [42, 18])
def test_estimate_elbo_nifty_re_vs_nifty(seed):
    # Setup
    key = random.PRNGKey(seed)
    shape = (4, 4)

    cf_zm = {"offset_mean": 0.0, "offset_std": (1e-3, 1e-4)}
    cf_fl = {
        "fluctuations": (1e-1, 5e-3),
        "loglogavgslope": (-3.0, 1e-2),
        "flexibility": None,
        "asperity": None,
    }

    # Test
    cfm = jft.CorrelatedFieldMaker("jcf_")
    cfm.set_amplitude_total_offset(**cf_zm)
    cfm.add_fluctuations(
        shape,
        distances=1.0 / shape[0],
        **cf_fl,
        prefix="",
        non_parametric_kind="power",
    )

    jcf = cfm.finalize()

    n_cfm = ift.CorrelatedFieldMaker("cf_")
    n_cfm.set_amplitude_total_offset(**cf_zm)
    n_cfm.add_fluctuations(ift.RGSpace(shape, 1.0 / shape[0]), **cf_fl)
    cf = n_cfm.finalize(prior_info=0)

    key, subkey = random.split(key)
    pos = jft.random_like(subkey, jcf.domain)

    noise_level = 0.2
    data = jcf(pos) + np.random.normal(0, 1, shape) * noise_level

    like = jft.Gaussian(data, lambda x: 1 / noise_level**2 * x).amend(jcf)

    key, subkey = random.split(key)
    rp = jft.random_like(subkey, jcf.domain)

    n_iterations = 2
    n_samples = 2
    delta = 1e-2
    absdelta = 1e-3

    samples, _ = jft.optimize_kl(
        like,
        jft.Vector(rp),
        n_total_iterations=n_iterations,
        n_samples=n_samples,
        # Source for the stochasticity for sampling
        key=key,
        draw_linear_kwargs=dict(
            cg_name="SL", cg_kwargs=dict(absdelta=absdelta / 10.0, maxiter=100)
        ),
        nonlinearly_update_kwargs=dict(
            minimize_kwargs=dict(
                name="SN",
                xtol=delta,
                cg_kwargs=dict(name=None),
                maxiter=5,
            )
        ),
        kl_kwargs=dict(
            minimize_kwargs=dict(
                name="M", absdelta=absdelta, cg_kwargs=dict(name="MCG"), maxiter=35
            )
        ),
        sample_mode="nonlinear_resample",
        resume=False,
    )

    n_samples_list = []
    n_samples = []
    neg = []
    for sample in samples:
        n_samples.append(
            ift.MultiField.from_dict(
                {
                    k[1:]: ift.makeField(cf.domain[k[1:]], np.array(v - samples.pos[k]))
                    for k, v in sample.tree.items()
                },
                cf.domain,
            )
        )
        neg.append(False)

    n_pos = {
        k[1:]: ift.makeField(
            cf.domain[k[1:]], np.array(v) if k != "cf_spectrum" else np.array(v.T)
        )
        for k, v in samples.pos.tree.items()
    }
    n_pos = ift.MultiField.from_dict(n_pos, cf.domain)
    n_samples = ift.ResidualSampleList(n_pos, n_samples, neg)

    for samp in n_samples.iterator():
        n_samples_list.append(samp.val)

    N_inv = ift.ScalingOperator(cf.target, 1 / noise_level**2)
    n_like = ift.GaussianEnergy(ift.makeField(cf.target, np.array(data)), N_inv) @ cf

    n_ham = ift.StandardHamiltonian(n_like)

    elbo, stats = jft.estimate_evidence_lower_bound(like, samples, 4, n_batches=2)
    n_elbo, nstats = ift.estimate_evidence_lower_bound(n_ham, n_samples, 4, n_batches=2)

    n_elbo_samples = []
    for n_elbo_sample in n_elbo.iterator():
        n_elbo_samples.append(n_elbo_sample.asnumpy())
    n_elbo_samples = np.array(n_elbo_samples)

    assert np.allclose(elbo, n_elbo_samples, atol=1e-8)


def test_elbo_save_and_resume(tmp_path):
    likelihood, samples = _make_simple_likelihood_and_samples(seed=0, dim=3)
    output_directory = tmp_path / "eig"

    elbo_a, _ = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        2,
        n_batches=2,
        output_directory=str(output_directory),
        metric_jit=False,
    )

    eigvals = np.load(output_directory / "metric_signal_eigenvalues.npy")
    eigvecs = np.load(output_directory / "metric_signal_eigenvectors.npy")
    assert eigvecs.shape == (3, eigvals.size)
    assert not (output_directory / "metric_eigenvalues.npy").exists()
    assert not (output_directory / "metric_eigenvectors.npy").exists()

    elbo_b, _ = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        2,
        n_batches=2,
        metric_jit=False,
        resume_eigenvalues=eigvals,
        resume_eigenvectors=eigvecs,
    )
    assert np.allclose(elbo_a, elbo_b)


def test_elbo_compute_all_saves_all_eigenvalues(tmp_path):
    likelihood, samples = _make_simple_likelihood_and_samples(seed=1, dim=3)
    output_directory = tmp_path / "all"

    jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        1,
        compute_all=True,
        output_directory=str(output_directory),
        metric_jit=False,
    )

    eigvals = np.load(output_directory / "metric_signal_eigenvalues.npy")
    assert eigvals.size == 3


def test_elbo_data_space_uses_data_filename_suffix(tmp_path):
    likelihood, samples = _make_linear_likelihood_and_samples(np.diag([2.0, 1.0]))
    output_directory = tmp_path / "data"

    jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        1,
        trace_log_space="data",
        output_directory=str(output_directory),
        metric_jit=False,
        verbose=False,
    )

    assert (output_directory / "metric_data_eigenvalues.npy").exists()
    assert (output_directory / "metric_data_eigenvectors.npy").exists()
    assert not (output_directory / "metric_eigenvalues.npy").exists()
    assert not (output_directory / "metric_signal_eigenvalues.npy").exists()


def test_elbo_early_stop_saves_partial_eigenvalues(tmp_path):
    likelihood, samples = _make_simple_likelihood_and_samples(seed=2, dim=5)
    output_directory = tmp_path / "early"

    jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        4,
        n_batches=4,
        min_lh_eval=2.0,
        output_directory=str(output_directory),
        metric_jit=False,
    )

    eigvals = np.load(output_directory / "metric_signal_eigenvalues.npy")
    assert eigvals.size < 4


def test_elbo_orthonormalize_requires_resume_eigenvalues():
    likelihood, samples = _make_simple_likelihood_and_samples(seed=3, dim=3)
    resume_vecs = np.eye(3)[:, :1]
    with pytest.raises(ValueError, match="resume_eigenvalues is required"):
        jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            2,
            metric_jit=False,
            resume_eigenvectors=resume_vecs,
            orthonormalize_eigenvectors=True,
        )


def test_elbo_orthonormalize_runs():
    likelihood, samples = _make_simple_likelihood_and_samples(seed=4, dim=3)
    elbo, _ = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        2,
        n_batches=2,
        metric_jit=False,
        orthonormalize_eigenvectors=True,
        orthonormalize_every_n_batches=2,
        orthonormalize_threshold=None,
    )
    assert elbo.shape == (len(samples),)


def test_elbo_eigsh_requires_at_least_one_eigenvalue():
    likelihood, samples = _make_simple_likelihood_and_samples(seed=5, dim=3)
    with pytest.raises(ValueError, match="at least one eigenvalue"):
        jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            0,
            metric_jit=False,
            output_directory=None,
            verbose=False,
        )


def test_elbo_slq_remainder_requires_at_least_two_probes():
    likelihood, samples = _make_simple_likelihood_and_samples(seed=6, dim=3)
    with pytest.raises(ValueError, match="at least two probes"):
        jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            0,
            trace_log_method="slq",
            slq_num_samples=1,
            metric_jit=False,
            output_directory=None,
            verbose=False,
        )


@pmp(
    "slq_option",
    [
        {"slq_order": 32},
        {"slq_num_samples": 4},
        {"slq_key": 0},
        {"slq_kwargs": {"probe_batch_size": 1}},
        {"use_radau_as_bound": True},
        {"slq_jit": True},
    ],
)
def test_elbo_rejects_slq_options_in_eigsh_mode(slq_option):
    likelihood, samples = _make_simple_likelihood_and_samples(seed=7, dim=3)
    with pytest.raises(ValueError, match="require trace_log_method='slq'"):
        jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            1,
            metric_jit=False,
            output_directory=None,
            verbose=False,
            **slq_option,
        )


def test_elbo_resume_eigensystem_must_match_selected_space():
    likelihood, samples = _make_linear_likelihood_and_samples(np.diag([2.0, 1.0]))
    signal_eigenvectors = np.eye(2)[:, :1]
    signal_eigenvalues = np.array([5.0])

    with pytest.raises(ValueError, match="selected operator"):
        jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            1,
            trace_log_method="slq",
            trace_log_space="data",
            slq_num_samples=2,
            metric_jit=False,
            output_directory=None,
            verbose=False,
            resume_eigenvectors=signal_eigenvectors,
            resume_eigenvalues=signal_eigenvalues,
        )


def test_elbo_radau_clamps_rounded_exact_endpoint(monkeypatch):
    likelihood, samples = _make_linear_likelihood_and_samples(np.zeros((2, 2)))
    elbo_module = importlib.import_module("nifty.re.evidence_lower_bound")

    def rounded_eigsh(*args, **kwargs):
        return np.array([1.0 - 1e-12]), np.eye(2)[:, :1]

    monkeypatch.setattr(elbo_module, "_eigsh", rounded_eigsh)
    _, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        1,
        trace_log_method="slq",
        trace_log_space="signal",
        slq_order=2,
        slq_num_samples=2,
        slq_key=0,
        use_radau_as_bound=True,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    assert np.isfinite(stats["lower_error"])
    assert np.isfinite(stats["upper_error"])
    assert_allclose(stats["trace_log_exact"], 0.0, atol=2e-12)


def test_elbo_slq_jit_matches_eager():
    likelihood, samples = _make_linear_likelihood_and_samples(np.diag([2.0, 1.0]))
    kwargs = dict(
        n_eigenvalues=0,
        trace_log_method="slq",
        trace_log_space="signal",
        slq_order=2,
        slq_num_samples=3,
        slq_key=0,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    eager, eager_stats = jft.estimate_evidence_lower_bound(
        likelihood, samples, slq_jit=False, **kwargs
    )
    compiled, compiled_stats = jft.estimate_evidence_lower_bound(
        likelihood, samples, slq_jit=True, **kwargs
    )

    assert_allclose(compiled, eager, atol=1e-12)
    assert_allclose(
        compiled_stats["trace_log_slq"], eager_stats["trace_log_slq"], atol=1e-12
    )


@pmp(
    "radau_lo, radau_hi, inv_radau_lo, analytic",
    [
        (jnp.nan, jnp.nan, 0.0, False),
        (jnp.nan, 1.0, 0.0, False),
        (0.5, 1.0, jnp.nan, True),
    ],
)
def test_elbo_rejects_nonfinite_lower_radau_result(
    monkeypatch, radau_lo, radau_hi, inv_radau_lo, analytic
):
    likelihood, samples = _make_linear_likelihood_and_samples(np.diag([2.0, 1.0]))
    elbo_module = importlib.import_module("nifty.re.evidence_lower_bound")

    def nonfinite_radau(*args, **kwargs):
        return {
            "estimate": jnp.asarray(0.0),
            "stochastic_se": jnp.asarray(1.0),
            "radau_lo": jnp.asarray(radau_lo),
            "radau_hi": jnp.asarray(radau_hi),
            "extra_inv_estimate": jnp.asarray(0.0),
            "extra_inv_se": jnp.asarray(0.0),
            "extra_inv_radau_lo": jnp.asarray(inv_radau_lo),
        }

    monkeypatch.setattr(elbo_module, "_slq_gauss_radau", nonfinite_radau)
    with pytest.raises(ValueError, match="endpoint is too close"):
        jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            1,
            trace_log_method="slq",
            trace_log_space="signal",
            slq_order=2,
            slq_num_samples=2,
            slq_key=0,
            use_radau_as_bound=True,
            analytic_prior_term=analytic,
            metric_jit=False,
            output_directory=None,
            verbose=False,
        )


def test_elbo_radau_tolerates_nonfinite_upper_endpoint(monkeypatch):
    likelihood, samples = _make_linear_likelihood_and_samples(np.diag([2.0, 1.0]))
    elbo_module = importlib.import_module("nifty.re.evidence_lower_bound")

    def upper_nan_radau(*args, **kwargs):
        return {
            "estimate": jnp.asarray(1.0),
            "stochastic_se": jnp.asarray(0.0),
            "radau_lo": jnp.asarray(0.5),
            "radau_hi": jnp.asarray(jnp.nan),
        }

    monkeypatch.setattr(elbo_module, "_slq_gauss_radau", upper_nan_radau)
    _, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        1,
        trace_log_method="slq",
        trace_log_space="signal",
        slq_order=2,
        slq_num_samples=2,
        slq_key=0,
        use_radau_as_bound=True,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    assert_allclose(stats["upper_error"], 0.25)
    assert np.isfinite(stats["elbo_up"])


def test_elbo_trace_log_slq_vs_exact_lognormal():
    key = random.PRNGKey(0)
    shape = (8,)

    cf_zm = {"offset_mean": 0.0, "offset_std": (1e-3, 1e-4)}
    cf_fl = {
        "fluctuations": (1e-1, 5e-3),
        "loglogavgslope": (-3.0, 1e-2),
        "flexibility": None,
        "asperity": None,
    }

    cfm = jft.CorrelatedFieldMaker("jcf_")
    cfm.set_amplitude_total_offset(**cf_zm)
    cfm.add_fluctuations(
        shape,
        distances=1.0 / shape[0],
        **cf_fl,
        prefix="",
        non_parametric_kind="power",
    )
    cf = cfm.finalize()
    logn_cf = jft.Model(lambda x: jnp.exp(cf(x)), domain=jft.Vector(cf.domain))

    key, subkey = random.split(key)
    pos_true = jft.random_like(subkey, logn_cf.domain)
    signal = logn_cf(pos_true)

    noise_level = 0.2
    key, subkey = random.split(key)
    noise = random.normal(subkey, shape=signal.shape) * noise_level
    data = signal + noise

    like = jft.Gaussian(
        data=data, noise_cov_inv=lambda x: (1.0 / noise_level**2) * x
    ).amend(logn_cf)

    key, subkey = random.split(key)
    pos = jft.random_like(subkey, logn_cf.domain)
    n_samples = 4
    keys = random.split(key, n_samples)
    offsets_list = [jft.random_like(k, logn_cf.domain) for k in keys]
    offsets = tree_map(lambda *xs: jnp.stack(xs, axis=0), *offsets_list)
    offsets = tree_map(lambda x: 0.1 * x, offsets)
    samples = jft.Samples(pos=pos, samples=offsets)

    _, stats_exact = jft.estimate_evidence_lower_bound(
        like,
        samples,
        3,
        compute_all=True,
        trace_log_method="slq",
        trace_log_space="signal",
        metric_jit=False,
        output_directory=None,
    )

    _, stats_slq = jft.estimate_evidence_lower_bound(
        like,
        samples,
        0,
        compute_all=False,
        trace_log_method="slq",
        trace_log_space="signal",
        metric_jit=False,
        slq_order=12,
        slq_num_samples=16,
        slq_key=0,
        output_directory=None,
    )

    exact_total = stats_exact["trace_log_exact"] + stats_exact["trace_log_slq"]
    approx_total = stats_slq["trace_log_exact"] + stats_slq["trace_log_slq"]
    tol = max(5 * stats_slq["trace_log_se"], 1e-8)

    assert np.abs(approx_total - exact_total) < tol


@pmp(
    "response",
    [
        np.array([[2.0, 0.0, 0.0]]),
        np.array([[2.0], [0.0], [0.0]]),
        np.diag([2.0, 0.0, 0.0]),
    ],
    ids=["signal-larger", "data-larger", "equal-rank-deficient"],
)
def test_elbo_centered_inverse_trace_in_signal_and_data_space(response):
    likelihood, samples = _make_linear_likelihood_and_samples(response)
    metric = np.eye(response.shape[1]) + response.T @ response
    expected_trace_log = np.linalg.slogdet(metric)[1]
    expected_trace_inv = np.trace(np.linalg.inv(metric))
    expected_const = response.shape[1] - min(response.shape)

    results = {}
    for space in ("signal", "data"):
        elbo, stats = jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            0,
            trace_log_method="slq",
            trace_log_space=space,
            slq_order=max(response.shape),
            slq_num_samples=5,
            slq_key=0,
            slq_kwargs={"probe_batch_size": 2},
            analytic_prior_term=True,
            metric_jit=False,
            output_directory=None,
            verbose=False,
        )
        assert_allclose(stats["trace_log_slq"], expected_trace_log, atol=1e-11)
        assert_allclose(stats["trace_inv_exact"], 0.0, atol=1e-12)
        assert_allclose(stats["trace_inv_const"], expected_const, atol=1e-12)
        assert_allclose(stats["trace_inv_total"], expected_trace_inv, atol=1e-11)
        assert stats["trace_inv_slq"] >= 0.0
        results[space] = (elbo, stats)

    assert_allclose(results["signal"][0], results["data"][0], atol=1e-11)
    assert_allclose(
        results["signal"][1]["trace_inv_total"],
        results["data"][1]["trace_inv_total"],
        atol=1e-11,
    )


def test_elbo_partial_data_space_handles_zero_response():
    likelihood, samples = _make_linear_likelihood_and_samples(np.zeros((3, 3)))

    elbo, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        1,
        trace_log_method="slq",
        trace_log_space="data",
        slq_order=3,
        slq_num_samples=3,
        slq_key=0,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    assert np.all(np.isfinite(elbo))
    assert_allclose(stats["trace_log_exact"], 0.0, atol=1e-12)
    assert_allclose(stats["trace_log_slq"], 0.0, atol=1e-12)


def test_elbo_analytic_prior_compute_all_matches_explicit_matrix():
    response = np.diag([2.0, np.sqrt(2.0), 0.0])
    likelihood, samples = _make_linear_likelihood_and_samples(response, n_samples=3)
    metric = np.eye(3) + response.T @ response
    expected_trace_log = np.linalg.slogdet(metric)[1]
    expected_trace_inv = np.trace(np.linalg.inv(metric))
    expected_elbo = -0.5 * expected_trace_log + 1.5 - 0.5 * expected_trace_inv

    elbo, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        1,
        compute_all=True,
        analytic_prior_term=True,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    assert_allclose(elbo, expected_elbo, atol=1e-12)
    assert_allclose(stats["trace_inv_exact"], expected_trace_inv, atol=1e-12)
    assert_allclose(stats["trace_inv_slq"], 0.0, atol=1e-12)
    assert_allclose(stats["trace_inv_const"], 0.0, atol=1e-12)
    assert_allclose(stats["trace_inv_total"], expected_trace_inv, atol=1e-12)


def test_elbo_analytic_prior_partial_eigenspectrum_plus_slq():
    response = np.diag([2.0, np.sqrt(2.0), 0.0])
    likelihood, samples = _make_linear_likelihood_and_samples(response)

    _, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        1,
        trace_log_method="slq",
        trace_log_space="signal",
        slq_order=3,
        slq_num_samples=5,
        slq_key=1,
        slq_kwargs={"probe_batch_size": 2},
        analytic_prior_term=True,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    assert_allclose(stats["trace_log_exact"], np.log(5.0), atol=1e-10)
    assert_allclose(stats["trace_log_slq"], np.log(3.0), atol=1e-10)
    assert_allclose(stats["trace_inv_exact"], 1.0 / 5.0, atol=1e-10)
    assert_allclose(stats["trace_inv_slq"], 1.0 / 3.0 + 1.0, atol=1e-10)
    assert_allclose(stats["trace_inv_total"], 1.0 / 5.0 + 1.0 / 3.0 + 1.0, atol=1e-10)


def test_elbo_radau_statistics_are_opt_in():
    response = np.diag([2.0, np.sqrt(2.0), 0.0])
    likelihood, samples = _make_linear_likelihood_and_samples(response)
    kwargs = dict(
        n_eigenvalues=1,
        trace_log_method="slq",
        slq_order=3,
        slq_num_samples=3,
        slq_key=2,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    _, default_stats = jft.estimate_evidence_lower_bound(likelihood, samples, **kwargs)
    _, radau_stats = jft.estimate_evidence_lower_bound(
        likelihood, samples, use_radau_as_bound=True, **kwargs
    )

    assert not any("radau" in name for name in default_stats)
    assert "trace_log_tail_lo" not in default_stats
    assert "trace_log_tail_hi" not in default_stats
    assert "trace_log_tail_lo" in radau_stats
    assert "trace_log_tail_hi" in radau_stats


def test_elbo_radau_widens_only_the_upper_side():
    # Rademacher probes on a diagonal metric see the exact remainder trace.
    response = np.diag([3.0, 2.0, 1.5, 1.0, 0.5, 0.25])
    likelihood, samples = _make_linear_likelihood_and_samples(response)
    kwargs = dict(
        n_eigenvalues=1,
        trace_log_method="slq",
        trace_log_space="signal",
        slq_order=2,
        slq_num_samples=3,
        slq_key=0,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    _, plain = jft.estimate_evidence_lower_bound(likelihood, samples, **kwargs)
    _, radau = jft.estimate_evidence_lower_bound(
        likelihood, samples, use_radau_as_bound=True, **kwargs
    )

    exact_remainder = np.sum(np.log1p(np.diag(response)[1:] ** 2))
    gauss = radau["trace_log_slq"]
    assert radau["trace_log_tail_lo"] < exact_remainder < gauss
    upper_error = 0.5 * (gauss - radau["trace_log_tail_lo"])
    assert_allclose(radau["upper_error"], upper_error, rtol=1e-12)
    assert upper_error > 0.0
    assert plain["upper_error"] == 0.0
    assert_allclose(radau["lower_error"], 0.5 * radau["trace_log_se"], atol=1e-12)
    assert_allclose(radau["lower_error"], plain["lower_error"], atol=1e-12)
    assert_allclose(radau["elbo_lw"], plain["elbo_lw"], atol=1e-12)
    assert_allclose(radau["elbo_up"], plain["elbo_up"] + upper_error, rtol=1e-12)
    # The true ELBO uses the exact trace-log and must lie below elbo_up.
    true_shift = -0.5 * (exact_remainder - gauss)
    assert radau["elbo_mean"] + true_shift <= radau["elbo_up"]


@pmp("space", ["signal", "data"])
def test_elbo_radau_bounds_the_analytic_prior_term(space):
    # Gauss under-estimates the trace of the inverse, biasing the ELBO high.
    response = np.diag([3.0, 2.0, 1.5, 1.0, 0.5, 0.25])
    likelihood, samples = _make_linear_likelihood_and_samples(response)
    _, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        1,
        trace_log_method="slq",
        trace_log_space=space,
        slq_order=2,
        slq_num_samples=3,
        slq_key=0,
        analytic_prior_term=True,
        use_radau_as_bound=True,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    remaining = 1.0 + np.diag(response)[1:] ** 2
    true_elbo = (
        stats["elbo_mean"]
        - 0.5 * (np.sum(np.log(remaining)) - stats["trace_log_slq"])
        - 0.5 * (np.sum(1.0 / remaining) - stats["trace_inv_slq"])
    )
    assert_allclose(true_elbo, -1.4582, atol=1e-4)
    assert stats["elbo_mean"] > true_elbo
    assert stats["elbo_lw"] <= true_elbo <= stats["elbo_up"]


def test_elbo_radau_handles_multiple_lower_endpoint_eigenvalue():
    # More signal than data dofs: the metric has eigenvalue 1 many times over.
    response = np.random.default_rng(0).standard_normal((20, 60))
    likelihood, samples = _make_linear_likelihood_and_samples(response)
    _, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        5,
        trace_log_method="slq",
        trace_log_space="signal",
        slq_num_samples=4,
        slq_key=0,
        use_radau_as_bound=True,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    assert np.isfinite(stats["upper_error"])
    # Gauss is exact here up to rounding, so Radau may tie it to the last ulp.
    assert stats["trace_log_tail_lo"] <= stats["trace_log_slq"] * (1 + 1e-12)


def test_elbo_radau_requires_exact_upper_endpoint():
    likelihood, samples = _make_linear_likelihood_and_samples(np.diag([2.0, 1.0]))
    with pytest.raises(ValueError, match="at least one exact eigenvalue"):
        jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            0,
            trace_log_method="slq",
            use_radau_as_bound=True,
            metric_jit=False,
            output_directory=None,
            verbose=False,
        )


def _make_complex_likelihood_and_samples(
    n_latent, n_vis, *, mixed=False, n_real=30, seed=0, dtype=np.complex128
):
    # numpy RNG keeps the responses independent of the JAX SLQ probe keys.
    rng = np.random.default_rng(seed)
    rdtype = np.finfo(dtype).dtype
    dom = jft.Vector({"x": jft.ShapeWithDtype((n_latent,), rdtype)})
    A = rng.normal(size=(n_vis, n_latent)) + 1j * rng.normal(size=(n_vis, n_latent))
    A = jnp.asarray(A / np.sqrt(n_latent), dtype=dtype)
    likelihood = jft.Gaussian(jnp.zeros(n_vis, dtype=dtype)).amend(
        lambda p: A @ p["x"], domain=dom
    )
    if mixed:
        B = jnp.asarray(
            rng.normal(size=(n_real, n_latent)) / np.sqrt(n_latent), dtype=rdtype
        )
        likelihood = (
            jft.Gaussian(jnp.zeros(n_real, dtype=rdtype)).amend(
                lambda p: B @ p["x"], domain=dom
            )
            + likelihood
        )
    pos = jft.Vector({"x": jnp.zeros(n_latent, dtype=rdtype)})
    residuals = jft.Vector(
        {"x": jnp.asarray(rng.normal(size=(2, n_latent)), dtype=rdtype)}
    )
    return likelihood, jft.Samples(pos=pos, samples=residuals)


@pmp("mixed", [False, True])
@pmp("n_latent", [200, 50])
def test_elbo_complex_data_operator_symmetric_matches_metric(n_latent, mixed):
    # 50 latents are fewer than the 80 or 110 data dofs, so the tail is tested.
    n_vis, n_real = 40, 30
    likelihood, samples = _make_complex_likelihood_and_samples(
        n_latent, n_vis, mixed=mixed, n_real=n_real
    )
    elbo_mod = importlib.import_module("nifty.re.evidence_lower_bound")

    linop, _, size = elbo_mod._make_data_operator(
        likelihood, samples.pos, metric_jit=False
    )
    data_op = elbo_mod._explicify(linop)
    assert linop.dtype == np.float64
    assert size == 2 * n_vis + (n_real if mixed else 0)
    assert data_op.shape == (size, size)
    assert_allclose(data_op, data_op.T, atol=1e-12)

    ravel = lambda x: jax.flatten_util.ravel_pytree(x)[0]
    metric = np.column_stack(
        [
            ravel(likelihood.metric(samples.pos, jft.Vector({"x": jnp.asarray(e)})))
            for e in np.identity(n_latent)
        ]
    )
    data_eigs = np.sort(np.linalg.eigvalsh(data_op))[::-1]
    metric_eigs = np.sort(np.linalg.eigvalsh(metric))[::-1]
    k = min(n_latent, size)
    assert_allclose(data_eigs[:k], metric_eigs[:k], atol=1e-10)
    assert_allclose(data_eigs[k:], 0.0, atol=1e-10)


@pmp("mixed", [False, True])
def test_elbo_complex_data_space_matches_signal_space(mixed):
    likelihood, samples = _make_complex_likelihood_and_samples(200, 40, mixed=mixed)
    common = dict(metric_jit=False, output_directory=None, verbose=False)

    exact = {
        space: jft.estimate_evidence_lower_bound(
            likelihood, samples, 1, compute_all=True, trace_log_space=space, **common
        )[0]
        for space in ("signal", "data")
    }
    assert np.all(np.isfinite(exact["data"]))
    assert_allclose(exact["data"], exact["signal"], rtol=1e-10)

    slq = {
        space: jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            5,
            trace_log_method="slq",
            trace_log_space=space,
            slq_num_samples=16,
            slq_key=0,
            **common,
        )
        for space in ("signal", "data")
    }
    assert np.all(np.isfinite(slq["data"][0]))
    se = np.hypot(slq["signal"][1]["trace_log_se"], slq["data"][1]["trace_log_se"])
    assert_allclose(slq["data"][0], slq["signal"][0], atol=3 * se)


def test_elbo_complex_data_space_save_and_resume(tmp_path):
    n_vis = 40
    likelihood, samples = _make_complex_likelihood_and_samples(200, n_vis)
    output_directory = tmp_path / "eig"
    common = dict(n_batches=2, trace_log_space="data", metric_jit=True, verbose=False)

    elbo_a, _ = jft.estimate_evidence_lower_bound(
        likelihood, samples, 6, output_directory=str(output_directory), **common
    )

    eigvals = np.load(output_directory / "metric_data_eigenvalues.npy")
    eigvecs = np.load(output_directory / "metric_data_eigenvectors.npy")
    assert np.isrealobj(eigvals) and np.isrealobj(eigvecs)
    assert eigvecs.shape == (2 * n_vis, eigvals.size)

    elbo_b, _ = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        6,
        resume_eigenvalues=eigvals,
        resume_eigenvectors=eigvecs,
        **common,
    )
    assert_allclose(elbo_a, elbo_b)


@pmp("n_latent, space", [(15, "signal"), (25, "data")])
def test_elbo_auto_counts_complex_dofs_twice(tmp_path, n_latent, space):
    # 10 visibilities are 20 real dofs: fewer latents than that keeps "signal".
    likelihood, samples = _make_complex_likelihood_and_samples(n_latent, 10)

    jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        1,
        trace_log_space="auto",
        output_directory=str(tmp_path),
        metric_jit=False,
        verbose=False,
    )

    other = "data" if space == "signal" else "signal"
    assert (tmp_path / f"metric_{space}_eigenvalues.npy").exists()
    assert not (tmp_path / f"metric_{other}_eigenvalues.npy").exists()


def test_elbo_single_precision_under_x64():
    # Solvers hand float64 vectors to both operators; the model must still see
    # float32 latents and complex64 data.
    likelihood, samples = _make_complex_likelihood_and_samples(
        60, 12, mixed=True, dtype=np.complex64
    )
    common = dict(metric_jit=True, output_directory=None, verbose=False)
    exact, slq = {}, {}
    for space in ("signal", "data"):
        exact[space] = jft.estimate_evidence_lower_bound(
            likelihood, samples, 1, compute_all=True, trace_log_space=space, **common
        )[0]
        slq[space] = jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            3,
            trace_log_method="slq",
            trace_log_space=space,
            slq_num_samples=8,
            slq_key=0,
            **common,
        )[0]
        assert np.all(np.isfinite(exact[space])) and np.all(np.isfinite(slq[space]))
    assert_allclose(exact["data"], exact["signal"], rtol=1e-4)
