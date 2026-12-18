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

from nifty.re.evi import concatenate_zip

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

    # `elbo_se` is a one-sigma error of the mean; allow three sigma.
    width = 3 * stats["elbo_se"]
    lower = stats["elbo_mean"] - width - stats["lower_error"]
    assert lower <= nifty_adjusted_evidence <= stats["elbo_mean"] + width
    # Linear model: the offset from the evidence is the finite-sample error of
    # <r^T Lambda r>, which `sample_quality` measures (N = 2 latent dofs).
    offset = stats["elbo_mean"] - nifty_adjusted_evidence
    assert_allclose(offset, 1.0 - stats["sample_quality"], atol=1e-3)
    # `optimize_kl` stores antithetic pairs adjacently with one key per pair.
    pair_means = elbo.reshape(-1, 2).mean(axis=1)
    assert_allclose(stats["mc_se"], np.std(pair_means, ddof=1) / np.sqrt(n_samples))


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


@pmp("eigensolver", ["arpack", "lanczos"])
def test_elbo_save_and_resume(tmp_path, eigensolver):
    likelihood, samples = _make_simple_likelihood_and_samples(seed=0, dim=3)
    output_directory = tmp_path / "eig"

    elbo_a, _ = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        2,
        n_batches=2,
        eigensolver=eigensolver,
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
        eigensolver=eigensolver,
        metric_jit=False,
        resume_eigenvalues=eigvals,
        resume_eigenvectors=eigvecs,
    )
    assert np.allclose(elbo_a, elbo_b)


@pmp("compute_all", [False, True])
def test_elbo_saves_nothing_by_default(tmp_path, monkeypatch, compute_all):
    likelihood, samples = _make_simple_likelihood_and_samples(seed=1, dim=3)
    monkeypatch.chdir(tmp_path)

    jft.estimate_evidence_lower_bound(
        likelihood, samples, 1, compute_all=compute_all, metric_jit=False
    )

    assert list(tmp_path.iterdir()) == []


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
            "extra_elbo_se": jnp.asarray(0.0),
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


@pmp("dtype", [np.complex128, np.complex64])
@pmp("method", ["eigsh", "slq"])
@pmp("space", ["signal", "data"])
def test_elbo_lanczos_eigensolver_matches_arpack(space, method, dtype):
    # 54 relevant dofs, 9 eigenvalues in 3 batches: later batches project out
    # the eigenvectors of earlier ones.
    likelihood, samples = _make_complex_likelihood_and_samples(
        60, 12, mixed=True, dtype=dtype
    )
    kw = dict(trace_log_method=method, trace_log_space=space, n_batches=3)
    if method == "slq":
        kw.update(slq_num_samples=4, slq_key=0)
    out = {
        solver: jft.estimate_evidence_lower_bound(
            likelihood, samples, 9, eigensolver=solver, verbose=False, **kw
        )
        for solver in ("arpack", "lanczos")
    }
    tol = 1e-10 if dtype == np.complex128 else 1e-4
    assert_allclose(out["lanczos"][0], out["arpack"][0], rtol=tol)
    assert out["lanczos"][1].keys() == out["arpack"][1].keys()
    for key, value in out["arpack"][1].items():
        assert_allclose(out["lanczos"][1][key], value, rtol=tol, atol=tol, err_msg=key)


def test_elbo_lanczos_saves_each_chunk_and_stops_early(tmp_path, monkeypatch):
    # 60 eigenvalues in chunks of 10; the first below 1 + min_lh_eval = 21 is
    # the 34th, so the solve stops after the fourth chunk.
    lam = 1 + 100 * np.exp(-np.arange(300) / 20)
    likelihood, samples = _make_linear_likelihood_and_samples(np.diag(np.sqrt(lam - 1)))
    elbo_module = _elbo_module()
    calls, saved = [], []
    solve, save = elbo_module.lanczos_eigsh, elbo_module._save_eigensystem

    def counted(op, v0, k, **kwargs):
        calls.append((k, kwargs["chunk"]))
        return solve(op, v0, k, **kwargs)

    def recorded(directory, prefix, eigenvalues, eigenvectors, **kwargs):
        saved.append(eigenvalues.size)
        return save(directory, prefix, eigenvalues, eigenvectors, **kwargs)

    monkeypatch.setattr(elbo_module, "lanczos_eigsh", counted)
    monkeypatch.setattr(elbo_module, "_save_eigensystem", recorded)
    jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        60,
        n_batches=6,
        min_lh_eval=20.0,
        eigensolver="lanczos",
        output_directory=str(tmp_path),
        verbose=False,
    )
    assert calls == [(60, 10)]
    assert saved == [10, 20, 30, 40]
    eigvals = np.load(tmp_path / "metric_signal_eigenvalues.npy")
    assert_allclose(eigvals, lam[:40], rtol=1e-12)


def test_elbo_lanczos_stops_at_the_same_batch_as_arpack(tmp_path):
    # Batches [2] * 5 + [1] * 5, so chunks of 2; the first eigenvalue below
    # 1 + min_lh_eval = 63 is the 11th, which ends a batch but not a chunk.
    lam = 1 + 100 * np.exp(-np.arange(300) / 20)
    likelihood, samples = _make_linear_likelihood_and_samples(np.diag(np.sqrt(lam - 1)))
    out = {}
    for solver in ("arpack", "lanczos"):
        (tmp_path / solver).mkdir()
        out[solver] = jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            15,
            n_batches=10,
            min_lh_eval=62.0,
            eigensolver=solver,
            output_directory=str(tmp_path / solver),
            verbose=False,
        )
        eigvals = np.load(tmp_path / solver / "metric_signal_eigenvalues.npy")
        assert_allclose(eigvals, lam[:11], rtol=1e-10)
    for key, value in out["arpack"][1].items():
        assert_allclose(out["lanczos"][1][key], value, rtol=1e-10, err_msg=key)


def test_elbo_lanczos_resumes_from_saved_eigenpairs(tmp_path):
    # The resumed eigenvectors are projected out: the solve must not find
    # their eigenvalues again.
    lam = 1 + 100 * np.exp(-np.arange(300) / 20)
    likelihood, samples = _make_linear_likelihood_and_samples(np.diag(np.sqrt(lam - 1)))
    common = dict(min_lh_eval=1e-6, metric_jit=False, verbose=False)
    jft.estimate_evidence_lower_bound(
        likelihood, samples, 10, output_directory=str(tmp_path / "a"), **common
    )
    base = tmp_path / "a" / "metric_signal"
    jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        30,
        eigensolver="lanczos",
        resume_eigenvalues=np.load(f"{base}_eigenvalues.npy"),
        resume_eigenvectors=np.load(f"{base}_eigenvectors.npy"),
        output_directory=str(tmp_path / "b"),
        **common,
    )
    eigvals = np.load(tmp_path / "b" / "metric_signal_eigenvalues.npy")
    assert_allclose(eigvals, lam[:30], rtol=1e-12)


@pmp("eigensolver", ["arpack", "lanczos"])
def test_elbo_passes_ncv_to_the_eigensolver(eigensolver):
    # 9 eigenvalues in 3 batches: both solvers need ncv > 3.
    likelihood, samples = _make_simple_likelihood_and_samples(seed=8, dim=20)
    with pytest.raises(ValueError, match="ncv"):
        jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            9,
            n_batches=3,
            eigensolver=eigensolver,
            ncv=3,
            verbose=False,
        )


def test_elbo_rejects_unknown_eigensolver():
    likelihood, samples = _make_simple_likelihood_and_samples(seed=6, dim=3)
    with pytest.raises(ValueError, match="eigensolver"):
        jft.estimate_evidence_lower_bound(
            likelihood, samples, 1, eigensolver="lobpcg", metric_jit=False
        )


def test_elbo_lanczos_eigensolver_raises_without_convergence(monkeypatch):
    likelihood, samples = _make_simple_likelihood_and_samples(seed=7, dim=4)
    elbo_module = _elbo_module()
    solve = elbo_module.lanczos_eigsh

    def unconverged(*args, **kwargs):
        vals, vecs, info = solve(*args, **kwargs)
        return vals, vecs, dict(info, n_converged=info["n_converged"] - 1)

    monkeypatch.setattr(elbo_module, "lanczos_eigsh", unconverged)
    with pytest.raises(RuntimeError, match="converged 1 of 2"):
        jft.estimate_evidence_lower_bound(
            likelihood, samples, 2, n_batches=1, eigensolver="lanczos", verbose=False
        )


def _make_point_estimate_problem(n_samples):
    """Linear Gaussian model with a sampled block `a` and a point-estimated
    block `b` at its exact posterior mean; returns the exact log evidence."""
    rng = np.random.default_rng(3)
    na, nb, m = 30, 10, 60
    ra, rb = rng.standard_normal((m, na)), 3 * rng.standard_normal((m, nb))
    d = ra @ rng.standard_normal(na) + rb @ rng.standard_normal(nb)
    d += rng.standard_normal(m)
    domain = {
        "a": jax.ShapeDtypeStruct((na,), jnp.float64),
        "b": jax.ShapeDtypeStruct((nb,), jnp.float64),
    }
    forward = jft.Model(lambda x: ra @ x["a"] + rb @ x["b"], domain=domain)
    likelihood = jft.Gaussian(jnp.asarray(d)).amend(forward)
    r = np.hstack([ra, rb])
    cov_d = np.eye(m) + r @ r.T
    # Same convention as the estimator: no -N/2 log(2 pi) terms.
    log_z = -0.5 * d @ np.linalg.solve(cov_d, d) - 0.5 * np.linalg.slogdet(cov_d)[1]
    precision = np.eye(na + nb) + r.T @ r
    mean = np.linalg.solve(precision, r.T @ d)
    pos = jft.Vector({"a": jnp.asarray(mean[:na]), "b": jnp.asarray(mean[na:])})
    # Exact antithetic draws from q(a) = N(mean_a, precision_aa^-1), as
    # `draw_linear_residual(..., point_estimates=("b",))` would give them.
    chol = np.linalg.cholesky(precision[:na, :na])
    res_a = np.linalg.solve(chol.T, rng.standard_normal((na, n_samples // 2))).T
    res_a = np.concatenate([res_a, -res_a])
    residuals = {"a": jnp.asarray(res_a), "b": jnp.zeros((len(res_a), nb))}
    samples = jft.Samples(pos=pos, samples=jft.Vector(residuals))
    return likelihood, samples, log_z, nb


@pmp("point_estimates", [("b",), jft.Vector({"a": False, "b": True})])
def test_elbo_point_estimates_match_exact_evidence(point_estimates):
    likelihood, samples, log_z, nb = _make_point_estimate_problem(200)
    kwargs = dict(compute_all=True, output_directory=None, verbose=False)
    elbo, stats = jft.estimate_evidence_lower_bound(
        likelihood, samples, 40, point_estimates=point_estimates, **kwargs
    )
    assert abs(stats["elbo_mean"] - log_z) < 3 * stats["elbo_se"]
    # Ignoring the point estimates overcounts the entropy by 1/2 per frozen dof.
    elbo_ignored, _ = jft.estimate_evidence_lower_bound(
        likelihood, samples, 40, **kwargs
    )
    assert_allclose(elbo_ignored - elbo, 0.5 * nb, rtol=1e-10)


def test_elbo_point_estimates_reject_analytic_prior_term():
    likelihood, samples, _, _ = _make_point_estimate_problem(2)
    with pytest.raises(ValueError, match="point_estimates"):
        jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            40,
            compute_all=True,
            analytic_prior_term=True,
            point_estimates=("b",),
            output_directory=None,
            verbose=False,
        )


def test_elbo_point_estimates_reject_nonzero_frozen_residuals():
    likelihood, samples, _, _ = _make_point_estimate_problem(2)
    residuals = samples._samples
    residuals = jft.Vector({"a": residuals["a"], "b": residuals["b"] + 1.0})
    samples = jft.Samples(pos=samples.pos, samples=residuals)
    with pytest.raises(ValueError, match="nonzero residuals"):
        jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            40,
            compute_all=True,
            point_estimates=("b",),
            output_directory=None,
            verbose=False,
        )


def test_elbo_all_false_point_estimates_allow_analytic_prior_term():
    likelihood, samples, _, _ = _make_point_estimate_problem(2)
    kwargs = dict(
        compute_all=True,
        analytic_prior_term=True,
        output_directory=None,
        verbose=False,
    )
    elbo, _ = jft.estimate_evidence_lower_bound(likelihood, samples, 40, **kwargs)
    elbo_pe, _ = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        40,
        point_estimates=jft.Vector({"a": False, "b": False}),
        **kwargs,
    )
    assert_allclose(elbo_pe, elbo, rtol=1e-12)


@pmp(
    "method, space",
    [("eigsh", "signal"), ("eigsh", "data"), ("slq", "signal"), ("slq", "data")],
)
@pmp("cplx", [False, True])
def test_elbo_matches_exact_evidence_linear_gaussian(cplx, method, space):
    # With the exact posterior as Q the KL vanishes, so the ELBO is log Z.
    rng = np.random.default_rng(11)
    n, m, sig, n_pairs = 40, 30, 0.7, 200
    cnoise = lambda *s: rng.normal(size=s) + (1j * rng.normal(size=s) if cplx else 0)
    R = cnoise(m, n)
    d = R @ rng.normal(size=n) + sig * cnoise(m)
    # Realified data: a complex datum is two real dofs with variance sig**2 each.
    Rr = np.vstack([R.real, R.imag]) if cplx else R
    dr = np.concatenate([d.real, d.imag]) if cplx else d
    C = sig**2 * np.eye(dr.size) + Rr @ Rr.T
    log_z = (
        -0.5 * dr @ np.linalg.solve(C, dr) - 0.5 * np.linalg.slogdet(2 * np.pi * C)[1]
    )
    # The energy drops 1/2 log det(2 pi N) over the realified data.
    log_z += 0.5 * dr.size * np.log(2 * np.pi * sig**2)

    domain = jax.ShapeDtypeStruct((n,), jnp.float64)
    forward = jft.Model(lambda x: jnp.asarray(R) @ x, domain=domain)
    lh = jft.Gaussian(jnp.asarray(d), noise_cov_inv=lambda x: x / sig**2).amend(forward)
    prec = np.eye(n) + Rr.T @ Rr / sig**2
    mean = np.linalg.solve(prec, Rr.T @ dr / sig**2)
    r = (np.linalg.cholesky(np.linalg.inv(prec)) @ rng.normal(size=(n, n_pairs))).T
    samples = jft.Samples(
        pos=jnp.asarray(mean), samples=jnp.asarray(np.vstack([r, -r]))
    )

    if method == "eigsh":
        kw = dict(compute_all=True)
    else:
        kw = dict(trace_log_method="slq", slq_num_samples=256)
    elbo, stats = jft.estimate_evidence_lower_bound(
        lh,
        samples,
        5,
        trace_log_space=space,
        verbose=False,
        output_directory=None,
        **kw,
    )
    pair_se = elbo.reshape(2, -1).mean(0).std(ddof=1) / np.sqrt(n_pairs)
    se = pair_se + 0.5 * stats.get("trace_log_se", 0.0)
    assert abs(stats["elbo_mean"] - log_z) < 4 * se


def _wiener_filter(*, n=30, m=20, seed=1):
    """Wiener filter with unit noise, its exact posterior and log-evidence."""
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((m, n)) * 3.0 / np.sqrt(n)
    d = R @ rng.standard_normal(n) + rng.standard_normal(m)
    forward = jft.Model(
        lambda x: jnp.asarray(R) @ x, domain=jax.ShapeDtypeStruct((n,), jnp.float64)
    )
    likelihood = jft.Gaussian(jnp.asarray(d)).amend(forward)
    Lam = np.eye(n) + R.T @ R
    post_mean = np.linalg.solve(Lam, R.T @ d)
    # log-evidence up to the constants NIFTy drops (unit noise)
    C = np.eye(m) + R @ R.T
    log_z = -0.5 * d @ np.linalg.solve(C, d) - 0.5 * np.linalg.slogdet(C)[1]
    return likelihood, Lam, post_mean, log_z


def _antithetic(pos, residuals, keys):
    """Adjacent (+, -) pairs with one key per pair, as `optimize_kl` stores them."""
    residuals = jnp.asarray(residuals)
    zipped = concatenate_zip(residuals, -residuals)
    return jft.Samples(pos=jnp.asarray(pos), samples=zipped, keys=keys)


def test_elbo_mc_se_matches_spread_over_repeated_runs():
    n, n_pairs, n_runs = 30, 5, 60
    likelihood, Lam, post_mean, _ = _wiener_filter(n=n)
    L_inv_T = np.linalg.inv(np.linalg.cholesky(Lam)).T  # r = L^-T z ~ N(0, Lam^-1)
    rng = np.random.default_rng(7)

    means, mc_ses, iid_ses = [], [], []
    for _ in range(n_runs):
        res = (L_inv_T @ rng.standard_normal((n, n_pairs))).T
        samples = _antithetic(post_mean, res, random.split(random.PRNGKey(0), n_pairs))
        elbo, stats = jft.estimate_evidence_lower_bound(
            likelihood,
            samples,
            n,
            compute_all=True,
            metric_jit=False,
            output_directory=None,
            verbose=False,
        )
        means.append(stats["elbo_mean"])
        mc_ses.append(stats["mc_se"])
        iid_ses.append(np.std(elbo, ddof=1) / np.sqrt(elbo.size))
        assert stats["elbo_se"] == stats["mc_se"]  # eigsh: no SLQ term
        assert_allclose(stats["elbo_up"] - stats["elbo_mean"], stats["mc_se"])

    # Pair mean H(m) + r^T Lam r / 2 has variance N/2 (r^T Lam r ~ chi^2_N).
    expected = np.sqrt(n / 2 / n_pairs)
    spread = np.std(means, ddof=1)
    assert_allclose(spread, expected, rtol=0.2)
    # rms, as the mean of the std of a few pair means is biased low
    assert_allclose(np.sqrt(np.mean(np.square(mc_ses))), expected, rtol=0.1)
    # Treating the 2 n_pairs members as independent is too small by sqrt(2).
    assert np.mean(iid_ses) < 0.8 * spread


def test_elbo_mc_se_without_pair_keys_treats_samples_as_independent():
    likelihood, _, post_mean, _ = _wiener_filter()
    rng = np.random.default_rng(3)
    res = 0.3 * rng.standard_normal((3, post_mean.size))
    pairs = _antithetic(post_mean, res, random.split(random.PRNGKey(0), 3))
    plain = jft.Samples(pos=pairs.pos, samples=pairs._samples)
    kw = dict(
        n_eigenvalues=1,
        compute_all=True,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    elbo, stats = jft.estimate_evidence_lower_bound(likelihood, pairs, **kw)
    pair_means = elbo.reshape(-1, 2).mean(axis=1)
    assert_allclose(stats["mc_se"], np.std(pair_means, ddof=1) / np.sqrt(3))
    _, stats = jft.estimate_evidence_lower_bound(likelihood, plain, **kw)
    assert_allclose(stats["mc_se"], np.std(elbo, ddof=1) / np.sqrt(6))


def test_elbo_sample_quality_predicts_truncated_cg_bias():
    n, n_pairs = 30, 4
    likelihood, Lam, post_mean, log_z = _wiener_filter(n=n)
    keys = random.split(random.PRNGKey(11), n_pairs)

    def draw(cg_kwargs):
        pos = jnp.asarray(post_mean)
        return [
            jft.draw_linear_residual(likelihood, pos, k, cg_kwargs=cg_kwargs)[0]
            for k in keys
        ]

    def quality_of(res):
        res = np.asarray(res)
        return np.mean(np.einsum("ij,jk,ik->i", res, Lam, res)) / n

    res = draw(dict(maxiter=1))
    samples = _antithetic(post_mean, res, keys)
    _, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        n,
        compute_all=True,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    quality = quality_of(res)
    assert_allclose(stats["sample_quality"], quality, rtol=1e-10)
    # Same keys, converged CG: the truncation shows far above the MC noise.
    assert quality - quality_of(draw(dict(maxiter=200))) > 0.5
    # Quadratic energy at the exact mean: the ELBO is off by N/2 (1 - quality).
    assert_allclose(stats["elbo_mean"] - log_z, 0.5 * n * (1.0 - quality), atol=1e-8)


@pmp("space", ["signal", "data"])
def test_elbo_slq_se_matches_spread_over_probe_keys(space):
    rng = np.random.default_rng(0)
    response = rng.standard_normal((10, 10)) / np.sqrt(10)
    likelihood, _ = _make_linear_likelihood_and_samples(response)
    samples = jft.Samples(pos=jnp.zeros(10), samples=jnp.asarray(rng.random((3, 10))))
    kw = dict(
        n_eigenvalues=0,
        trace_log_method="slq",
        trace_log_space=space,
        slq_order=10,
        slq_num_samples=8,
        analytic_prior_term=True,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    terms, slq_ses, linear_sums = [], [], []
    for key in range(40):
        _, stats = jft.estimate_evidence_lower_bound(
            likelihood, samples, slq_key=key, **kw
        )
        terms.append(0.5 * (stats["trace_log_slq"] + stats["trace_inv_slq"]))
        slq_ses.append(stats["slq_se"])
        linear_sums.append(0.5 * (stats["trace_log_se"] + stats["trace_inv_se"]))
        assert stats["lower_error"] == 0.0  # the SLQ error is in elbo_se only
        assert_allclose(stats["elbo_se"], np.hypot(stats["mc_se"], stats["slq_se"]))
        assert_allclose(stats["elbo_lw"], stats["elbo_mean"] - stats["elbo_se"])
        assert_allclose(stats["elbo_up"], stats["elbo_mean"] + stats["elbo_se"])

    spread = np.std(terms, ddof=1)
    assert_allclose(np.mean(slq_ses), spread, rtol=0.25)
    # Trace-log and trace-inverse are anti-correlated over the shared probes.
    assert np.mean(linear_sums) > 1.5 * spread


def _elbo_module():
    return importlib.import_module("nifty.re.evidence_lower_bound")


@pmp("analytic_prior_term", [False, True])
@pmp("paired", [True, False])
def test_elbo_log_weights_are_log_z_for_a_wiener_filter(analytic_prior_term, paired):
    n, n_pairs = 30, 4
    likelihood, Lam, post_mean, log_z = _wiener_filter(n=n)
    # Any residuals: for a quadratic energy, log w = log Z at every sample.
    res = np.random.default_rng(2).standard_normal((n_pairs, n))
    samples = _antithetic(post_mean, res, random.split(random.PRNGKey(0), n_pairs))
    if not paired:
        samples = jft.Samples(pos=samples.pos, samples=samples._samples)
    _, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        n,
        compute_all=True,
        analytic_prior_term=analytic_prior_term,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    assert_allclose(stats["elbo_cv"], log_z, rtol=0, atol=1e-8)
    assert_allclose(stats["log_evidence_is"], log_z, rtol=0, atol=1e-8)
    assert_allclose([stats["elbo_cv_se"], stats["kl_gap"]], 0.0, atol=1e-8)
    assert_allclose(stats["is_ess"], 2 * n_pairs)
    assert abs(stats["elbo_mean"] - log_z) > 1.0  # the plain estimate is off
    if not analytic_prior_term:  # else elbo_mean has the exact prior term
        assert_allclose(
            stats["elbo_mean"] - stats["elbo_cv"],
            0.5 * n * (1.0 - stats["sample_quality"]),
            atol=1e-8,
        )


def test_elbo_log_weights_with_point_estimates_are_log_z():
    likelihood, samples, log_z, _ = _make_point_estimate_problem(6)
    _, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        40,
        point_estimates=("b",),
        compute_all=True,
        output_directory=None,
        verbose=False,
    )
    assert_allclose(stats["elbo_cv"], log_z, rtol=0, atol=1e-8)
    assert_allclose(stats["kl_gap"], 0.0, atol=1e-8)


def test_elbo_log_weights_with_sampler_point_estimate_residuals():
    likelihood, samples, log_z, _ = _make_point_estimate_problem(2)
    keys = random.split(random.PRNGKey(1), 2)
    res = [
        jft.draw_linear_residual(
            likelihood,
            samples.pos,
            k,
            point_estimates=("b",),
            cg_kwargs=dict(maxiter=5),
        )[0]
        for k in keys
    ]
    res = tree_map(lambda *x: jnp.stack(x), res[0], -res[0], res[1], -res[1])
    assert res["b"].shape[1:] == (1,)  # frozen leaves are stored collapsed
    samples = jft.Samples(pos=samples.pos, samples=res, keys=keys)
    _, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        40,
        point_estimates=("b",),
        compute_all=True,
        output_directory=None,
        verbose=False,
    )
    assert_allclose(stats["elbo_cv"], log_z, rtol=0, atol=1e-8)


@pmp("analytic_prior_term", [False, True])
def test_elbo_log_weights_carry_the_slq_trace_log_error(analytic_prior_term):
    n = 30
    likelihood, _, post_mean, log_z = _wiener_filter(n=n)
    res = np.random.default_rng(2).standard_normal((4, n))
    samples = _antithetic(post_mean, res, random.split(random.PRNGKey(0), 4))
    _, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        5,
        trace_log_method="slq",
        slq_num_samples=50,
        analytic_prior_term=analytic_prior_term,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )
    # log w is constant here, so only the trace-log (not the prior) error enters.
    assert_allclose(stats["elbo_cv_se"], 0.5 * stats["trace_log_se"])
    assert stats["elbo_cv_se"] > 0.0
    assert abs(stats["elbo_cv"] - log_z) < 3 * stats["elbo_cv_se"]


def test_elbo_log_weights_match_quadrature_for_a_nonlinear_toy():
    """2-D model with exp forward, 6 data points and sigma = 0.3. The exact
    ELBO of q = N(mean, Lam^-1), its variational gap and the evidence are
    computed by quadrature on a grid."""
    from scipy.special import logsumexp

    sig, n_pairs = 0.3, 1000
    rng = np.random.default_rng(5)
    xs = np.linspace(-1.0, 1.0, 6)
    A = np.stack([np.full(6, 1.2), 0.9 * xs], axis=1)
    d = np.exp(A @ np.array([0.4, -0.7])) + sig * rng.standard_normal(6)

    def ham(x):  # NIFTy convention: no normalization constants
        return 0.5 * np.sum((d - np.exp(x @ A.T)) ** 2, -1) / sig**2 + 0.5 * np.sum(
            x**2, -1
        )

    g = np.linspace(-6.0, 6.0, 801)
    dx = g[1] - g[0]
    X = np.stack(np.meshgrid(g, g, indexing="ij"), axis=-1)
    log_p = -ham(X) - np.log(2 * np.pi)  # with the prior's normalization
    log_z = logsumexp(log_p) + 2 * np.log(dx)
    mean = np.einsum("ijk,ij->k", X, np.exp(log_p - log_z) * dx**2)
    J = np.exp(A @ mean)[:, None] * A
    Lam = np.eye(2) + J.T @ J / sig**2
    quad = np.einsum("ijk,kl,ijl->ij", X - mean, Lam, X - mean)
    log_det = np.linalg.slogdet(Lam)[1]
    q = np.exp(-0.5 * quad + 0.5 * log_det - np.log(2 * np.pi)) * dx**2
    log_w = -ham(X) + 0.5 * quad - 0.5 * log_det
    elbo = np.sum(q * log_w)
    half_var = 0.5 * np.sum(q * (log_w - elbo) ** 2)
    assert_allclose(np.sum(q), 1.0, atol=1e-10)

    forward = jft.Model(
        lambda x: jnp.exp(jnp.asarray(A) @ x),
        domain=jax.ShapeDtypeStruct((2,), jnp.float64),
    )
    likelihood = jft.Gaussian(
        jnp.asarray(d),
        noise_cov_inv=lambda x: x / sig**2,
        noise_std_inv=lambda x: x / sig,
    ).amend(forward)
    L_inv_T = np.linalg.inv(np.linalg.cholesky(Lam)).T
    res = (L_inv_T @ np.random.default_rng(0).standard_normal((2, n_pairs))).T
    samples = _antithetic(mean, res, random.split(random.PRNGKey(0), n_pairs))
    _, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        2,
        compute_all=True,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    assert abs(stats["elbo_cv"] - elbo) < 3 * stats["elbo_cv_se"]
    assert stats["elbo_cv_se"] < 0.1 * stats["mc_se"]
    assert abs(stats["kl_gap"] - half_var) < 3 * stats["kl_gap_se"]
    assert abs(stats["kl_gap"] - (log_z - elbo)) < 3 * stats["kl_gap_se"]
    assert stats["kl_gap_se"] < 0.3 * stats["kl_gap"]
    # Importance sampling recovers most of the gap.
    assert abs(stats["log_evidence_is"] - log_z) < 0.3 * (log_z - elbo)


@pmp("antithetic", [True, False])
def test_elbo_log_weight_stats_against_direct_formulas(antithetic):
    from scipy.special import logsumexp

    log_w = np.random.default_rng(4).standard_normal(8)
    stats = _elbo_module()._log_weight_stats(log_w, antithetic, 0.0)
    units = log_w.reshape(-1, 2).mean(axis=1) if antithetic else log_w
    assert_allclose(stats["elbo_cv"], np.mean(log_w))
    assert_allclose(stats["elbo_cv_se"], np.std(units, ddof=1) / np.sqrt(units.size))
    assert_allclose(stats["log_evidence_is"], logsumexp(log_w) - np.log(8))
    w = np.exp(log_w)
    assert_allclose(stats["is_ess"], w.sum() ** 2 / np.sum(w**2))
    wu = w.reshape(-1, 2).mean(axis=1) if antithetic else w
    is_se = np.std(wu, ddof=1) / np.sqrt(wu.size) / w.mean()  # delta method
    assert_allclose(stats["log_evidence_is_se"], is_se)
    if not antithetic:
        assert_allclose(stats["kl_gap"], 0.5 * np.var(log_w, ddof=1))
    # Identical pair members are one draw each, not two.
    paired = _elbo_module()._log_weight_stats(np.repeat(log_w, 2), True, 0.3)
    assert_allclose(paired["kl_gap"], 0.5 * np.var(log_w, ddof=1))
    se = np.std(log_w, ddof=1) / np.sqrt(8)
    assert_allclose(paired["elbo_cv_se"], np.hypot(se, 0.3))
    is_se = np.std(w, ddof=1) / np.sqrt(8) / w.mean()
    assert_allclose(paired["log_evidence_is_se"], np.hypot(is_se, 0.3))
    # Gaussian log w with variance 1: SE of Var/2 is sqrt(2 / n) / 2.
    many = np.random.default_rng(0).standard_normal(20000)
    stats = _elbo_module()._log_weight_stats(many, antithetic, 0.0)
    assert_allclose(stats["kl_gap_se"], 0.5 * np.sqrt(2 / many.size), rtol=0.05)
    # One pair (or sample) gives NaN errors, not a crash.
    with np.errstate(divide="ignore", invalid="ignore"):
        one = _elbo_module()._log_weight_stats(log_w[: 1 + antithetic], antithetic, 0)
    assert np.isnan(one["kl_gap"]) and np.isfinite(one["elbo_cv"])


def test_elbo_requires_samples():
    likelihood, _, post_mean, _ = _wiener_filter()
    with pytest.raises(ValueError, match="needs posterior samples"):
        jft.estimate_evidence_lower_bound(
            likelihood, jft.Samples(pos=jnp.asarray(post_mean), samples=None), 1
        )


def test_elbo_log_weights_warn_unless_samples_are_exact_pairs(monkeypatch):
    likelihood, _, post_mean, _ = _wiener_filter()
    res = np.random.default_rng(3).standard_normal((2, post_mean.size))
    keys = random.split(random.PRNGKey(0), 2)
    mgvi = _antithetic(post_mean, res, keys)
    geovi_like = jft.Samples(
        pos=mgvi.pos, samples=mgvi._samples.at[1].add(1e-3), keys=keys
    )
    no_keys = jft.Samples(pos=mgvi.pos, samples=mgvi._samples)
    warnings = []
    monkeypatch.setattr(_elbo_module().logger, "warning", warnings.append)
    kw = dict(
        n_eigenvalues=1,
        compute_all=True,
        metric_jit=False,
        output_directory=None,
        verbose=False,
    )

    jft.estimate_evidence_lower_bound(likelihood, mgvi, **kw)
    assert warnings == []
    for samples in (geovi_like, no_keys):
        jft.estimate_evidence_lower_bound(likelihood, samples, **kw)
        assert "linear (MGVI) samples" in warnings.pop()


def test_elbo_sample_quality_with_point_estimated_residuals():
    # The sampler stores a frozen leaf's residual as zeros of shape (1,) * ndim.
    K = jnp.asarray(np.random.default_rng(0).standard_normal((6, 8)) / 3.0)
    domain = {
        "x": jax.ShapeDtypeStruct((8,), jnp.float64),
        "b": jax.ShapeDtypeStruct((2,), jnp.float64),
    }
    forward = jft.Model(lambda p: jnp.exp(K @ p["x"] + p["b"][0]), domain=domain)
    likelihood = jft.Gaussian(jnp.ones(6)).amend(forward)
    pos = jft.Vector({"x": jnp.zeros(8), "b": jnp.full(2, 0.1)})
    res = [
        jft.draw_residual(likelihood, pos, k, point_estimates=("b",))[0]
        for k in random.split(random.PRNGKey(0), 2)
    ]
    assert res[0]["b"].shape == (2, 1)  # (+, -) pair, frozen leaf not expanded
    stacked = tree_map(lambda *r: jnp.concatenate(r), *res)
    full = tree_map(
        lambda r, p: jnp.broadcast_to(r, r.shape[:1] + p.shape), stacked, pos
    )
    kw = dict(n_eigenvalues=3, metric_jit=False, output_directory=None, verbose=False)

    _, stats = jft.estimate_evidence_lower_bound(
        likelihood, jft.Samples(pos=pos, samples=stacked), **kw
    )
    _, stats_full = jft.estimate_evidence_lower_bound(
        likelihood, jft.Samples(pos=pos, samples=full), **kw
    )
    assert_allclose(stats["sample_quality"], stats_full["sample_quality"])
    assert stats["sample_quality"] > 0.0


def _geovi_problem(point_estimates):
    """geoVI samples of a nonlinear model and the exact entropy correction."""
    n, m, sig, n_pairs = 30, 24, 0.1, 8
    rng = np.random.default_rng(1)
    K = jnp.asarray(rng.standard_normal((m, n)) / np.sqrt(n))
    domain = {
        "x": jax.ShapeDtypeStruct((n,), jnp.float64),
        "b": jax.ShapeDtypeStruct((1,), jnp.float64),
    }
    forward = jft.Model(lambda p: jnp.exp(K @ p["x"] + p["b"]), domain=domain)
    pos = jft.Vector({"x": jnp.asarray(rng.standard_normal(n)), "b": jnp.array([0.2])})
    d = forward(pos) + sig * rng.standard_normal(m)
    lh = jft.Gaussian(d, noise_cov_inv=lambda r: r / sig**2).amend(forward)
    draw = jax.jit(
        lambda k: jft.draw_residual(
            lh,
            pos,
            k,
            point_estimates=point_estimates,
            minimize=jft.optimize._static_newton_cg,
            minimize_kwargs=dict(xtol=1e-10, maxiter=50),
            cg_kwargs=dict(absdelta=1e-12, maxiter=500),
        )[0]
    )
    keys = random.split(random.PRNGKey(3), n_pairs)
    res = tree_map(lambda *a: jnp.concatenate(a), *(draw(k) for k in keys))
    samples = jft.Samples(pos=pos, samples=res, keys=keys)

    # Dense log det of the geoVI map's Jacobian on the sampled block.
    ravel = lambda x: jax.flatten_util.ravel_pytree(x)[0]
    lh_f, p = lh.freeze(point_estimates=point_estimates, primals=pos)
    p_flat, unravel = jax.flatten_util.ravel_pytree(p)
    g = lambda x: x + ravel(lh_f.left_sqrt_metric(p, lh_f.transformation(unravel(x))))
    logdet = lambda x: np.linalg.slogdet(np.asarray(jax.jacfwd(g)(x)))[1]
    liquid = lambda s: ravel(lh.freeze(point_estimates=point_estimates, primals=s)[1])
    exact = np.array([logdet(p_flat) - logdet(liquid(s)) for s in samples])
    return lh, samples, exact


@pmp("point_estimates", [(), ("b",)])
def test_elbo_geovi_entropy_correction_matches_exact(point_estimates):
    lh, samples, exact = _geovi_problem(point_estimates)
    _, stats = jft.estimate_evidence_lower_bound(
        lh,
        samples,
        3,
        trace_log_method="slq",
        point_estimates=point_estimates,
        geovi_entropy_probes=16,
        output_directory=None,
        verbose=False,
    )
    est = stats["geovi_entropy_correction"]
    se = stats["geovi_entropy_correction_se"]
    assert abs(np.mean(exact)) > 3 * se  # the correction is resolved
    assert abs(est - np.mean(exact)) < 2 * se  # 1 SE would hinge on the probe draw


def test_elbo_geovi_entropy_correction_vanishes_for_linear_model():
    likelihood, _, post_mean, _ = _wiener_filter()
    res = 0.3 * np.random.default_rng(3).standard_normal((3, post_mean.size))
    samples = _antithetic(post_mean, res, random.split(random.PRNGKey(0), 3))
    _, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        3,
        trace_log_method="slq",
        geovi_entropy_probes=4,
        output_directory=None,
        verbose=False,
    )
    assert stats["geovi_entropy_correction"] == 0.0
    assert stats["geovi_entropy_correction_se"] == 0.0
    assert stats["slq_se"] > 0.0
    assert_allclose(stats["geovi_elbo_se"], stats["elbo_se"], rtol=1e-12)
    _, default = jft.estimate_evidence_lower_bound(
        likelihood, samples, 3, trace_log_method="slq", verbose=False
    )
    assert "geovi_entropy_correction" not in default  # opt-in


@pmp("dtype, probes", [(jnp.float64, -1), (jnp.float32, 1)])
def test_elbo_geovi_entropy_probes_rejects_invalid_input(dtype, probes):
    likelihood, samples = _make_simple_likelihood_and_samples()
    samples = jft.Samples(
        pos=samples.pos.astype(dtype), samples=samples._samples.astype(dtype)
    )
    with pytest.raises(ValueError, match="geovi_entropy_probes"):
        jft.estimate_evidence_lower_bound(
            likelihood, samples, 1, geovi_entropy_probes=probes, verbose=False
        )


def test_elbo_geovi_entropy_correction_solves_ill_conditioned_metric():
    # More dofs than CG's default cap of 200 iterations, and a metric with
    # condition number ~1e6, against dense solves with the same probes.
    n, m, sig, n_pairs, n_probes = 300, 250, 0.01, 2, 2
    rng = np.random.default_rng(1)
    K = jnp.asarray(rng.standard_normal((m, n)) / np.sqrt(n))
    domain = jax.ShapeDtypeStruct((n,), jnp.float64)
    forward = jft.Model(lambda x: jnp.exp(K @ x), domain=domain)
    pos = jnp.asarray(rng.standard_normal(n))
    d = forward(pos) + sig * rng.standard_normal(m)
    lh = jft.Gaussian(d, noise_cov_inv=lambda r: r / sig**2).amend(forward)
    res = 0.05 * rng.standard_normal((n_pairs, n))
    samples = _antithetic(pos, res, random.split(random.PRNGKey(0), n_pairs))

    elbo_module = importlib.import_module("nifty.re.evidence_lower_bound")
    est = elbo_module._geovi_entropy_correction(lh, samples, (), n_probes, True, True)

    jac = jax.jacfwd(lh.transformation)
    A = np.asarray(jac(pos))
    Lam = np.eye(n) + A.T @ A
    keys = random.split(random.fold_in(random.PRNGKey(0), 1), len(samples))
    dense = []
    for i, s in enumerate(samples):
        E = np.linalg.solve(Lam, A.T @ (np.asarray(jac(s)) - A))
        z = np.asarray(random.rademacher(keys[i // 2], (n_probes, n), jnp.float64))
        dense.append(
            np.mean(-np.sum(z * (z @ E.T), 1) + 0.5 * np.sum(z * (z @ (E @ E).T), 1))
        )
    assert_allclose(est, dense, rtol=1e-5)


def test_elbo_geovi_elbo_se_uses_per_sample_sums(monkeypatch):
    likelihood, _, post_mean, _ = _wiener_filter()
    res = 0.3 * np.random.default_rng(3).standard_normal((3, post_mean.size))
    samples = _antithetic(post_mean, res, random.split(random.PRNGKey(0), 3))
    delta = np.array([0.5, -0.4, 0.1, 0.3, -0.2, 0.6])
    elbo_module = importlib.import_module("nifty.re.evidence_lower_bound")
    monkeypatch.setattr(elbo_module, "_geovi_entropy_correction", lambda *a, **k: delta)
    elbo, stats = jft.estimate_evidence_lower_bound(
        likelihood,
        samples,
        3,
        trace_log_method="slq",
        geovi_entropy_probes=1,
        output_directory=None,
        verbose=False,
    )
    pair_se = lambda a: np.std(a.reshape(-1, 2).mean(1), ddof=1) / np.sqrt(3)
    assert_allclose(stats["geovi_entropy_correction"], np.mean(delta))
    assert_allclose(stats["geovi_entropy_correction_se"], pair_se(delta))
    expected = np.hypot(pair_se(elbo + delta), stats["slq_se"])
    assert_allclose(stats["geovi_elbo_se"], expected, rtol=1e-12)
