#!/usr/bin/env python3

import sys
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax import jit, random, value_and_grad
from numpy.testing import assert_allclose, assert_array_equal

import nifty.re as jft

jax.config.update("jax_enable_x64", True)

pmp = pytest.mark.parametrize


def rosenbrock(x):
    return jnp.sum(100.0 * jnp.diff(x) ** 2 + (1.0 - x[:-1]) ** 2)


def himmelblau(p):
    x, y = p
    return (x**2 + y - 11.0) ** 2 + (x + y**2 - 7.0) ** 2


def matyas(p):
    x, y = p
    return 0.26 * (x**2 + y**2) - 0.48 * x * y


def eggholder(p):
    x, y = p
    return -(y + 47) * jnp.sin(jnp.sqrt(jnp.abs(x / 2.0 + y + 47.0))) - x * jnp.sin(
        jnp.sqrt(jnp.abs(x - (y + 47.0)))
    )


@pmp("ncg", (jft.newton_cg, jft.static_newton_cg))
def test_ncg_for_pytree(ncg):
    pos = jft.Vector(
        [
            jnp.array(0.0, dtype=jnp.float32),
            (jnp.array(3.0, dtype=jnp.float32),),
            {"a": jnp.array(5.0, dtype=jnp.float32)},
        ]
    )
    getters = (lambda x: x[0], lambda x: x[1][0], lambda x: x[2]["a"])
    tgt = [-10.0, 1.0, 2.0]
    met = [10.0, 40.0, 2]

    def model(p):
        losses = []
        for i, get in enumerate(getters):
            losses.append((get(p) - tgt[i]) ** 2 * met[i])
        return jnp.sum(jnp.array(losses))

    def metric(p, tan):
        m = []
        m.append(tan[0] * met[0])
        m.append((tan[1][0] * met[1],))
        m.append({"a": tan[2]["a"] * met[2]})
        return jft.Vector(m)

    res = ncg(
        fun_and_grad=value_and_grad(model),
        x0=pos,
        hessp=metric,
        maxiter=10,
        absdelta=1e-6,
    )
    for i, get in enumerate(getters):
        assert_allclose(get(res), tgt[i], atol=1e-6, rtol=1e-5)


@pmp("seed", (3637, 12, 42))
@pmp("ncg", (jft.newton_cg, jft.static_newton_cg))
def test_ncg(seed, ncg):
    key = random.PRNGKey(seed)
    x = random.normal(key, shape=(3,))
    diag = jnp.array([1.0, 2.0, 3.0])
    met = lambda y, t: t / diag
    val_and_grad = lambda y: (jnp.sum(y**2 / diag) / 2 - jnp.dot(x, y), y / diag - x)

    res = ncg(
        fun_and_grad=val_and_grad, x0=x, hessp=met, maxiter=20, absdelta=1e-6, name="N"
    )
    assert_allclose(res, diag * x, rtol=1e-4, atol=1e-4)


@pmp("seed", (3637, 12, 42))
def test_static_ncg_jittability(seed):
    key = random.PRNGKey(seed)
    x = random.normal(key, shape=(3,))
    diag = jnp.array([1.0, 2.0, 3.0])
    met = lambda y, t: t / diag
    fun = lambda y: jnp.sum(y**2 / diag) / 2 - jnp.dot(x, y)
    grad = lambda y: y / diag - x
    fun_and_grad = lambda y: (fun(y), grad(y))

    for kwargs in [{"fun": fun, "jac": grad}, {"fun_and_grad": fun_and_grad}]:
        ncg = jit(
            partial(jft.static_newton_cg, hessp=met, **kwargs),
            static_argnames=("name",),
        )
        res = ncg(x0=x, maxiter=20, absdelta=1e-6, name="N")
        assert_allclose(res, diag * x, rtol=1e-4, atol=1e-4)


@pmp("seed", (3637, 12, 42))
@pmp("cg", (jft.cg, jft.static_cg))
def test_cg(seed, cg):
    key = random.PRNGKey(seed)
    sk = random.split(key, 2)
    x = random.normal(sk[0], shape=(3,))
    # Avoid poorly conditioned matrices by shifting the elements from zero
    diag = 6.0 + random.normal(sk[1], shape=(3,))
    mat = lambda x: x / diag

    res, _ = cg(mat, x, resnorm=1e-5, absdelta=1e-5)
    assert_allclose(res, diag * x, rtol=1e-4, atol=1e-4)


@pmp("seed", (3637, 12, 42))
@pmp("cg", (jft.cg, jft.static_cg))
def test_cg_consistency(seed, cg):
    key = random.PRNGKey(seed)
    n = 3
    sk = random.split(key, 4)
    x_real = random.normal(sk[0], shape=(n,))
    x_imag = random.normal(sk[1], shape=(n,))

    # Random complex matrix
    A = random.normal(sk[2], shape=(n, n)) + 1j * random.normal(sk[3], shape=(n, n))
    # Make it Hermitian and positive definite
    H = (A + A.conj().T) / 2 + 6 * jnp.eye(n)
    mat_complex = lambda x: jnp.matmul(H, x)

    # build real counterpart
    H_real = jnp.block([[H.real, -H.imag], [H.imag, H.real]])
    mat_real = lambda x: jnp.matmul(H_real, x)

    res_complex, _ = cg(mat_complex, x_real + 1j * x_imag, resnorm=1e-5, absdelta=1e-5)
    res_real, _ = cg(mat_real, jnp.append(x_real, x_imag), resnorm=1e-5, absdelta=1e-5)
    res_complex_to_real = jnp.append(res_complex.real, res_complex.imag)

    # test complex against real
    assert_allclose(res_real, res_complex_to_real, rtol=1e-12, atol=1e-12)

    # check against explicit inversion
    res_expl = jnp.matmul(jnp.linalg.inv(H), x_real + 1j * x_imag)
    assert_allclose(res_complex, res_expl, rtol=1e-4, atol=1e-4)


@pmp("seed", (3637, 12, 42))
@pmp("cg", (jft.cg, jft.static_cg))
def test_cg_non_pos_def_failure(seed, cg):
    key = random.PRNGKey(seed)
    sk = random.split(key, 2)

    x = random.normal(sk[0], shape=(4,))
    # Purposely produce a non-positive definite matrix
    diag = jnp.concatenate((jnp.array([-1]), 6.0 + random.normal(sk[1], shape=(3,))))
    mat = lambda x: x / diag

    with pytest.raises(ValueError):
        _, info = cg(mat, x, resnorm=1e-5, absdelta=1e-5)
        if info < 0:
            raise ValueError()


@pmp("seed", (3637, 12, 42))
def test_cg_steihaug(seed):
    key = random.PRNGKey(seed)
    sk = random.split(key, 2)
    x = random.normal(sk[0], shape=(3,))
    # Avoid poorly conditioned matrices by shifting the elements from zero
    diag = 6.0 + random.normal(sk[1], shape=(3,))
    mat = lambda x: x / diag

    # Note, the solution to the subproblem with infinite trust radius is the CG
    # but with the opposite sign
    res = jft.conjugate_gradient._cg_steihaug_subproblem(
        jnp.nan, -x, mat, resnorm=1e-6, trust_radius=jnp.inf
    )
    assert_allclose(res.step, diag * x, rtol=1e-4, atol=1e-4)


@pmp("seed", (3637, 12, 42))
@pmp("size", (5, 9, 14))
def test_cg_steihaug_vs_cg_consistency(seed, size):
    key = random.PRNGKey(seed)
    sk = random.split(key, 2)

    x = random.normal(sk[0], shape=(size,))
    # Avoid poorly conditioned matrices by shifting the elements from zero
    mat_val = 6.0 + random.normal(sk[1], shape=(size, size))
    mat_val = mat_val @ mat_val.T  # Construct a symmetric matrix
    mat = lambda x: mat_val @ x

    # Note, the solution to the subproblem with infinite trust radius is the CG
    # but with the opposite sign
    for i in range(4):
        print(f"Iteration {i:02d}", file=sys.stderr)
        res_cgs = jft.conjugate_gradient._cg_steihaug_subproblem(
            jnp.nan, -x, mat, resnorm=1e-6, trust_radius=jnp.inf, miniter=i, maxiter=i
        )
        res_cg_plain, _ = jft.conjugate_gradient.cg(
            mat, x, resnorm=1e-6, miniter=i, maxiter=i
        )
        assert_allclose(res_cgs.step, res_cg_plain, rtol=1e-4, atol=1e-5)


@pmp("seed", (3637, 12, 42))
def test_static_cg_jittability(seed):
    key = random.PRNGKey(seed)
    sk = random.split(key, 2)
    x = random.normal(sk[0], shape=(3,))
    # Avoid poorly conditioned matrices by shifting the elements from zero
    diag = 6.0 + random.normal(sk[1], shape=(3,))
    mat = lambda x: x / diag

    cg = jit(partial(jft.static_cg, mat=mat))
    res, _ = cg(j=x, x0=None, resnorm=1e-5, absdelta=1e-5)
    assert_allclose(res, diag * x, rtol=1e-4, atol=1e-4)


@pmp(
    "fun_and_init",
    (
        (rosenbrock, jnp.zeros(2)),
        # (himmelblau, jnp.zeros(2)),  # FIXME: a tough cookie
        (matyas, jnp.ones(2) * 6.0),
        (eggholder, jnp.ones(2) * 100.0),
    ),
)
@pmp("ncg", (jft.newton_cg, jft.static_newton_cg))
@pmp("maxiter", (jnp.inf, None))
def test_minimize_ncg(fun_and_init, ncg, maxiter):
    from jax import grad, hessian
    from scipy.optimize import minimize as opt_minimize

    func, x0 = fun_and_init
    jax_res = ncg(
        func,
        x0,
        maxiter=maxiter,
        xtol=1e-6,
        energy_reduction_factor=None,
        name="N",
    )
    scipy_res = opt_minimize(
        func, x0, jac=grad(func), hess=hessian(func), method="trust-ncg"
    ).x
    assert_allclose(jax_res, scipy_res, rtol=2e-6, atol=2e-5)


@pmp(
    "fun_and_init",
    (
        (rosenbrock, jnp.zeros(2)),
        (himmelblau, jnp.zeros(2)),
        (matyas, jnp.ones(2) * 6.0),
        (eggholder, jnp.ones(2) * 100.0),
    ),
)
@pmp("optdax_optimizer", (optax.lbfgs(), optax.adam(learning_rate=0.1)))
def test_minimize_optax_wrapper(fun_and_init, optdax_optimizer):
    from jax import grad, hessian
    from scipy.optimize import minimize as opt_minimize

    func, x0 = fun_and_init
    nifty_res = jft.optimize.optax_wrapper(
        func,
        x0,
        optimizer=optdax_optimizer,
        miniter=50,
        maxiter=700,
        xtol=1e-7,
        name="M",
    ).x
    scipy_res = opt_minimize(
        func, x0, jac=grad(func), hess=hessian(func), method="trust-ncg"
    ).x
    assert_allclose(nifty_res, scipy_res, rtol=2e-6, atol=2e-5)


@pmp(
    "fun_and_init",
    (
        (rosenbrock, jnp.zeros(2)),
        (himmelblau, jnp.zeros(2)),
        (matyas, jnp.ones(2) * 6.0),
        (eggholder, jnp.ones(2) * 100.0),
    ),
)
@pmp("maxiter", (jnp.inf, None))
def test_minimize_trust_ncg(fun_and_init, maxiter):
    from jax import grad, hessian
    from scipy.optimize import minimize as opt_minimize

    func, x0 = fun_and_init

    result = jft.minimize(
        func,
        x0,
        method="trust-ncg",
        options=dict(
            maxiter=maxiter,
            energy_reduction_factor=None,
            gtol=1e-6,
            initial_trust_radius=1.0,
            max_trust_radius=1000.0,
        ),
    )
    jax_res = result.x

    # Use JAX primitives to take derivates
    result = opt_minimize(
        func, x0, jac=grad(func), hess=hessian(func), method="trust-ncg"
    )
    scipy_res = result.x

    assert_allclose(jax_res, scipy_res, rtol=2e-6, atol=2e-5)


def _scaled_problem(scale):
    """Nonlinear least-squares energy times `scale`, with its metric.

    At `scale=1`, `|g_0|_1 ~ 0.7`: the order-one gradient SciPy's forcing term assumes.
    """
    scale = scale * 2.0**-16
    n = 32
    key = random.PRNGKey(7)
    kern = jnp.exp(-0.5 * (jnp.arange(-4, 5) / 2.0) ** 2)
    fwd = lambda x: jnp.exp(0.5 * jnp.convolve(x, kern, mode="same"))
    data = fwd(random.normal(key, (n,))) + 0.05 * random.normal(key + 1, (n,))

    def energy(x):
        return scale * (0.5 * jnp.sum(((data - fwd(x)) / 0.05) ** 2) + 0.5 * x @ x)

    def metric(x, t):
        _, jt = jax.jvp(fwd, (x,), (t,))
        return scale * (jax.vjp(fwd, x)[1](jt / 0.05**2)[0] + t)

    return value_and_grad(energy), metric, jnp.zeros(n)


# Line-search variants: energy criterion off, so the residual target decides.
# trust_ncg: `gtol` is absolute, so it is disabled and runs to `maxiter` instead.
_NCG_VARIANTS = {
    "ncg": (jft.optimize._newton_cg, {"energy_reduction_factor": None}),
    "static_ncg": (jft.optimize._static_newton_cg, {"energy_reduction_factor": None}),
    "trust_ncg": (jft.optimize._trust_ncg, {"gtol": 0.0, "maxiter": 12}),
}


# 2**40 ~ 1e12 scales every floating-point operation exactly
@pmp("variant", tuple(_NCG_VARIANTS))
@pmp("forcing", ("absolute", "relative"))
def test_ncg_cg_forcing_scale(variant, forcing):
    ncg, kw = _NCG_VARIANTS[variant]
    res = []
    for scale in (1.0, 2.0**40):
        vg, metric, x0 = _scaled_problem(scale)
        r = ncg(None, x0, fun_and_grad=vg, hessp=metric, cg_forcing=forcing, **kw)
        res.append((r.x, int(r.nit), int(r.nhev)))
    (x1, nit1, nhev1), (x2, nit2, nhev2) = res
    if forcing == "relative":
        assert_array_equal(x1, x2)
        assert (nit1, nhev1) == (nit2, nhev2)
    # η tightens on the unscaled problem but stays at its cap on the scaled one
    elif variant == "trust_ncg":  # fixed iteration count, see `_NCG_VARIANTS`
        assert nhev2 < nhev1  # less inner work per step
    else:
        assert nit2 > nit1  # shorter Newton steps, slower convergence


def _record_resnorm(variant):
    """Wrap the inner solver of `variant` to record `(|g|_1, resnorm)` per call."""
    calls = []
    record = lambda g, rn: calls.append((float(jnp.sum(jnp.abs(g))), float(rn)))
    if variant == "trust_ncg":
        sp = jft.conjugate_gradient._cg_steihaug_subproblem

        def spy(f, g, hessp, **kw):
            jax.debug.callback(record, g, kw["resnorm"])
            return sp(f, g, hessp, **kw)

        return calls, {"subproblem": spy}
    cg = (
        jft.conjugate_gradient._cg
        if variant == "ncg"
        else jft.conjugate_gradient._static_cg
    )

    def spy(mat, j, **kw):
        jax.debug.callback(record, j, kw["resnorm"])
        return cg(mat, j, **kw)

    return calls, {"cg": spy}


@pmp("variant", tuple(_NCG_VARIANTS))
@pmp("forcing", (None, "absolute", "relative"))
@pmp("forcing_max", (None, 0.1))
def test_ncg_cg_forcing_resnorm(variant, forcing, forcing_max):
    ncg, kw = _NCG_VARIANTS[variant]
    vg, metric, x0 = _scaled_problem(2.0**40)
    calls, spy = _record_resnorm(variant)
    opt = {"cg_forcing": forcing, "cg_forcing_max": forcing_max}
    opt = {k: v for k, v in opt.items() if v is not None}
    ncg(None, x0, fun_and_grad=vg, hessp=metric, **{"maxiter": 12, **kw}, **spy, **opt)

    mag_g, resnorm = np.array(calls).T
    eta_max = 0.5 if forcing_max is None else forcing_max
    s = mag_g[0] if forcing == "relative" else 1.0
    eta = np.minimum(eta_max, np.sqrt(mag_g / s))
    assert len(calls) > 2
    assert_allclose(resnorm, eta * mag_g, rtol=1e-12)
    if forcing == "relative":
        assert forcing_max is not None or eta[-1] < eta_max  # tightens as |g| shrinks
    else:
        assert_array_equal(eta, eta_max)  # |g| ~ 1e12 pins η at its cap


@pmp(
    "call",
    (
        lambda **kw: jft.newton_cg(**kw),
        lambda **kw: jft.static_newton_cg(**kw),
        lambda **kw: jft.trust_ncg(**kw),
        lambda fun_and_grad, x0, **kw: jft.minimize(
            lambda x: fun_and_grad(x)[0], x0, method="newton-cg", options=kw
        ),
        lambda fun_and_grad, x0, **kw: jft.minimize(
            lambda x: fun_and_grad(x)[0], x0, method="trust-ncg", options=kw
        ),
    ),
)
def test_ncg_cg_forcing_validation(call):
    vg, metric, x0 = _scaled_problem(1.0)
    with pytest.raises(ValueError, match="cg_forcing"):
        call(fun_and_grad=vg, x0=x0, hessp=metric, maxiter=2, cg_forcing="scaled")


def test_ncg_cg_forcing_relative_at_optimum():
    # g_0 = 0 must not turn the relative forcing term into 0/0
    vg = lambda x: (0.5 * x @ x, x)
    with jax.debug_nans(True):
        r = jft.optimize._newton_cg(
            None,
            jnp.zeros(3),
            fun_and_grad=vg,
            hessp=lambda x, t: t,
            cg_forcing="relative",
        )
    assert_array_equal(r.x, 0.0)


if __name__ == "__main__":
    test_minimize_ncg((rosenbrock, jnp.zeros(2)), jft.static_newton_cg, jnp.inf)
    # test_minimize_ncg((himmelblau, jnp.zeros(2)), jft.static_newton_cg, jnp.inf)
    test_ncg_for_pytree(jft.static_newton_cg)
