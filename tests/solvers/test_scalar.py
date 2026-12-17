"""Tests for solve_monotone: batched safeguarded Newton/bisection with an implicit backward."""

import pytest
import torch

from noodl.solvers.scalar import solve_monotone


def _cube_minus_c(x, c):
    return x**3 - c


def _sign_step(x, c):
    # Zero derivative everywhere except (undefined) at the root itself: forces every
    # iteration into the bisection fallback (dfx == 0 always), so convergence needs exactly
    # ceil(log2(bracket_width / tol)) iterations -- a controlled way to make max_iter too
    # small deterministically, without relying on any particular Newton trajectory.
    return torch.sign(x - c)


def test_finds_cube_root_of_a_scalar():
    c = torch.tensor(8.0, dtype=torch.float64)
    lo = torch.tensor(0.0, dtype=torch.float64)
    hi = torch.tensor(10.0, dtype=torch.float64)
    x = solve_monotone(_cube_minus_c, lo, hi, c)
    torch.testing.assert_close(x, torch.tensor(2.0, dtype=torch.float64), atol=1e-9, rtol=1e-9)


def test_finds_batched_cube_roots_of_random_c():
    torch.manual_seed(0)
    c = torch.empty(20, dtype=torch.float64).uniform_(-50.0, 50.0)
    bound = c.abs().pow(1.0 / 3.0) + 5.0
    x = solve_monotone(_cube_minus_c, -bound, bound, c)
    torch.testing.assert_close(x**3, c, atol=1e-8, rtol=1e-8)


def test_root_exactly_at_a_bracket_end():
    c = torch.tensor(0.0, dtype=torch.float64)  # root of x^3 = 0 is x = 0 = lo
    lo = torch.tensor(0.0, dtype=torch.float64)
    hi = torch.tensor(5.0, dtype=torch.float64)
    x = solve_monotone(_cube_minus_c, lo, hi, c)
    torch.testing.assert_close(x, torch.tensor(0.0, dtype=torch.float64), atol=1e-9, rtol=1e-9)


def test_raises_when_f_lo_and_f_hi_have_the_same_sign():
    c = torch.tensor(-100.0, dtype=torch.float64)  # x^3 - c > 0 on all of [0, 1]
    lo = torch.tensor(0.0, dtype=torch.float64)
    hi = torch.tensor(1.0, dtype=torch.float64)
    with pytest.raises(RuntimeError):
        solve_monotone(_cube_minus_c, lo, hi, c)


def test_gradcheck_root_wrt_c():
    c = torch.tensor([1.0, -8.0, 27.0], dtype=torch.float64, requires_grad=True)
    lo = torch.full((3,), -5.0, dtype=torch.float64)
    hi = torch.full((3,), 5.0, dtype=torch.float64)

    def f(c_):
        return solve_monotone(_cube_minus_c, lo, hi, c_)

    assert torch.autograd.gradcheck(f, (c,), eps=1e-6, atol=1e-6)


def test_raises_on_non_convergence_when_max_iter_is_too_small_for_the_bracket():
    # Pure bisection (see _sign_step) on a 2e15-wide bracket needs ~91 iterations to reach
    # tol=1e-12; max_iter=5 leaves it far short, and this must raise rather than silently
    # return the under-converged midpoint.
    c = torch.tensor(0.0, dtype=torch.float64)
    lo = torch.tensor(-1e15, dtype=torch.float64)
    hi = torch.tensor(1e15, dtype=torch.float64)
    with pytest.raises(RuntimeError):
        solve_monotone(_sign_step, lo, hi, c, max_iter=5)


def test_well_conditioned_root_still_converges_silently_within_default_max_iter():
    # Same bracket and step function as the non-convergence test above, but with enough
    # iterations budgeted (default max_iter=100 comfortably covers the ~91 bisections
    # needed): must NOT raise, and must find the root to within tol.
    c = torch.tensor(0.0, dtype=torch.float64)
    lo = torch.tensor(-1e15, dtype=torch.float64)
    hi = torch.tensor(1e15, dtype=torch.float64)
    x = solve_monotone(_sign_step, lo, hi, c)
    torch.testing.assert_close(x, torch.tensor(0.0, dtype=torch.float64), atol=1e-9, rtol=1e-9)


def test_gradient_matches_the_implicit_function_rule():
    # d(root)/dc for x^3 = c is 1 / (3 x^2); check the closed form against autograd.
    c = torch.tensor(8.0, dtype=torch.float64, requires_grad=True)
    lo = torch.tensor(0.0, dtype=torch.float64)
    hi = torch.tensor(10.0, dtype=torch.float64)
    x = solve_monotone(_cube_minus_c, lo, hi, c)
    (grad_c,) = torch.autograd.grad(x, c)
    torch.testing.assert_close(grad_c, torch.tensor(1.0 / (3.0 * 2.0**2), dtype=torch.float64))


def test_f_and_df_matches_autograd_path_and_preserves_gradients():
    def cube_and_df(x, c):
        return x**3 - c, 3.0 * x**2

    c_val = torch.tensor([1.0, -8.0, 27.0], dtype=torch.float64)
    lo = torch.full((3,), -5.0, dtype=torch.float64)
    hi = torch.full((3,), 5.0, dtype=torch.float64)

    ref = solve_monotone(_cube_minus_c, lo, hi, c_val)
    got = solve_monotone(_cube_minus_c, lo, hi, c_val, f_and_df=cube_and_df)
    torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12)

    c_grad = c_val.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda c_: solve_monotone(_cube_minus_c, lo, hi, c_, f_and_df=cube_and_df),
        (c_grad,),
        eps=1e-6,
        atol=1e-6,
    )


def test_solve_monotone_forward_ad_and_jacfwd_raise_rather_than_zero_tangents():
    """The primal-only bypass must not swallow forward-mode duals or `torch.func.jacfwd`
    (which should route to `_SolveMonotone.apply` and raise because no jvp is defined)."""
    import torch.autograd.forward_ad as fwAD

    def cube_and_df(x, c):
        return x**3 - c, 3.0 * x**2

    lo = torch.tensor(0.0, dtype=torch.float64)
    hi = torch.tensor(5.0, dtype=torch.float64)
    c = torch.tensor(8.0, dtype=torch.float64)

    with fwAD.dual_level():
        dual_c = fwAD.make_dual(c, torch.ones_like(c))
        with pytest.raises(RuntimeError, match="jvp"):
            solve_monotone(_cube_minus_c, lo, hi, dual_c, f_and_df=cube_and_df)

    with pytest.raises(RuntimeError, match="jvp"):
        torch.func.jacfwd(
            lambda c_: solve_monotone(_cube_minus_c, lo, hi, c_, f_and_df=cube_and_df)
        )(c)


def test_production_f_and_df_derivatives_match_autograd():
    """Every production `f_and_df` helper (`AirDuct` across laminar/transitional/turbulent Re,
    `FanCurve`, and `bessel_shape_parameter`) agrees with `torch.autograd.grad` of `f`."""
    from noodl.apps.street_aq.canyon import (
        _bessel_shape_residual_and_deriv,
        bessel_shape_residual,
    )
    from noodl.elements.air_duct import (
        TURBULENT_RE,
        _colebrook,
        _scaled_residual,
        _scaled_residual_and_deriv,
    )
    from noodl.elements.fan import _fan_residual, _fan_residual_and_deriv

    # 1. AirDuct across laminar (Re ~ 800), transitional (Re ~ 2900), turbulent (Re ~ 25000).
    rho = torch.full((3,), 1.2, dtype=torch.float64)
    mu = torch.full((3,), 1.81e-5, dtype=torch.float64)
    L = torch.full((3,), 10.0, dtype=torch.float64)
    D = torch.full((3,), 0.3, dtype=torch.float64)
    eps = torch.full((3,), 1.5e-4, dtype=torch.float64)
    C = torch.tensor([0.5, 0.2, 1.0], dtype=torch.float64)
    A = torch.full((3,), 0.25 * 3.141592653589793 * 0.3**2, dtype=torch.float64)
    f_3500, _ = _colebrook(torch.full((3,), TURBULENT_RE, dtype=torch.float64), eps / D)
    re_targets = torch.tensor([800.0, 2900.0, 25000.0], dtype=torch.float64)
    F_vals = re_targets * mu * A / D
    scale = torch.tensor([0.05, 0.1, 0.5], dtype=torch.float64)
    x_duct = (F_vals / scale).detach().clone().requires_grad_(True)
    target = torch.tensor([0.1, 1.0, 20.0], dtype=torch.float64)

    fx_ref = _scaled_residual(x_duct, scale, target, rho, mu, L, D, eps, C, A, f_3500)
    (df_ref,) = torch.autograd.grad(fx_ref.sum(), x_duct)
    fx_got, df_got = _scaled_residual_and_deriv(
        x_duct.detach(), scale, target, rho, mu, L, D, eps, C, A, f_3500
    )
    torch.testing.assert_close(fx_got, fx_ref.detach(), rtol=1e-13, atol=1e-14)
    torch.testing.assert_close(df_got, df_ref, rtol=1e-12, atol=1e-13)

    # 2. FanCurve cubic residual and derivative.
    q = torch.tensor([0.1, 0.45, 0.85], dtype=torch.float64, requires_grad=True)
    dp = torch.tensor([-120.0, -80.0, -15.0], dtype=torch.float64)
    coeffs = torch.tensor([200.0, -50.0, -100.0, -40.0], dtype=torch.float64)
    f_fan_ref = _fan_residual(q, dp, coeffs)
    (df_fan_ref,) = torch.autograd.grad(f_fan_ref.sum(), q)
    f_fan_got, df_fan_got = _fan_residual_and_deriv(q.detach(), dp, coeffs)
    torch.testing.assert_close(f_fan_got, f_fan_ref.detach(), rtol=1e-14, atol=1e-14)
    torch.testing.assert_close(df_fan_got, df_fan_ref, rtol=1e-14, atol=1e-14)

    # 3. Bessel shape residual and Wronskian derivative.
    c = torch.tensor([0.35, 1.1, 2.2], dtype=torch.float64, requires_grad=True)
    ratio = torch.tensor([0.005, 0.05, 0.4], dtype=torch.float64)
    f_bes_ref = bessel_shape_residual(c, ratio)
    (df_bes_ref,) = torch.autograd.grad(f_bes_ref.sum(), c)
    f_bes_got, df_bes_got = _bessel_shape_residual_and_deriv(c.detach(), ratio)
    torch.testing.assert_close(f_bes_got, f_bes_ref.detach(), rtol=1e-13, atol=1e-14)
    torch.testing.assert_close(df_bes_got, df_bes_ref, rtol=1e-10, atol=1e-11)
