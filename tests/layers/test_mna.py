"""KirchhoffLayer with flow unknowns: static real circuits."""

import pytest
import torch

import noodl.solvers.select as select_module
from noodl.elements import Conductance, ConstitutiveLaw, FixedFlow, ImplicitLaw, LawContext
from noodl.heads import EdgeHeads
from noodl.layers._step import _Step
from noodl.layers.kirchhoff import KirchhoffLayer
from noodl.solvers.implicit import TransposeOperator
from noodl.topology import Network
from noodl.withdrawals import NodeWithdrawal
from tests._circuit_laws import DrivenSource, Source

F64 = torch.float64


@pytest.fixture(autouse=True)
def _float64_default():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(F64)
    yield
    torch.set_default_dtype(previous)


class Ratio(ImplicitLaw):
    """Two-port ideal transformer: dp1 = n dp2, q2 = -n q1 (edges [primary, secondary])."""

    ports = 2

    def __init__(self, n, kind="xfmr", learnable=False):
        super().__init__(kind)
        self.n = self._param(n, learnable)

    def residual(self, dp, q, drivers, ctx):
        g = dp.unflatten(-1, (-1, 2))
        h = q.unflatten(-1, (-1, 2))
        r1 = g[..., 0] - self.n * g[..., 1]
        r2 = h[..., 1] + self.n * h[..., 0]
        return torch.stack([r1, r2], -1).flatten(-2)


class DrivenConductance(ConstitutiveLaw):
    """q = drivers["g"] dp."""

    def __init__(self, kind="r"):
        super().__init__(kind)

    def flow(self, dp, drivers=None):
        return drivers["g"] * dp


class LinearWithdrawal(NodeWithdrawal):
    """w = c phi at the given nodes."""

    def __init__(self, nodes, c):
        super().__init__(nodes)
        self.c = torch.nn.Parameter(torch.as_tensor(c, dtype=F64), requires_grad=False)

    def flow(self, phi_nodes, drivers=None):
        return self.c * phi_nodes


def _net(nodes, edges):
    net = Network(dtype=F64)
    for n in nodes:
        net.add_node(n)
    for u, v, kind in edges:
        net.add_edge(u, v, kind=kind)
    return net


def _at(net, phi, name):
    return phi[..., net.nodes.index(name)]


def _floating_source_net():
    # gnd -R1- a ==V== b -R2- gnd : a source between two NON-ground nodes
    return _net(["gnd", "a", "b"], [("gnd", "a", "r"), ("b", "gnd", "r"), ("a", "b", "source")])


def test_floating_voltage_source_matches_hand_analysis():
    net = _floating_source_net()
    layer = KirchhoffLayer(
        net,
        "e",
        [Conductance(torch.tensor([1.0, 0.5]), kind="r"), Source(torch.tensor([3.0]))],
        boundary=["gnd"],
    )
    assert not layer.dynamic and not layer.phasor
    assert layer.implicit_edges.tolist() == [2]
    phi, q = layer.solve(torch.zeros(1), differentiable=False)
    # Hand analysis (gnd = 0): q_r1 = 1*(0 - a), q_r2 = 0.5*(b - 0), a - b = 3.
    # KCL a: q_s - q_r1 = 0; KCL b: q_r2 - q_s = 0  =>  0.5 b = -a  =>  a = 1, b = -2,
    # and every edge flow is -1 (the current circulates against the edge directions).
    torch.testing.assert_close(_at(net, phi, "a"), torch.tensor(1.0), rtol=0, atol=1e-12)
    torch.testing.assert_close(_at(net, phi, "b"), torch.tensor(-2.0), rtol=0, atol=1e-12)
    torch.testing.assert_close(q, torch.tensor([-1.0, -1.0, -1.0]), rtol=0, atol=1e-12)
    torch.testing.assert_close(
        layer.power_residual(phi, q, {}), torch.tensor(0.0), atol=1e-12, rtol=0
    )


def _transformer_layer(n=2.0, learnable=False):
    # source p->gnd (10 V), transformer [p->gnd primary, s->gnd secondary], load s->gnd
    net = _net(
        ["gnd", "p", "s"],
        [("p", "gnd", "source"), ("p", "gnd", "xfmr"), ("s", "gnd", "xfmr"), ("s", "gnd", "load")],
    )
    layer = KirchhoffLayer(
        net,
        "e",
        [
            Source(torch.tensor([10.0])),
            Ratio(torch.tensor(n), learnable=learnable),
            Conductance(torch.tensor([0.25]), kind="load"),
        ],
        boundary=["gnd"],
    )
    return net, layer


def test_ideal_transformer_reflects_load():
    net, layer = _transformer_layer()
    phi, q = layer.solve(torch.zeros(1), differentiable=False)
    # v_p = 10; v_p = 2 v_s => v_s = 5; i_load = 0.25 * 5 = 1.25 (s -> gnd);
    # KCL s: q2 + i_load = 0 => q2 = -1.25; q2 = -n q1 => q1 = 0.625 (primary winding);
    # KCL p: q_source + q1 = 0 => q_source = -0.625 (the source delivers 6.25 W).
    torch.testing.assert_close(_at(net, phi, "p"), torch.tensor(10.0), rtol=0, atol=1e-12)
    torch.testing.assert_close(_at(net, phi, "s"), torch.tensor(5.0), rtol=0, atol=1e-12)
    torch.testing.assert_close(q, torch.tensor([-0.625, 0.625, -1.25, 1.25]), rtol=0, atol=1e-12)
    dp = layer.dp(phi, {})
    power_in = -(dp[0] * q[0])
    power_out = dp[3] * q[3]
    torch.testing.assert_close(power_in, torch.tensor(6.25), rtol=0, atol=1e-12)
    torch.testing.assert_close(power_out, power_in, rtol=0, atol=1e-12)
    torch.testing.assert_close(
        layer.power_residual(phi, q, {}), torch.tensor(0.0), atol=1e-12, rtol=0
    )


def test_ports_must_divide_edge_count():
    net = _net(
        ["gnd", "a", "b", "c"], [("a", "gnd", "xfmr"), ("b", "gnd", "xfmr"), ("c", "gnd", "xfmr")]
    )
    with pytest.raises(ValueError, match="multiple of its law's ports=2"):
        KirchhoffLayer(net, "e", [Ratio(torch.tensor(2.0))], boundary=["gnd"])


def test_floating_island_is_refused_naming_nodes():
    net = _net(
        ["gnd", "p", "s1", "s2"],
        [("p", "gnd", "source"), ("p", "gnd", "xfmr"), ("s1", "s2", "xfmr"), ("s1", "s2", "load")],
    )
    with pytest.raises(ValueError, match=r"'s1', 's2'"):
        KirchhoffLayer(
            net,
            "e",
            [
                Source(torch.tensor([10.0])),
                Ratio(torch.tensor(2.0)),
                Conductance(torch.tensor([0.25]), kind="load"),
            ],
            boundary=["gnd"],
        )


def test_voltage_source_loop_is_singular_and_named():
    net = _net(["gnd", "a"], [("a", "gnd", "source"), ("a", "gnd", "source"), ("a", "gnd", "r")])
    layer = KirchhoffLayer(
        net,
        "e",
        [Source(torch.tensor([1.0, 2.0])), Conductance(torch.tensor([1.0]), kind="r")],
        boundary=["gnd"],
    )
    with pytest.raises(RuntimeError, match=r"singular.*'source'"):
        layer.solve(torch.zeros(1), differentiable=False)
    with pytest.raises(RuntimeError, match=r"singular.*'source'"):
        layer.solve(torch.zeros(1), differentiable=False, method="direct")


def test_cg_refused_on_mna_layer():
    with pytest.raises(ValueError, match="cg"):
        KirchhoffLayer(
            _floating_source_net(),
            "e",
            [Conductance(torch.tensor([1.0, 0.5]), kind="r"), Source(torch.tensor([3.0]))],
            boundary=["gnd"],
            linear_solver="cg",
        )


def _driven_layer(**kwargs):
    net = _floating_source_net()
    layer = KirchhoffLayer(
        net, "e", [DrivenConductance(kind="r"), DrivenSource()], boundary=["gnd"], **kwargs
    )
    return net, layer


def test_differentiable_matches_finite_difference(monkeypatch):
    _, layer = _driven_layer()
    adjoint_ops = []
    original = select_module._sparse_direct

    def spy(op, b, where, triplet=None):
        adjoint_ops.append(type(op))
        return original(op, b, where, triplet)

    monkeypatch.setattr(select_module, "_sparse_direct", spy)

    def f(g, V, pb):
        phi, q = layer.solve(pb, {"g": g, "V": V})
        return torch.cat([phi, q], -1)

    g = torch.tensor([1.0, 0.5], requires_grad=True)
    V = torch.tensor([3.0], requires_grad=True)
    pb = torch.tensor([0.2], requires_grad=True)
    assert torch.autograd.gradcheck(f, (g, V, pb))
    # The backward solves the transposed system with the method the layer resolved.
    assert TransposeOperator in adjoint_ops


def test_learnable_parameter_gradients_match_central_differences():
    net, layer = _transformer_layer(n=2.0, learnable=True)
    ratio = layer.law_for("xfmr")[0]
    w = torch.tensor([0.3, -1.1, 0.7, 2.0, 0.4, -0.5, 1.3])

    def loss():
        phi, q = layer.solve(torch.tensor([0.1]))
        return (torch.cat([phi, q], -1) * w).sum()

    loss().backward()
    grad = float(ratio.n.grad)
    h = 1e-6
    with torch.no_grad():
        ratio.n += h
        up = float(loss())
        ratio.n -= 2 * h
        down = float(loss())
        ratio.n += h
    assert grad == pytest.approx((up - down) / (2 * h), rel=1e-7)


def test_withdrawal_parameter_gradient_matches_central_differences():
    net = _net(
        ["gnd", "a", "b", "c"],
        [("a", "gnd", "source"), ("a", "b", "r"), ("c", "gnd", "r"), ("b", "c", "f")],
    )
    source = LinearWithdrawal(torch.tensor([net.nodes.index("b")]), [0.2])
    source.c.requires_grad_(True)
    layer = KirchhoffLayer(
        net,
        "e",
        [
            Source(torch.tensor([2.0])),
            Conductance(torch.tensor([1.0, 0.5]), kind="r"),
            FixedFlow(torch.tensor([0.3]), kind="f"),
        ],
        boundary=["gnd"],
        withdrawals=[source],
    )

    def loss():
        phi, q = layer.solve(torch.zeros(1))
        return phi[net.nodes.index("b")] + 2.0 * q[0]

    loss().backward()
    grad = float(source.c.grad)
    h = 1e-6
    with torch.no_grad():
        source.c += h
        up = float(loss())
        source.c -= 2 * h
        down = float(loss())
        source.c += h
    # KCL b: b - 2 + 0.3 + c b = 0, so b = 1.7 / (1 + c) and db/dc = -1.7 / 1.2^2 at c = 0.2;
    # KCL a: q_source = b - 2, so the loss b + 2 q_source has gradient 3 db/dc.
    assert grad == pytest.approx(-1.7 / 1.2**2 * 3.0, rel=1e-12)
    assert grad == pytest.approx((up - down) / (2 * h), rel=1e-7)


def test_batched_drivers_solve_each_instance():
    net, layer = _driven_layer()
    g = torch.tensor([1.0, 0.5])
    V = torch.tensor([[1.0], [2.0], [3.0], [-4.0]])
    diagnostics = {}
    phi, q = layer.solve(
        torch.zeros(1), {"g": g, "V": V}, differentiable=False, diagnostics=diagnostics
    )
    assert phi.shape == (4, net.n)
    assert q.shape == (4, 3)
    assert diagnostics["backend"] in ("sparse_direct", "direct")
    for k in range(4):
        phi_k, q_k = layer.solve(torch.zeros(1), {"g": g, "V": V[k]}, differentiable=False)
        torch.testing.assert_close(phi[k], phi_k, rtol=0, atol=1e-12)
        torch.testing.assert_close(q[k], q_k, rtol=0, atol=1e-12)
    # V = 3 is the hand-analysed case of the first test.
    torch.testing.assert_close(_at(net, phi[2], "a"), torch.tensor(1.0), rtol=0, atol=1e-12)


class Resist(ImplicitLaw):
    """A resistor as a relation, dp - R q = 0 (flow unknown), for the implied slope 1 / R."""

    linear = True

    def __init__(self, R, kind="res"):
        super().__init__(kind)
        self.R = self._param(R, False)

    def residual(self, dp, q, drivers, ctx):
        return dp - self.R * q


def _fan_point():
    layer = _fan_layer()
    drivers = {"head": torch.tensor([5.0]), "c": torch.tensor([0.7])}
    phi, q = layer.solve(torch.zeros(1), drivers, torch.zeros(3), differentiable=False)
    return layer, drivers, phi, q


def _unknowns(layer, phi, q):
    return torch.cat([phi[..., layer.interior], q[..., layer.implicit_edges]], -1)


def test_layer_methods_on_a_layer_with_flow_unknowns():
    layer, drivers, phi, q = _fan_point()
    pb, src = torch.zeros(1), torch.zeros(3)
    phi_i = phi[..., layer.interior]
    n = len(phi_i) + len(layer.implicit_edges)

    # the residual of the unknowns [phi_I, q_F] is zero at the solve
    r = layer.residual(phi_i, pb, drivers, src, q=q)
    assert r.shape == (n,)
    torch.testing.assert_close(r, torch.zeros(n), rtol=0, atol=1e-10)

    # the jacobian is the assembled operator, and the central differences of the residual
    x = _unknowns(layer, phi, q)
    J = layer.jacobian(phi_i, pb, drivers, q=q)
    step, _ = layer._public_step(pb, None, None, None, None, None, drivers)
    torch.testing.assert_close(J, layer._operator(x, pb, drivers, step).assemble(), rtol=0, atol=0)

    def residual_of(v):
        return layer.residual(v[: len(phi_i)], pb, drivers, src, q=_q_with(layer, q, v))

    h = 1e-6
    fd = torch.stack(
        [(residual_of(x + h * e) - residual_of(x - h * e)) / (2 * h) for e in torch.eye(n)], -1
    )
    torch.testing.assert_close(J, fd, rtol=1e-6, atol=1e-6)

    # the adjoint solves J^T lambda = grad over the unknowns
    grad = torch.tensor([1.0, -0.5, 0.25])
    lam = layer.adjoint(phi_i, pb, drivers, grad, q=q)
    torch.testing.assert_close(lam, torch.linalg.solve(J.T, grad), rtol=1e-9, atol=1e-10)

    # the slopes: the orifice edges' own, the fan (an ideal source) nan
    slopes = layer.dflows(phi, drivers, q)
    assert slopes.shape == (3,) and torch.isnan(slopes[0])
    dp = layer.dp(phi, drivers)
    torch.testing.assert_close(slopes[1:], Orifice().dflow(dp[1:], drivers))

    # q is an argument of the methods that need the flows
    with pytest.raises(ValueError, match=r"kinds \['fan'\] are implicit laws.*pass q"):
        layer.flows(phi, drivers)
    for call in (
        lambda: layer.dflows(phi, drivers),
        lambda: layer.residual(phi_i, pb, drivers, src),
        lambda: layer.jacobian(phi_i, pb, drivers),
        lambda: layer.adjoint(phi_i, pb, drivers, grad),
    ):
        with pytest.raises(ValueError, match=r"kinds \['fan'\] are implicit laws.*pass q"):
            call()
    with pytest.raises(ValueError, match="every edge"):
        layer.residual(phi_i, pb, drivers, src, q=q[..., :2])
    # the adjoint's gradient has the unknowns' width and is real
    width = r"grad must have the width of the unknowns \[phi_I, q_F\], 3 \(2 interior.*1 flow"
    with pytest.raises(ValueError, match=width + r".*got 2$"):
        layer.adjoint(phi_i, pb, drivers, grad[:2], q=q)
    with pytest.raises(ValueError, match=width + r".*got 4$"):
        layer.adjoint(phi_i, pb, drivers, torch.cat([grad, grad[:1]]), q=q)
    with pytest.raises(ValueError, match=width + r".*got a complex gradient"):
        layer.adjoint(phi_i, pb, drivers, grad.to(torch.complex128), q=q)


def _central_differences(fn, x, h=1e-6):
    """The (len(fn(x)), len(x)) central-difference Jacobian of `fn` at `x`."""
    return torch.stack(
        [(fn(x + h * e) - fn(x - h * e)) / (2 * h) for e in torch.eye(len(x), dtype=x.dtype)], -1
    )


def _rlc_layer(phasor=False):
    """a-gnd source, a-b R, b-c inductance, c-gnd capacitance."""
    from tests._circuit_laws import Cap, Ind

    net = _net(
        ["gnd", "a", "b", "c"],
        [("a", "gnd", "source"), ("a", "b", "r"), ("b", "c", "ind"), ("c", "gnd", "cap")],
    )
    return KirchhoffLayer(
        net,
        "e",
        [
            Source(torch.tensor([1.0])),
            Conductance(torch.tensor([0.5]), kind="r"),
            Ind(torch.tensor([1e-3])),
            Cap(torch.tensor([1e-6])),
        ],
        boundary=["gnd"],
        phasor=phasor,
    )


@pytest.mark.parametrize("scheme", ["trapezoidal", "backward_euler"])
def test_layer_methods_on_a_step_with_flow_unknowns(scheme):
    # the step keywords enter residual, jacobian and adjoint: each dynamic relation's step
    # form reads dt, the scheme and the step-start point
    layer = _rlc_layer()
    pb = torch.zeros(1)
    history = layer.solve(pb, mode="initial", differentiable=False)
    kw = {"dt": 1e-3, "scheme": scheme, "history": history}
    phi, q = layer.solve(pb, differentiable=False, **kw)
    phi_i = phi[..., layer.interior]
    n_I = len(phi_i)

    r = layer.residual(phi_i, pb, {}, None, q=q, **kw)
    torch.testing.assert_close(r, torch.zeros_like(r), rtol=0, atol=1e-10)

    J = layer.jacobian(phi_i, pb, {}, q=q, **kw)
    fd = _central_differences(
        lambda v: layer.residual(v[:n_I], pb, {}, None, q=_q_with(layer, q, v), **kw),
        _unknowns(layer, phi, q),
    )
    torch.testing.assert_close(J, fd, rtol=1e-6, atol=1e-6)

    grad = torch.arange(1.0, J.shape[-1] + 1)
    torch.testing.assert_close(
        layer.adjoint(phi_i, pb, {}, grad, q=q, **kw),
        torch.linalg.solve(J.T, grad),
        rtol=1e-9,
        atol=1e-10,
    )


def _q_with(layer, q, x):
    """`q` with the flow unknowns' columns taken from the unknown vector `x`."""
    out = q.clone()
    out[..., layer.implicit_edges] = x[len(layer.interior) :]
    return out


def test_dflows_on_relation_edges_is_the_slope_the_relation_implies():
    # source p->gnd (10 V), resistor-as-relation p->s, conductance s->gnd, transformer-free
    net = _net(["gnd", "p", "s"], [("p", "gnd", "source"), ("p", "s", "res"), ("s", "gnd", "load")])
    layer = KirchhoffLayer(
        net,
        "e",
        [
            Source(torch.tensor([10.0])),
            Resist(torch.tensor(4.0)),
            Conductance(torch.tensor([0.25]), kind="load"),
        ],
        boundary=["gnd"],
    )
    phi, q = layer.solve(torch.zeros(1), differentiable=False)
    slopes = layer.dflows(phi, {}, q)
    assert torch.isnan(slopes[0])  # the ideal source
    torch.testing.assert_close(slopes[1:], torch.tensor([0.25, 0.25]), rtol=0, atol=1e-14)
    # a transformer's edges: a matrix slope, nan per edge
    _, xf = _transformer_layer()
    phi, q = xf.solve(torch.zeros(1), differentiable=False)
    out = xf.dflows(phi, {}, q)
    assert torch.isnan(out[:3]).all()
    torch.testing.assert_close(out[3], torch.tensor(0.25), rtol=0, atol=1e-14)


def test_layer_methods_on_a_phasor_layer():
    layer = _rlc_layer(phasor=True)
    drivers = {"e.frequency": torch.tensor(5032.92)}
    pb = torch.zeros(1)
    phi, q = layer.solve(pb, drivers, differentiable=False)
    phi_i = phi[..., layer.interior]
    n_I = len(phi_i)
    r = layer.residual(phi_i, pb, drivers, None, q=q)
    assert r.is_complex()
    torch.testing.assert_close(r.abs(), torch.zeros(r.shape), rtol=0, atol=1e-10)
    n = 2 * r.shape[-1]
    J = layer.jacobian(phi_i, pb, drivers, q=q)
    assert J.shape == (n, n)

    # J is the Jacobian of the real view of the residual over the real view of the unknowns
    # [Re/Im phi_I, Re/Im q_F] (consecutive (Re, Im) pairs)
    def real_residual(v):
        z = torch.view_as_complex(v.reshape(-1, 2).contiguous())
        r = layer.residual(z[:n_I], pb, drivers, None, q=_q_with(layer, q, z))
        return torch.view_as_real(r).flatten()

    x = torch.view_as_real(_unknowns(layer, phi, q)).flatten()
    torch.testing.assert_close(J, _central_differences(real_residual, x), rtol=1e-6, atol=1e-6)

    grad = torch.arange(1.0, n + 1)
    torch.testing.assert_close(
        layer.adjoint(phi_i, pb, drivers, grad, q=q),
        torch.linalg.solve(J.T, grad),
        rtol=1e-8,
        atol=1e-8,
    )
    with pytest.raises(ValueError, match=r"each a \(Re, Im\) pair.*got a complex gradient"):
        layer.adjoint(phi_i, pb, drivers, grad.to(torch.complex128)[: n // 2], q=q)
    with pytest.raises(TypeError, match="phasor layer"):
        layer.dflows(phi, drivers, q)


def test_fixed_flow_and_withdrawal_still_work_in_mna():
    # gnd ==2V== a -r(1)- b -f(0.3)- c -r(0.5)- gnd ; withdrawal 0.2 phi at b and c
    net = _net(
        ["gnd", "a", "b", "c"],
        [("a", "gnd", "source"), ("a", "b", "r"), ("c", "gnd", "r"), ("b", "c", "f")],
    )
    nodes = torch.tensor([net.nodes.index("b"), net.nodes.index("c")])
    layer = KirchhoffLayer(
        net,
        "e",
        [
            Source(torch.tensor([2.0])),
            Conductance(torch.tensor([1.0, 0.5]), kind="r"),
            FixedFlow(torch.tensor([0.3]), kind="f"),
        ],
        boundary=["gnd"],
        withdrawals=[LinearWithdrawal(nodes, [0.2, 0.2])],
    )
    sources = torch.tensor([0.0, 0.0, 0.1, 0.0])
    phi, q = layer.solve(torch.zeros(1), {}, sources, differentiable=False)
    withdrawal = torch.zeros(net.n)
    withdrawal[nodes] = 0.2 * phi[nodes]
    torch.testing.assert_close(
        layer.net_outflow(q)[..., layer.interior],
        (sources - withdrawal)[layer.interior],
        rtol=0,
        atol=1e-12,
    )
    # Hand values: a = 2; KCL b: the inflow a - b equals 0.3 (f) + 0.2 b - 0.1 (source),
    # so b = 1.8 / 1.2 = 1.5; KCL c: 0.5 c + 0.2 c = 0.3 (f inflow), so c = 3/7.
    torch.testing.assert_close(_at(net, phi, "a"), torch.tensor(2.0), rtol=0, atol=1e-12)
    torch.testing.assert_close(_at(net, phi, "b"), torch.tensor(1.5), rtol=0, atol=1e-12)
    torch.testing.assert_close(_at(net, phi, "c"), torch.tensor(3 / 7), rtol=0, atol=1e-12)


# ------------------------------------------------------------------ Jacobian check
class Cubic(ConstitutiveLaw):
    """q = g dp + c dp^3, per edge."""

    def __init__(self, g, c, kind):
        super().__init__(kind)
        self.g = self._param(g, False)
        self.c = self._param(c, False)

    def flow(self, dp, drivers=None):
        return self.g * dp + self.c * dp**3


class CoupledPair(ConstitutiveLaw):
    """A two-port potential law: q1 = a dp1 + b dp2^2, q2 = b dp1 dp2 + a dp2."""

    ports = 2

    def __init__(self, a, b, kind):
        super().__init__(kind)
        self.a = self._param(a, False)
        self.b = self._param(b, False)

    def flow(self, dp, drivers=None):
        g = dp.unflatten(-1, (-1, 2))
        q1 = self.a * g[..., 0] + self.b * g[..., 1] ** 2
        q2 = self.b * g[..., 0] * g[..., 1] + self.a * g[..., 1]
        return torch.stack([q1, q2], -1).flatten(-2)


class FlowControlled(ImplicitLaw):
    """dp = R q + k q^3 (a flow-controlled nonlinear resistance)."""

    def __init__(self, R, k, kind):
        super().__init__(kind)
        self.R = self._param(R, False)
        self.k = self._param(k, False)

    def residual(self, dp, q, drivers, ctx):
        return dp - self.R * q - self.k * q**3


class CubicWithdrawal(NodeWithdrawal):
    def __init__(self, nodes, c):
        super().__init__(nodes)
        self.c = torch.nn.Parameter(torch.as_tensor(c, dtype=F64), requires_grad=False)

    def flow(self, phi_nodes, drivers=None):
        return self.c * phi_nodes + 0.1 * phi_nodes**3


def _mixed_layer():
    net = _net(
        ["g", "n1", "n2", "n3", "n4", "n5"],
        [
            ("g", "n1", "r"),
            ("n1", "n2", "r"),
            ("n3", "g", "r"),
            ("n4", "n5", "r"),
            ("n5", "g", "r"),
            ("n2", "n3", "m"),
            ("n4", "g", "m"),
            ("n1", "n4", "d"),
            ("n2", "g", "x"),
            ("n5", "n3", "x"),
            ("n3", "n4", "f"),
        ],
    )
    nodes = torch.tensor([net.nodes.index("n2"), net.nodes.index("n5")])
    layer = KirchhoffLayer(
        net,
        "e",
        [
            Cubic(torch.tensor([1.0, 0.7, 1.3, 0.4, 2.0]), torch.tensor(0.2), kind="r"),
            CoupledPair(torch.tensor(0.9), torch.tensor(0.3), kind="m"),
            FlowControlled(torch.tensor([2.0]), torch.tensor([0.5]), kind="d"),
            Ratio(torch.tensor(1.7), kind="x"),
            FixedFlow(torch.tensor([0.25]), kind="f"),
        ],
        boundary=["g"],
        withdrawals=[CubicWithdrawal(nodes, [0.3, 0.6])],
    )
    return net, layer


def test_assembled_jacobian_matches_autograd_jacobian_of_the_residual():
    net, layer = _mixed_layer()
    u = layer._unknowns
    assert u.n_I == 5 and u.n_F == 3 and u.n == 8
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(u.n, generator=gen, dtype=F64)
    pb = torch.tensor([0.4])
    sources = torch.randn(net.n, generator=gen, dtype=F64)
    step = _Step(LawContext(mode="dc"), None)
    call = layer._owner_call

    def residual(z):
        return layer._residual(z, pb, {}, sources, step, call)[0]

    expected = torch.autograd.functional.jacobian(residual, x)
    op = layer._operator(x, pb, {}, step)
    torch.testing.assert_close(op.assemble(), expected, rtol=1e-13, atol=1e-13)
    # rmatvec is the transpose action
    v = torch.randn(u.n, generator=gen, dtype=F64)
    torch.testing.assert_close(op.rmatvec(v), expected.T @ v, rtol=1e-13, atol=1e-13)


def test_mixed_nonlinear_network_converges_with_zero_residual():
    net, layer = _mixed_layer()
    pb = torch.tensor([0.4])
    sources = torch.tensor([0.0, 0.1, -0.2, 0.05, 0.0, 0.3])
    for method in ("sparse_direct", "direct", "gmres"):
        diagnostics = {}
        phi, q = layer.solve(
            pb,
            {},
            sources,
            differentiable=False,
            method=method,
            diagnostics=diagnostics,
            atol=1e-13,
            rtol=0,
        )
        assert bool(diagnostics["converged"])
        x = torch.cat([phi[layer.interior], q[layer.implicit_edges]])
        r, _, _ = layer._residual(
            x, pb, {}, sources, _Step(LawContext(mode="dc"), None), layer._owner_call
        )
        assert float(r.abs().max()) < 1e-12
        # Tellegen with the withdrawals included: power_residual vanishes at convergence.
        ns = layer.withdrawals[0]
        assert float((ns.flow(phi[ns.nodes]) * phi[ns.nodes]).abs().sum()) > 1e-3
        torch.testing.assert_close(
            layer.power_residual(phi, q, {}, sources), torch.tensor(0.0), rtol=0, atol=1e-12
        )


def _counting_residuals(monkeypatch, layer):
    """Count every evaluation of the layer's flows and relation residuals (each residual,
    and each recomputation of the solved flows, evaluates them once)."""
    count = {"n": 0}
    original = layer._flows_and_residuals

    def counted(*args, **kwargs):
        count["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(layer, "_flows_and_residuals", counted)
    return count


@pytest.mark.parametrize("grad_mode", [True, False])
def test_a_differentiable_solve_nothing_reaches_evaluates_no_residual_outside_newton(
    monkeypatch, grad_mode
):
    """With no gradient wanted, the differentiable solve with flow unknowns evaluates exactly
    the residuals the primal solve does (the starting guess's probe and Newton's own): the
    threading is checked on Newton's residuals, not at the start and the root again, and
    the root's potentials and flows are Newton's last residual's, not recomputed."""
    _, layer = _mixed_layer()
    pb = torch.tensor([0.4])
    sources = torch.tensor([0.0, 0.1, -0.2, 0.05, 0.0, 0.3])
    count = _counting_residuals(monkeypatch, layer)
    diagnostics = {}
    phi_p, q_p = layer.solve(
        pb, {}, sources, differentiable=False, diagnostics=diagnostics, atol=1e-13, rtol=0
    )
    primal = count["n"]
    assert primal > diagnostics["newton_iterations"]
    count["n"] = 0
    with torch.set_grad_enabled(grad_mode):
        phi, q = layer.solve(pb, {}, sources, diagnostics=diagnostics, atol=1e-13, rtol=0)
    assert count["n"] == primal
    assert not phi.requires_grad and not q.requires_grad
    assert torch.equal(phi, phi_p) and torch.equal(q, q_p)


def test_a_differentiable_solve_with_a_gradient_recomputes_the_flows_with_their_graph(monkeypatch):
    _, layer = _mixed_layer()
    pb = torch.tensor([0.4])
    sources = torch.tensor([0.0, 0.1, -0.2, 0.05, 0.0, 0.3], requires_grad=True)
    count = _counting_residuals(monkeypatch, layer)
    layer.solve(pb, {}, sources.detach(), atol=1e-13, rtol=0)
    unreached = count["n"]
    count["n"] = 0
    phi, q = layer.solve(pb, {}, sources, atol=1e-13, rtol=0)
    assert count["n"] == unreached + 1
    assert phi.requires_grad and q.requires_grad


def test_warm_start_is_used():
    _, layer = _transformer_layer()
    phi, q = layer.solve(torch.zeros(1), differentiable=False)
    diagnostics = {}
    phi2, q2 = layer.solve(
        torch.zeros(1),
        differentiable=False,
        diagnostics=diagnostics,
        phi0=phi[layer.interior],
        q0=q[layer.implicit_edges],
    )
    assert diagnostics["newton_iterations"] == 0
    torch.testing.assert_close(phi2, phi, rtol=0, atol=1e-12)
    torch.testing.assert_close(q2, q, rtol=0, atol=1e-12)


def test_on_failure_return_requires_diagnostics():
    _, layer = _transformer_layer()
    with pytest.raises(ValueError, match="diagnostics"):
        layer.solve(torch.zeros(1), differentiable=False, on_failure="return")


def test_dynamic_kind_may_not_carry_a_head():
    class Store(Source):
        dynamic = True

    class Push:
        kind = "source"

        def __call__(self, drivers):
            return torch.tensor([1.0])

    net = _floating_source_net()
    layer = KirchhoffLayer(
        net,
        "e",
        [Conductance(torch.tensor([1.0, 0.5]), kind="r"), Store(torch.tensor([3.0]))],
        boundary=["gnd"],
    )
    with pytest.raises(ValueError, match="dynamic law, which may not carry a head"):
        EdgeHeads(layer, [Push()])


def test_auto_factorises_sparse_whenever_scipy_is_importable(monkeypatch):
    import noodl.layers._flow_unknowns as flow_unknowns_module

    _, layer = _driven_layer()
    method = flow_unknowns_module.linear_method
    monkeypatch.setattr(flow_unknowns_module, "scipy_importable", lambda: True)
    assert method(layer) == "sparse_direct"
    assert method(layer, "direct") == "direct"
    monkeypatch.setattr(flow_unknowns_module, "scipy_importable", lambda: False)
    assert method(layer) == "direct"
    assert method(layer, "sparse_direct") == "sparse_direct"


def test_auto_runs_sparse_lu_on_a_batch_above_32():
    _, layer = _driven_layer()
    g = torch.tensor([1.0, 0.5]).expand(40, 2)
    diagnostics = {}
    phi, _ = layer.solve(
        torch.zeros(40, 1),
        {"g": g, "V": torch.tensor([3.0])},
        diagnostics=diagnostics,
        differentiable=False,
    )
    assert diagnostics["method"] == "auto" and diagnostics["backend"] == "sparse_direct"
    reference, _ = layer.solve(
        torch.zeros(1), {"g": g[0], "V": torch.tensor([3.0])}, differentiable=False
    )
    torch.testing.assert_close(phi, reference.expand(40, -1), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"mode": "phasor"}, "mode='phasor'.*phasor=True"),
        ({"history": (torch.zeros(3), torch.zeros(2))}, "history"),
        ({"dt": 0.1}, "dt"),
    ],
)
def test_classic_layer_refuses_step_and_phasor_keywords(kwargs, match):
    net = _net(["gnd", "a", "b"], [("gnd", "a", "r"), ("a", "b", "r")])
    layer = KirchhoffLayer(
        net, "e", [Conductance(torch.tensor([1.0, 2.0]), kind="r")], boundary=["gnd", "b"]
    )
    assert layer.implicit_edges.numel() == 0
    with pytest.raises(ValueError, match=rf"KirchhoffLayer 'e'.*{match}"):
        layer.solve(torch.tensor([1.0, 0.0]), **kwargs)


def test_classic_layer_still_accepts_the_steady_keywords():
    net = _net(["gnd", "a", "b"], [("gnd", "a", "r"), ("a", "b", "r")])
    layer = KirchhoffLayer(
        net, "e", [Conductance(torch.tensor([1.0, 2.0]), kind="r")], boundary=["gnd", "b"]
    )
    pb = torch.tensor([1.0, 0.0])
    phi, q = layer.solve(pb)
    for kwargs in (
        {"mode": "dc"},
        {"mode": "initial"},
        {"t": 3.0},
        {"q0": torch.zeros(0)},
        {"scheme": "backward_euler"},
    ):
        phi_k, q_k = layer.solve(pb, **kwargs)
        torch.testing.assert_close(phi_k, phi, rtol=0, atol=0)
        torch.testing.assert_close(q_k, q, rtol=0, atol=0)


_MIXED_SOURCES = (0.0, 0.1, -0.2, 0.05, 0.0, 0.3)


@pytest.mark.parametrize("differentiable", [False, True])
def test_return_primal_hands_back_the_last_iterate_where_nothing_is_differentiated(differentiable):
    _, layer = _mixed_layer()
    diagnostics = {}
    with torch.no_grad():
        phi, q = layer.solve(
            torch.tensor([0.4]),
            {},
            torch.tensor(_MIXED_SOURCES),
            differentiable=differentiable,
            diagnostics=diagnostics,
            max_iter=1,
            atol=1e-13,
            rtol=0,
            on_failure="return_primal",
        )
    assert not bool(diagnostics["converged"])
    assert bool(torch.isfinite(phi).all()) and bool(torch.isfinite(q).all())


def test_return_primal_still_raises_where_the_solve_is_differentiated():
    _, layer = _mixed_layer()
    sources = torch.tensor(_MIXED_SOURCES, requires_grad=True)
    with pytest.raises(RuntimeError, match="converge"):
        layer.solve(
            torch.tensor([0.4]),
            {},
            sources,
            diagnostics={},
            max_iter=1,
            atol=1e-13,
            rtol=0,
            on_failure="return_primal",
        )


def test_newton_defaults_reach_an_mna_solve():
    _, layer = _mixed_layer()
    layer.newton_defaults = {"max_iter": 1, "on_failure": "return"}
    diagnostics = {}
    layer.solve(
        torch.tensor([0.4]),
        {},
        torch.tensor(_MIXED_SOURCES),
        differentiable=False,
        diagnostics=diagnostics,
        atol=1e-13,
        rtol=0,
    )
    assert diagnostics["newton_iterations"] == 1
    assert not bool(diagnostics["converged"])


def test_return_primal_requires_diagnostics_on_an_mna_solve():
    _, layer = _mixed_layer()
    sources = torch.tensor(_MIXED_SOURCES, requires_grad=True)
    with pytest.raises(ValueError, match="diagnostics="):
        layer.solve(torch.tensor([0.4]), {}, sources, on_failure="return_primal")


def test_convex_line_search_refused_on_mna_layer_by_keyword():
    _, layer = _transformer_layer()
    with pytest.raises(ValueError, match=r"'e'.*line_search='convex'.*gradient of a convex"):
        layer.solve(torch.zeros(1), differentiable=False, line_search="convex")


def test_convex_line_search_refused_on_mna_layer_by_newton_defaults():
    net = _floating_source_net()
    layer = KirchhoffLayer(
        net,
        "e",
        [DrivenConductance(kind="r"), DrivenSource()],
        boundary=["gnd"],
        newton_defaults={"line_search": "convex"},
    )
    with pytest.raises(ValueError, match=r"'e'.*line_search='convex'.*gradient of a convex"):
        layer.solve(
            torch.zeros(1),
            {"g": torch.tensor([1.0, 0.5]), "V": torch.tensor([3.0])},
            differentiable=False,
        )


def test_classic_layer_refuses_unknown_mode():
    net = _net(["gnd", "a"], [("gnd", "a", "r")])
    layer = KirchhoffLayer(net, "e", [Conductance(torch.tensor([1.0]), kind="r")], boundary=["gnd"])
    with pytest.raises(ValueError, match=r"'e': mode='bogus'; expected 'dc', 'initial' or None"):
        layer.solve(torch.zeros(1), {}, torch.zeros(2), differentiable=False, mode="bogus")


# ------------------------------------------------------------- flows() with flow unknowns
class Head(ImplicitLaw):
    """A fan with a prescribed rise: dp + head = 0, the flow not in the residual at all."""

    linear = True

    def __init__(self, kind="fan"):
        super().__init__(kind)

    def residual(self, dp, q, drivers, ctx):
        return dp + drivers["head"]


class Orifice(ConstitutiveLaw):
    """q = c sign(dp) sqrt(|dp|) (smoothed at zero), c from the drivers."""

    def __init__(self, kind="ori"):
        super().__init__(kind)

    def flow(self, dp, drivers=None):
        return drivers["c"] * dp / torch.sqrt(dp * dp + 1e-6) ** 0.5

    def dflow(self, dp, drivers=None):
        return torch.autograd.functional.jacobian(
            lambda d: self.flow(d, drivers).sum(), dp, create_graph=True
        )


def _fan_layer():
    # gnd =fan=> a -ori-> b -ori-> gnd: the fan's flow is fixed by the orifice chain.
    net = _net(["gnd", "a", "b"], [("gnd", "a", "fan"), ("a", "b", "ori"), ("b", "gnd", "ori")])
    return KirchhoffLayer(net, "air", [Head(), Orifice()], boundary=["gnd"])


def test_flows_of_mna_layer_return_the_solved_q_and_need_q():
    layer = _fan_layer()
    assert layer.implicit_edges.numel() > 0
    drivers = {"head": torch.tensor([5.0]), "c": torch.tensor([0.7])}
    phi, q = layer.solve(torch.zeros(1), drivers, torch.zeros(3), differentiable=False)
    torch.testing.assert_close(layer.flows(phi, drivers, q), q, rtol=1e-10, atol=1e-12)
    with pytest.raises(ValueError, match="are implicit laws"):
        layer.flows(phi, drivers)
    with pytest.raises(ValueError, match="every edge"):
        layer.flows(phi, drivers, q[..., :2])


def test_flows_of_mna_layer_are_the_potential_laws_at_phi_and_q_on_implicit_edges():
    layer = _fan_layer()
    drivers = {"head": torch.tensor(5.0), "c": torch.tensor(0.7)}
    _, q = layer.solve(torch.zeros(1), drivers, torch.zeros(3), differentiable=False)
    phi = torch.tensor([0.0, 3.0, 1.0])  # not the solution: a storing zone's state
    out = layer.flows(phi, drivers, q)
    ori = Orifice()
    assert out[..., 0] == q[..., 0]
    torch.testing.assert_close(out[..., 1], ori.flow(phi[1] - phi[2], drivers))
    torch.testing.assert_close(out[..., 2], ori.flow(phi[2] - phi[0], drivers))


def test_flows_of_mna_layer_gradients_match_central_differences():
    layer = _fan_layer()
    _, q = layer.solve(
        torch.zeros(1),
        {"head": torch.tensor(5.0), "c": torch.tensor(0.7)},
        torch.zeros(3),
        differentiable=False,
    )
    w = torch.tensor([0.3, -1.1, 0.8])

    def f(phi, c, qq):
        return (layer.flows(phi, {"head": torch.tensor(5.0), "c": c}, qq) * w).sum()

    phi = torch.tensor([0.0, 3.0, 1.0], requires_grad=True)
    c = torch.tensor(0.7, requires_grad=True)
    qq = q.detach().clone().requires_grad_(True)
    g = torch.autograd.grad(f(phi, c, qq), (phi, c, qq))
    h = 1e-6
    for i in (1, 2):
        e = torch.zeros(3)
        e[i] = h
        fd = (f(phi.detach() + e, c.detach(), q) - f(phi.detach() - e, c.detach(), q)) / (2 * h)
        torch.testing.assert_close(g[0][i], fd, rtol=1e-6, atol=1e-8)
    fd_c = (f(phi.detach(), c.detach() + h, q) - f(phi.detach(), c.detach() - h, q)) / (2 * h)
    torch.testing.assert_close(g[1], fd_c, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(g[2][..., 0], w[0])  # the implicit edge passes q
    assert torch.all(g[2][..., 1:] == 0)


def test_the_layer_assembles_its_flow_unknowns_itself():
    """The flow unknowns' layout is `FlowUnknowns` (`None` on the fast path) and their
    residual and Jacobian are the layer's own: the former `noodl.layers._mna` and
    `noodl.operators.mna` are gone, and so is the `mna` attribute (the path follows from the
    laws), and no `mna` name is left on the layer."""
    import importlib

    from noodl.layers._flow_unknowns import FlowUnknowns

    for module in ("noodl.layers._mna", "noodl.operators.mna"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(module)
    layer = _fan_layer()
    assert isinstance(layer._unknowns, FlowUnknowns)
    assert [name for name in vars(layer) if "mna" in name.lower()] == []
    assert [name for name in dir(KirchhoffLayer) if "mna" in name.lower()] == []
    net = _net(["gnd", "a"], [("a", "gnd", "r")])
    fast = KirchhoffLayer(net, "e", [Conductance(torch.tensor([1.0]), kind="r")], boundary=["gnd"])
    assert fast._unknowns is None and fast.implicit_edges.numel() == 0
