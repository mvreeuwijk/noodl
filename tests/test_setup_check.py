"""`Model.check`: configuration, missing inputs, typos, custom closure keys, orderings."""

from __future__ import annotations

import pytest
import torch

from benchmarks.natural_ventilation import build as build_ventilation
from noodl.apps.building_physics import initial_drivers, initial_state
from noodl.model import Model

F64 = torch.float64


def _setup():
    net, model, _, _ = build_ventilation("pingpong")
    th = model.refs.thermal
    drivers = initial_drivers(
        model, values={th.x_boundary: {"ambient": 285.0}, th.sources: {"A": 1000.0}}
    )
    return net, model, initial_state(model), drivers


def _codes(report):
    return {(i.code, i.key) for i in report.issues}


def test_a_complete_setup_is_clean_with_and_without_the_probe():
    _, model, state, drivers = _setup()
    assert model.check(state, drivers).ok
    report = model.check(state, drivers, dt=600.0, probe=True)
    assert report.ok and not report.warnings, str(report)
    assert {"rho", "rho_amb"} <= report.closure_outputs
    assert "thermal.sources" in report.driver_reads


def test_the_probe_leaves_the_inputs_untouched():
    _, model, state, drivers = _setup()
    before = {k: v.clone() for k, v in {**state, **drivers}.items()}
    model.check(state, drivers, dt=600.0, probe=True)
    for k, v in {**state, **drivers}.items():
        assert torch.equal(v, before[k])


def test_a_misspelt_optional_source_is_reported_not_silently_dropped():
    _, model, state, drivers = _setup()
    drivers["thermal.source"] = drivers.pop("thermal.sources")
    report = model.check(state, drivers)
    (issue,) = [i for i in report.issues if i.key == "thermal.source"]
    assert issue.code == "unknown-layer-key" and "did you mean 'thermal.sources'" in issue.message
    with pytest.raises(ValueError, match="thermal.source"):
        report.raise_for_errors(strict=True)


def test_a_misspelt_layer_prefix_is_reported():
    _, model, state, drivers = _setup()
    drivers["therml.sources"] = drivers.pop("thermal.sources")
    report = model.check(state, drivers)
    assert ("unknown-layer-prefix", "therml.sources") in _codes(report)


def test_custom_closure_keys_are_accepted_and_unread_ones_flagged_by_the_probe():
    net, base, _, _ = build_ventilation("pingpong")

    class Gain:
        """A custom closure: reads its own driver 'gain_W' and writes the thermal sources."""

        def __call__(self, state, drivers):
            s = torch.zeros(net.n, dtype=F64)
            s[net.node_index("A")] = drivers["gain_W"]
            return {"thermal.sources": s}

    model = Model(net, base.layers, closures=[*base.closures, Gain()])
    state = initial_state(model)
    drivers = initial_drivers(model, values={"thermal.x_boundary": {"ambient": 285.0}})
    drivers["gain_W"] = torch.tensor(800.0, dtype=F64)
    drivers["note"] = torch.tensor(1.0, dtype=F64)
    static = model.check(state, drivers)
    assert static.ok and not static.warnings, str(static)  # custom keys are not rejected
    probed = model.check(state, drivers, dt=600.0, probe=True)
    assert probed.ok
    assert ("unused-key", "note") in _codes(probed)
    assert ("unused-key", "gain_W") not in _codes(probed)
    assert "thermal.sources" in probed.closure_outputs


def test_closures_sharing_a_repr_are_told_apart_by_identity():
    """The probe records each closure's returns by identity, not by `repr`: two closures
    with the same `repr` but different outputs, each declaring exactly what it returns,
    raise no `declared-vs-probed`; and an overwrite between them names their positions."""
    net, base, _, _ = build_ventilation("pingpong")

    class Note:
        def __init__(self, key, value):
            self.outputs = (key,)
            self.key, self.value = key, value

        def __repr__(self):
            return "Note()"

        def __call__(self, state, drivers):
            return {self.key: torch.tensor(self.value, dtype=F64)}

    first, second = Note("note_a", 1.0), Note("note_b", 2.0)
    model = Model(net, base.layers, closures=[*base.closures, first, second])
    state = initial_state(model)
    drivers = initial_drivers(model, values={"thermal.x_boundary": {"ambient": 285.0}})
    probed = model.check(state, drivers, dt=600.0, probe=True)
    assert not [i for i in probed.issues if i.code == "declared-vs-probed"], str(probed)
    assert {"note_a", "note_b"} <= probed.closure_outputs

    n = len(base.closures)
    clash = Model(
        net, base.layers, closures=[*base.closures, Note("note_a", 1.0), Note("note_a", 2.0)]
    )
    (issue,) = [i for i in clash.check(state, drivers).issues if i.code == "overwritten-output"]
    assert f"Note() (closure #{n + 1})" in issue.message
    assert f"Note() (closure #{n})" in issue.message


def test_a_missing_required_input_and_a_failing_probe_are_errors():
    _, model, state, drivers = _setup()
    del drivers["thermal.x_boundary"]
    report = model.check(state, drivers)
    assert ("missing-input", "thermal.x_boundary") in _codes(report)
    assert not report.ok
    probed = model.check(state, drivers, dt=600.0, probe=True)
    assert any(i.code == "probe-failed" for i in probed.errors)


def test_a_missing_transport_state_is_an_error_unless_steady():
    _, model, state, drivers = _setup()
    assert ("missing-input", "thermal.x") in _codes(model.check({}, drivers))
    assert model.check({}, drivers, steady=True).ok


def test_wrong_shapes_and_batches_are_reported():
    net, model, state, drivers = _setup()
    drivers["thermal.sources"] = torch.zeros(net.n - 1, dtype=F64)
    assert ("shape", "thermal.sources") in _codes(model.check(state, drivers))
    _, model, state, drivers = _setup()
    drivers["thermal.sources"] = drivers["thermal.sources"].expand(3, -1)
    drivers["thermal.x_boundary"] = drivers["thermal.x_boundary"].expand(2, -1)
    assert any(i.code == "batch-shape" for i in model.check(state, drivers).errors)


def test_a_source_on_a_boundary_node_of_a_kirchhoff_layer_is_an_error():
    """`KirchhoffLayer` drops boundary rows of `sources` without a word; the check
    names them."""
    net, model, state, drivers = _setup()
    s = torch.zeros(net.n, dtype=F64)
    s[net.node_index("ambient")] = 0.1
    drivers["air.sources"] = s
    assert ("value-on-fixed-node", "air.sources") in _codes(model.check(state, drivers))


def test_a_state_key_given_as_a_driver_is_an_error():
    _, model, state, drivers = _setup()
    drivers["thermal.x"] = state["thermal.x"]
    assert ("wrong-dictionary", "thermal.x") in _codes(model.check(state, drivers))


def test_an_edge_kind_no_layer_uses_is_reported_with_a_suggestion():
    net, model, state, drivers = _setup()
    net.add_edge("A", "ambient", kind="airpth", z_path=1.0, Cd=0.6, area=0.01)
    report = model.check(state, drivers)
    (issue,) = [i for i in report.issues if i.code == "unused-edge-kind"]
    assert "'airpth'" in issue.message and "'airpath'" in issue.message


def test_the_report_prints_a_table_of_every_known_key():
    _, model, state, drivers = _setup()
    text = str(model.check(state, drivers))
    for key in ("air.phi_boundary", "thermal.x", "thermal.sources", "boundary order"):
        assert key in text


# ---------------------------------------------------------- second review regressions
def test_a_known_input_that_is_not_a_tensor_is_an_error():
    _, model, state, drivers = _setup()
    drivers["air.phi_boundary"] = [0.0]
    report = model.check(state, drivers)
    assert ("type", "air.phi_boundary") in _codes(report) and not report.ok


def test_a_closure_output_of_the_wrong_shape_is_an_error_naming_the_closure():
    net, base, _, _ = build_ventilation("pingpong")

    class BadSources:
        def __call__(self, state, drivers):
            return {"thermal.sources": torch.zeros(99, dtype=F64)}

    model = Model(net, base.layers, closures=[*base.closures, BadSources()])
    state = initial_state(model)
    drivers = initial_drivers(model, values={"thermal.x_boundary": {"ambient": 285.0}})
    report = model.check(state, drivers)
    (issue,) = [i for i in report.errors if i.key == "thermal.sources"]
    assert issue.code == "shape" and "written by BadSources" in issue.message
    with pytest.raises(ValueError):
        model.step(state, drivers, 600.0)


def test_a_closure_output_on_a_boundary_node_is_an_error():
    net, base, _, _ = build_ventilation("pingpong")

    class AmbientSource:
        def __call__(self, state, drivers):
            s = torch.zeros(net.n, dtype=F64)
            s[net.node_index("ambient")] = 1.0
            return {"thermal.sources": s}

    model = Model(net, base.layers, closures=[*base.closures, AmbientSource()])
    drivers = initial_drivers(model, values={"thermal.x_boundary": {"ambient": 285.0}})
    report = model.check(initial_state(model), drivers)
    assert ("value-on-fixed-node", "thermal.sources") in _codes(report)


def test_the_unused_edge_kind_report_counts_edges():
    net, model, state, drivers = _setup()
    for _ in range(3):
        net.add_edge("A", "ambient", kind="airpth", z_path=1.0, Cd=0.6, area=0.01)
    (issue,) = [i for i in model.check(state, drivers).issues if i.code == "unused-edge-kind"]
    assert "has 3 edge(s)" in issue.message


def test_a_temperature_that_looks_like_celsius_is_a_warning():
    _, model, state, drivers = _setup()
    th = model.refs.thermal
    cold = {**drivers, th.x_boundary: th.x_boundary.build({"ambient": 10.0})}
    report = model.check(state, cold)
    assert report.ok
    (issue,) = [i for i in report.issues if i.code == "value-range"]
    assert issue.key == "thermal.x_boundary" and "kelvin" in issue.message
    assert not [i for i in model.check(state, drivers).issues if i.code == "value-range"]


def test_closure_carrying_sources_in_state_keys_validates_both_state_and_driver():
    """C5: `check_setup` still validates `"thermal.sources"` as a driver and accepts it in
    `state` when a closure carries it in `state_keys`, while requiring it in `state`."""
    net, base, state, drivers = _setup()

    class CarriesSources:
        state_keys = ("thermal.sources",)
        integrates = False

        def __call__(self, st, drv):
            return {"thermal.sources": drv.get("thermal.sources", torch.zeros(net.n, dtype=F64))}

    model = Model(net, base.layers, closures=[*base.closures, CarriesSources()])
    # Missing from state -> missing-state error
    missing = model.check(state, drivers)
    assert ("missing-state", "thermal.sources") in _codes(missing)

    # Present in both state and drivers -> clean (no wrong-dictionary)
    state_with_src = {**state, "thermal.sources": torch.zeros(net.n, dtype=F64)}
    clean = model.check(state_with_src, drivers)
    assert clean.ok, str(clean)

    # Bad driver shape on thermal.sources is STILL caught (driver Field was not clobbered)
    bad_drv = {**drivers, "thermal.sources": torch.zeros(net.n - 1, dtype=F64)}
    assert ("shape", "thermal.sources") in _codes(model.check(state_with_src, bad_drv))


def test_caller_supplied_capacity_driver_requires_state_capacity():
    _, model, state, drivers = _setup()
    cap = model.transport["thermal"].capacity.clone()
    drv_with_cap = {**drivers, "thermal.capacity": cap}
    report = model.check(state, drv_with_cap)
    assert ("missing-state", "thermal.capacity") in _codes(report)
    assert model.check({**state, "thermal.capacity": cap}, drv_with_cap).ok


def test_conduction_only_layer_q_driver_gives_clear_message():
    from noodl.layers.transport import TransportLayer
    from noodl.topology import Network

    net = Network(dtype=F64)
    net.add_node("ambient")
    net.add_node("wall")
    net.add_edge("ambient", "wall", kind="cond")
    heat = TransportLayer(
        net,
        "heat",
        capacity=torch.tensor([10.0], dtype=F64),
        flow_kind=(),
        boundary=["ambient"],
        conduction_kind="cond",
        conductance=torch.tensor([1.0], dtype=F64),
    )
    model = Model(net, {"heat": heat})
    report = model.check(
        {"heat.x": torch.tensor([290.0], dtype=F64)},
        {"heat.x_boundary": torch.tensor([280.0], dtype=F64), "heat.q": torch.zeros(1, dtype=F64)},
    )
    (issue,) = [i for i in report.errors if i.key == "heat.q"]
    assert "conduction-only" in issue.message
    assert "None" not in issue.message


def test_direct_check_setup_catches_attributes_changed():
    from noodl.validation import check_setup

    net, model, state, drivers = _setup()
    net.graph.nodes["A"]["volume"] = 999.0
    report = check_setup(model, state, drivers)
    assert any(i.code == "attributes-changed" for i in report.errors)


def test_unknown_layer_key_levels_on_closure_outputs_and_drivers():
    """Closure-declared outputs under a layer prefix:
    - skipped when the key is in `known` (e.g. a closure-carried state key or declared input);
    - `warning` when it is a near-miss of a layer driver key;
    - `info` when it has no close match (e.g. a reporting key owned by the closure).
    Caller-supplied `drivers` keys under a layer prefix stay `warning` even without a close match.
    """
    net, base, state, drivers = _setup()

    class MixedOutputs:
        state_keys = ("thermal.carried_metric",)
        integrates = False
        outputs = (
            "thermal.carried_metric",  # in `known` via closure_state -> skipped
            "thermal.source",  # near-miss of `thermal.sources` -> warning
            "thermal.diagnostic_metric",  # unrelated reporting key -> info
        )

        def __call__(self, st, drv):
            z = torch.zeros(1, dtype=F64)
            return dict.fromkeys(self.outputs, z)

    model = Model(net, base.layers, closures=[*base.closures, MixedOutputs()])
    st = {**state, "thermal.carried_metric": torch.zeros(1, dtype=F64)}
    drv = {**drivers, "thermal.zzzz_unrelated": torch.zeros(1, dtype=F64)}
    report = model.check(st, drv)

    by_key = {i.key: i for i in report.issues if i.code == "unknown-layer-key"}
    assert "thermal.carried_metric" not in by_key

    assert by_key["thermal.source"].level == "warning"
    assert "did you mean 'thermal.sources'" in by_key["thermal.source"].message

    assert by_key["thermal.diagnostic_metric"].level == "info"
    assert not any(i.key == "thermal.diagnostic_metric" for i in report.warnings)

    # Caller-supplied driver key with no close match remains a warning.
    assert by_key["thermal.zzzz_unrelated"].level == "warning"
