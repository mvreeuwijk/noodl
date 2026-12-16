"""The component catalogue (`docs/reference/catalogue/`) cannot fall behind the code.

Adding or changing a public class, function or option means updating its docstring and
re-running `python scripts/gen_catalogue.py`; these tests fail until both are done.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "gen_catalogue", ROOT / "scripts" / "gen_catalogue.py"
)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def test_every_public_name_and_option_is_documented():
    assert gen.undocumented() == [], (
        "public names without a docstring (or options without a description) -- document "
        "them, then run `python scripts/gen_catalogue.py`"
    )


def test_every_public_class_and_function_has_an_api_entry():
    assert gen.unlinked() == [], (
        "public names the API pages (docs/reference/api) do not render -- add them to the "
        "`members` of a `:::` directive there"
    )


def test_the_committed_catalogue_matches_the_code():
    stale = [
        path.name
        for path, text in gen.generate().items()
        if not path.exists() or path.read_text(encoding="utf-8") != text
    ]
    assert stale == [], (
        f"docs/reference/catalogue is out of date for {stale}; "
        "run `python scripts/gen_catalogue.py`"
    )


def test_every_catalogue_page_is_in_the_navigation():
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    missing = [p.name for p in gen.generate() if f"catalogue/{p.name}" not in nav]
    assert missing == []


def test_components_elements_and_heads_state_their_units():
    """A user must learn the unit of every coefficient from help()/the catalogue."""
    import inspect

    from noodl.apps.street_aq import Street
    from noodl.elements import (
        AirDuct,
        Conductance,
        Damper,
        Duct,
        DuctTerminal,
        FanCurve,
        FixedVolumeFlow,
        Orifice,
        PowerLaw,
        Quadratic,
    )
    from noodl.heads import DuctStack, Stack, Wind

    first = lambda o: (inspect.getdoc(o) or "").split("\n\n")[0]  # noqa: E731
    assert "(m)" in first(Street) and "z0_b" in first(Street)
    assert "Pa" in first(PowerLaw) and "flow unit" in first(PowerLaw)
    assert "m2" in first(Orifice)
    assert "per Pa" in first(Conductance)
    assert "Pa" in first(FanCurve) and "q_max" in first(FanCurve)
    assert "Pa" in first(Quadratic)
    assert "Pa" in first(Damper)
    assert "(m)" in first(Duct)
    assert "Pa" in first(AirDuct) and "kg/s" in first(AirDuct)
    assert "Pa" in first(DuctTerminal) and "kg/s" in first(DuctTerminal)
    assert "m3/s" in first(FixedVolumeFlow)
    assert "(m," in inspect.getdoc(DuctStack.from_network)
    assert inspect.getdoc(Stack.from_network) and "z_path" in inspect.getdoc(Stack.from_network)
    assert "m/s" in first(Wind)


def test_every_documented_building_attribute_is_read_by_the_code():
    import re

    from noodl.apps.building_physics import EDGE_ATTRIBUTES, NODE_ATTRIBUTES

    src = ROOT / "src" / "noodl"
    code = "".join(
        p.read_text(encoding="utf-8")
        for p in [
            src / "heads.py",
            src / "refs.py",
            src / "apps" / "building_physics" / "thermal.py",
            src / "apps" / "building_physics" / "elements.py",
            src / "apps" / "building_physics" / "prj.py",
            src / "apps" / "building_physics" / "components.py",
            src / "apps" / "building_physics" / "ducts.py",
            src / "apps" / "building_physics" / "air_handling.py",
            src / "apps" / "building_physics" / "outputs.py",
            src / "components" / "_flatten.py",
        ]
    )
    names = list(NODE_ATTRIBUTES) + [a for kind in EDGE_ATTRIBUTES.values() for a in kind]
    unread = [n for n in names if not re.search(rf"[\"']{re.escape(n)}[\"']", code)]
    assert unread == []
    page = gen.render(*next(p for p in gen.PAGES if p[0] == "building_physics"))
    assert "## Network attributes" in page and "`z_path`" in page and "`heat_capacity`" in page
    assert "NODE_ATTRIBUTES" not in page


def test_generator_signatures_roles_and_summaries():
    from noodl.apps import building_physics as bp
    from noodl.elements.base import ConstitutiveLaw
    from noodl.heads import HeadTerm
    from noodl.model import StepContext
    from noodl.refs import Field
    from noodl.validation import SetupReport

    anchors = gen.api_anchors()
    assert gen._api_link(Field, anchors) == "../api/model.md#noodl.refs.Field"
    assert gen._api_link(HeadTerm, anchors) == "../api/laws.md#noodl.heads.HeadTerm"
    assert gen._role("SetupReport", SetupReport) == "class"
    assert gen._role("StepContext", StepContext) == "class"
    assert gen._role("ConstitutiveLaw", ConstitutiveLaw) == "base"
    assert gen._summary(bp.initial_drivers).endswith(".")


def test_circuit_devices_are_components_and_waveforms_have_their_own_role():
    from noodl.apps import electrical as el

    assert gen._role("ControlledSource", el.ControlledSource) == "component"
    assert gen._role("VoltageSource", el.VoltageSource) == "component"
    assert gen._role("Sine", el.Sine) == "waveform"
    assert gen._role("PrescribedVoltage", el.PrescribedVoltage) == "law"
    page = gen.render(*next(p for p in gen.PAGES if p[0] == "electrical"))
    assert "## Waveforms" in page and "## Sources" not in page


def test_no_sphinx_roles_in_src_docstrings_or_catalogue():
    """Docstrings are rendered as Markdown (mkdocstrings), not Sphinx/rST."""
    import ast
    import re

    role_re = re.compile(r":(?:class|meth|func|mod|attr|exc|data):`[^`]+`")
    found: list[str] = []

    for path in sorted((ROOT / "src" / "noodl").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node, clean=False)
                if doc and (m := role_re.search(doc)):
                    found.append(f"{path.relative_to(ROOT).as_posix()}: {m.group(0)}")
            body = getattr(node, "body", None)
            if isinstance(body, list):
                for prev, cur in zip(body, body[1:], strict=False):
                    if (
                        isinstance(prev, (ast.Assign, ast.AnnAssign))
                        and isinstance(cur, ast.Expr)
                        and isinstance(cur.value, ast.Constant)
                        and isinstance(cur.value.value, str)
                        and (m := role_re.search(cur.value.value))
                    ):
                        found.append(f"{path.relative_to(ROOT).as_posix()}: {m.group(0)}")

    for path in sorted((ROOT / "docs" / "reference" / "catalogue").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if m := role_re.search(line):
                found.append(f"{path.relative_to(ROOT).as_posix()}:{lineno}: {m.group(0)}")

    assert found == [], "Sphinx rST roles found in docstrings/catalogue:\n" + "\n".join(found)
