"""Generate the component catalogue (`docs/reference/catalogue/*.md`) from the code itself.

One page per application plus one for the core library. Every public name (the module's
`__all__`) is listed under its role -- set-up, network components, constitutive laws, heads,
closures, reactions, sources, waveforms, files, functions, constants -- with the first sentence of
its docstring and a link to its entry in the API reference (`docs/reference/api/`). A name
exported twice for one object is listed once, with its other names.

Run `python scripts/gen_catalogue.py` after adding or changing anything public.
`tests/test_docs_catalogue.py` fails when the committed pages are stale or when a public
class or function has no docstring, so the catalogue cannot fall behind the code.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "reference" / "catalogue"
API = ROOT / "docs" / "reference" / "api"

PAGES = [
    # (file stem, title, page link for the application, modules, intro)
    (
        "core",
        "Core library",
        None,
        [
            "noodl.topology",
            "noodl.model",
            "noodl.contracts",
            "noodl.layout",
            "noodl.refs",
            "noodl.validation",
            "noodl.layers",
            "noodl.elements",
            "noodl.heads",
            "noodl.withdrawals",
            "noodl.storage",
            "noodl.couple",
            "noodl.components",
            "noodl.solvers",
            "noodl.operators",
            "noodl.modelica",
        ],
        "The framework every application builds on: the network, components, the layers "
        "(including the flow allocation layer), the model, the set-up helpers, the general-purpose "
        "constitutive laws and heads, linear operators and solvers, and the shared Modelica "
        "helpers.",
    ),
    (
        "building_physics",
        "Building physics",
        "../../applications/building/index.md",
        ["noodl.apps.building_physics", "noodl.elements", "noodl.heads"],
        "Multi-zone airflow, heat and contaminants (CONTAM's physics; CONTAM `.prj`/`.wth`, "
        "EPW and Modelica Buildings Library readers). The airflow constitutive laws and heads a "
        "building uses come from the core library and are listed here too.",
    ),
    (
        "street_aq",
        "Street air quality",
        "../../applications/street/index.md",
        ["noodl.apps.street_aq"],
        "Street-canyon networks: canyon exchange, junction routing, above-roof plumes, "
        "chemistry and exposure (SIRANE and MUNICH physics, case readers and writers).",
    ),
    (
        "sewer",
        "Sewers",
        "../../applications/sewer/index.md",
        ["noodl.apps.sewer"],
        "Gravity sewers: hydraulics, headspace air and sulfide (SWMM `.inp` reader).",
    ),
    (
        "water",
        "Water distribution",
        "../../applications/water/index.md",
        ["noodl.apps.water"],
        "Pressurised water networks: pipes, pumps, valves, tanks and demand (EPANET `.inp` "
        "reader).",
    ),
    (
        "wsimod",
        "WSIMOD",
        "../../applications/water-resources/wsimod.md",
        ["noodl.apps.wsimod"],
        "WSIMOD 0.8.1's daily step, transcribed: a WSIMOD `config.yml` as a noodl `Model` whose "
        "closure runs WSIMOD's day bitwise, batched and differentiable.",
    ),
    (
        "electrical",
        "Electrical circuits",
        "../../applications/electrical/index.md",
        ["noodl.apps.electrical", "noodl.apps.electrical.modelica", "noodl.apps.electrical.power"],
        "Electrical circuits: resistors, capacitors, inductors, "
        "sources and their waveforms, diodes, switches, transformers and controlled sources "
        "(Modelica Standard Library device laws); impedances, constant-power loads and power "
        "converters (Modelica Buildings Library laws); Joule heating into a thermal network; "
        "the reader of OpenModelica circuit exports; balanced AC and DC power flow in per "
        "unit (MATPOWER branch model, shunts, voltage-controlled generators) and the "
        "MATPOWER case-file reader.",
    ),
]

ROLES = [
    ("setup", "Set-up", "Build the model and its starting state and inputs."),
    (
        "component",
        "Network components",
        "Descriptions of the physical objects a network is built from.",
    ),
    ("layer", "Layers and model", "The conservation layers and the model that steps them."),
    (
        "law",
        "Constitutive laws",
        "The relation between the flow through an edge and the potential difference across it.",
    ),
    ("head", "Heads", "Terms added to an edge's potential difference (stack, wind, drag)."),
    (
        "closure",
        "Closures",
        "Functions of the state that compute drivers each step (densities, flows, levels).",
    ),
    ("reaction", "Reactions", "Transformations applied to transported species each step."),
    ("source", "Sources and storage", "Nodal sources, withdrawals and storage."),
    ("waveform", "Waveforms", "Time signals a source follows."),
    ("file", "Files", "Readers and writers of other tools' file formats."),
    ("class", "Other classes", "Supporting types."),
    ("function", "Functions", "Calculations and helpers."),
    ("constant", "Constants and tables", "Named values and option tables."),
    (
        "base",
        "Base classes (for extending)",
        "Subclass these to add a constitutive law, head term, closure, reaction, withdrawal or "
        "node storage; see "
        "[Extending noodl](../../project/extending/index.md).",
    ),
]
BASE_CLASSES = {
    "ConstitutiveLaw",
    "ImplicitLaw",
    "HeadTerm",
    "Reaction",
    "NodeWithdrawal",
    "NodeStorage",
}
OPTION_MODULES = {"street_aq": "noodl.apps.street_aq.closures"}
"""Pages whose application has named model options: the module defining `OPTIONS` (option
-> allowed values), `PRESETS` (preset -> its choices) and, in the docstring under
`OPTIONS`, one `- `option`: meaning` bullet per option."""
ATTRIBUTE_MODULES = {"building_physics": "noodl.apps.building_physics.attributes"}
"""Pages whose application reads node and edge attributes off the network: the module
defining `NODE_ATTRIBUTES` and `EDGE_ATTRIBUTES`."""
ATTRIBUTE_TABLE_NAMES = {"NODE_ATTRIBUTES", "EDGE_ATTRIBUTES"}

MODULE_ROLES = {
    "noodl.apps.electrical.circuit": "component",
    "noodl.apps.electrical.waveforms": "waveform",
    "noodl.apps.electrical.thermal": "closure",
    "noodl.apps.electrical.modelica.assemble": "class",
}
"""Modules whose public classes all take one role, whatever their names: a circuit's devices
(`VoltageSource`, `ControlledSource`) are network components, not nodal sources, its
waveforms are a role of their own, and the electro-thermal module's `HeatedEdge` describes a
device to the `JouleHeating` closure (a coupling description, not a network component); the
Modelica circuit reader's `CircuitNames` and `Column` describe its result (supporting types)."""

NAME_ROLES = {"DayRecord": "class", "WsimodResults": "class", "WsimodMassBalance": "class"}
"""Public names whose role their kind does not tell: WSIMOD's day record is a dataclass of
results, not a description of a network component; likewise the run's results and mass balance."""

SETUP_NAMES = {
    "build_model",
    "initial_state",
    "initial_drivers",
    "project_to_model",
    "drivers_from",
    "state_from",
    "check_setup",
    "build_power_flow",
    "dc_power_flow",
}


_NOT_END = ("e.g", "i.e", "etc", "vs", "approx", "cf", "eq", "no", "fig")


def _first_sentence(text: str) -> str:
    """`text` up to the end of its first sentence: a full stop followed by a space and a capital
    or a backtick, outside brackets and code spans and not after an abbreviation."""
    depth, tick = 0, False
    for i, ch in enumerate(text):
        if ch == "`":
            tick = not tick
        elif tick:
            continue
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(depth - 1, 0)
        elif (
            ch == "."
            and depth == 0
            and text[i + 1 : i + 2] == " "
            and (text[i + 2 : i + 3].isupper() or text[i + 2 : i + 3] == "`")
        ):
            word = re.split(r"[\s(]", text[:i])[-1].lower()
            if word not in _NOT_END:
                return text[: i + 1]
    return text


def _summary(obj) -> str:
    """The docstring's first sentence, on one line; empty when there is none -- including a
    dataclass's auto-generated `Name(field, ...)` text, which is no description."""
    doc = inspect.getdoc(obj) or ""
    if inspect.isclass(obj) and doc.startswith(f"{obj.__name__}("):
        return ""
    text = _first_sentence(doc.strip().split("\n\n")[0].replace("\n", " ").strip())
    if text.endswith(":"):
        text = text[:-1].rstrip() + "."
    return text


def api_anchors() -> dict[tuple[str, str], str]:
    """`{(module, name): "<page>.md#<module>.<name>"}` for every member the API pages render,
    read from their `:::` directives (the anchor is the id mkdocstrings gives the heading)."""
    found: dict[tuple[str, str], str] = {}
    for page in sorted(API.glob("*.md")):
        module = None
        for line in page.read_text(encoding="utf-8").splitlines():
            if line.startswith("::: "):
                module = line[4:].strip()
            elif module and (m := re.match(r"\s+- (\w+)\s*$", line)):
                found[(module, m.group(1))] = f"{page.name}#{module}.{m.group(1)}"
    return found


def _api_link(obj, anchors: dict, module: str | None = None) -> str | None:
    """The API page entry for a public class or function, or None when it has none."""
    if not (inspect.isclass(obj) or inspect.isfunction(obj)):
        return None
    target = anchors.get((obj.__module__, obj.__name__))
    if target is None and module is not None:
        target = anchors.get((module, obj.__name__))
    return f"../api/{target}" if target else None


def _role(name: str, obj) -> str:
    from noodl.elements.base import ConstitutiveLaw
    from noodl.layers.reaction import Reaction
    from noodl.model import Model
    from noodl.storage import NodeStorage
    from noodl.withdrawals import NodeWithdrawal

    if name in SETUP_NAMES:
        return "setup"
    if name in NAME_ROLES:
        return NAME_ROLES[name]
    if inspect.isclass(obj) and obj.__module__ in MODULE_ROLES:
        return MODULE_ROLES[obj.__module__]
    if not (inspect.isclass(obj) or inspect.isfunction(obj) or inspect.isbuiltin(obj)):
        return "constant"
    if inspect.isclass(obj):
        if name in BASE_CLASSES:
            return "base"
        if issubclass(obj, ConstitutiveLaw):
            return "law"
        if issubclass(obj, Reaction):
            return "reaction"
        if issubclass(obj, (NodeWithdrawal, NodeStorage)) or name.endswith(("Source", "Sink")):
            return "source"
        if obj is Model or name.endswith("Layer") or name in {"Network", "Ports", "CoupledModel"}:
            return "layer"
        if dataclasses.is_dataclass(obj) and obj.__module__.startswith("noodl.apps"):
            return "component"
        # The instances' own `__call__`, defined by the class or a base (not `object`'s).
        call = next(
            (k.__dict__["__call__"] for k in obj.__mro__[:-1] if "__call__" in k.__dict__), None
        )
        if call is not None:
            try:
                params = [p for p in inspect.signature(call).parameters if p != "self"]
            except (TypeError, ValueError):
                params = []
            if (
                params[:1] == ["drivers"]
                or name.endswith("Head")
                or name
                in {
                    "Stack",
                    "DuctStack",
                    "Wind",
                    "WindProfile",
                }
            ):
                return "head"
            if params[:2] == ["state", "drivers"]:
                return "closure"
        return "class"
    if name.startswith(("read_", "write_")):
        return "file"
    return "function"


def _entries(modules: list[str]) -> list[dict]:
    seen: dict[int, dict] = {}
    order: list[dict] = []
    for modname in modules:
        mod = importlib.import_module(modname)
        names = getattr(mod, "__all__", None)
        if names is None:
            names = [
                n
                for n, o in vars(mod).items()
                if not n.startswith("_")
                and (inspect.isclass(o) or inspect.isfunction(o))
                and o.__module__ == modname
            ]
        for name in names:
            obj = getattr(mod, name)
            key = id(obj) if (inspect.isclass(obj) or inspect.isfunction(obj)) else (modname, name)
            if key in seen:
                entry = seen[key]
                primary = getattr(obj, "__name__", None)
                if name == primary and entry["name"] != primary:
                    entry["aliases"].append(entry["name"])
                    entry["name"] = name
                elif name != entry["name"]:
                    entry["aliases"].append(name)
                continue
            entry = {"name": name, "obj": obj, "aliases": [], "module": modname}
            seen[key] = entry
            order.append(entry)
    for entry in order:
        primary = getattr(entry["obj"], "__name__", None)
        if primary in entry["aliases"]:
            entry["aliases"].remove(primary)
            entry["aliases"].append(entry["name"])
            entry["name"] = primary
    return order


def _constant_text(obj) -> str:
    if isinstance(obj, (int, float, str)):
        return f"`{obj!r}`"
    if isinstance(obj, (dict, types.MappingProxyType)):
        return (
            f"table of {len(obj)} entries: "
            + ", ".join(f"`{k}`" for k in list(obj)[:8])
            + (", ..." if len(obj) > 8 else "")
        )
    if isinstance(obj, tuple) and obj and all(isinstance(v, str) for v in obj):
        return (
            f"{len(obj)} names: "
            + ", ".join(f"`{v}`" for v in obj[:8])
            + (", ..." if len(obj) > 8 else "")
        )
    return f"`{type(obj).__name__}`"


def _esc(text: str) -> str:
    return text.replace("|", "\\|")


def option_help(modname: str) -> dict[str, str]:
    """`{option: meaning}` from the docstring written under `OPTIONS` in `modname`."""
    tree = ast.parse(Path(importlib.import_module(modname).__file__).read_text("utf-8"))
    body = tree.body
    for node, after in zip(body, body[1:], strict=False):
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else ([node.target] if isinstance(node, ast.AnnAssign) else [])
        )
        if any(isinstance(t, ast.Name) and t.id == "OPTIONS" for t in targets):
            if isinstance(after, ast.Expr) and isinstance(after.value, ast.Constant):
                text = after.value.value
                found = re.findall(r"^- `(\w+)`: (.*?)(?=^- `|\Z)", text, re.M | re.S)
                return {k: " ".join(v.split()) for k, v in found}
    return {}


def _options_section(modname: str) -> list[str]:
    mod = importlib.import_module(modname)
    options, presets, helps = mod.OPTIONS, mod.PRESETS, option_help(modname)
    lines = [
        "## Model options",
        "",
        f"Keyword arguments of `build_model` choosing the physics; a preset "
        f"(`preset=`, one of {', '.join(f'`{p}`' for p in presets)}) sets them all, and any "
        f"given explicitly overrides it. A value marked with a preset's name is that "
        f"preset's choice. Defined in `{modname}`.",
        "",
        "| Option | Values | What it chooses |",
        "|---|---|---|",
    ]
    for opt, values in options.items():
        shown = []
        for v in values:
            marks = [p for p, chosen in presets.items() if chosen.get(opt) == v]
            shown.append(f"`{v}`" + (f" ({', '.join(marks)})" if marks else ""))
        lines.append(f"| `{opt}` | {'<br>'.join(shown)} | {_esc(helps.get(opt, ''))} |")
    numeric = [
        k
        for k in next(iter(presets.values()))
        if k not in options and not isinstance(presets[next(iter(presets))][k], dict)
    ]
    if numeric:
        lines += [
            "",
            "Numeric settings each preset fixes (each also a `build_model` keyword):",
            "",
            "| Setting | " + " | ".join(f"`{p}`" for p in presets) + " |",
            "|---|" + "---|" * len(presets),
        ]
        for k in numeric:
            lines.append(
                f"| `{k}` | " + " | ".join(f"`{presets[p].get(k)!r}`" for p in presets) + " |"
            )
    return lines + [""]


def _readers(text: str) -> str:
    return ", ".join(f"`{r}`" for r in text.split(", "))


def _attributes_section(modname: str) -> list[str]:
    mod = importlib.import_module(modname)
    lines = [
        "## Network attributes",
        "",
        "What the builders, constitutive laws and heads read off `net.add_node(...)` and "
        "`net.add_edge(...)`, by name. Defined in `" + modname + "`.",
        "",
        "**Nodes**",
        "",
        "| Attribute | Meaning | Read by |",
        "|---|---|---|",
    ]
    for attr, (meaning, reader) in mod.NODE_ATTRIBUTES.items():
        lines.append(f"| `{attr}` | {_esc(meaning)} | {_readers(reader)} |")
    for kind, attrs in mod.EDGE_ATTRIBUTES.items():
        first, comma, rest = kind.partition(",")
        lines += [
            "",
            f"**Edges of kind `{first}`{comma}{rest}**",
            "",
            "| Attribute | Meaning | Read by |",
            "|---|---|---|",
        ]
        for attr, (meaning, reader) in attrs.items():
            lines.append(f"| `{attr}` | {_esc(meaning)} | {_readers(reader)} |")
    return lines + [""]


def render(stem: str, title: str, link: str | None, modules: list[str], intro: str) -> str:
    entries = _entries(modules)
    anchors = api_anchors()
    by_role: dict[str, list[dict]] = {r: [] for r, _, _ in ROLES}
    for e in entries:
        by_role[_role(e["name"], e["obj"])].append(e)
    lines = [
        f"# {title}: catalogue",
        "",
        "<!-- Generated by scripts/gen_catalogue.py from the code; do not edit by hand. -->",
        "",
        intro + (f" How the pieces fit together: [{title}]({link})." if link else ""),
        "Every application is set up the same way; see [Workflow](../../guide/workflow.md).",
        "",
        f"Import from `{modules[0]}`"
        + ("" if len(modules) == 1 else " and the modules named in each table")
        + ". "
        "Each name links to its entry in the [API reference](../api/index.md), which gives every "
        "parameter.",
        "",
    ]
    if stem in OPTION_MODULES:
        lines += _options_section(OPTION_MODULES[stem])
    if stem in ATTRIBUTE_MODULES:
        lines += _attributes_section(ATTRIBUTE_MODULES[stem])
    for role, heading, blurb in ROLES:
        group = by_role[role]
        if role == "constant":
            group = [e for e in group if e["name"] not in ATTRIBUTE_TABLE_NAMES]
        if not group:
            continue
        lines += [f"## {heading}", "", blurb, ""]
        if role == "constant":
            lines += ["| Name | Value |", "|---|---|"]
            for e in group:
                name = f"`{e['name']}`"
                if e["aliases"]:
                    name += (
                        "<br><small>also "
                        + ", ".join(f"`{a}`" for a in sorted(e["aliases"]))
                        + "</small>"
                    )
                lines.append(f"| {name} | {_esc(_constant_text(e['obj']))} |")
        else:
            lines += ["| Name | What it does |", "|---|---|"]
            for e in group:
                link = _api_link(e["obj"], anchors, e["module"])
                name = f"[`{e['name']}`]({link})" if link else f"`{e['name']}`"
                if e["aliases"]:
                    name += (
                        "<br><small>also "
                        + ", ".join(f"`{a}`" for a in sorted(e["aliases"]))
                        + "</small>"
                    )
                where = "" if len(modules) == 1 else f"<br><small>`{e['module']}`</small>"
                lines.append(f"| {name}{where} | {_esc(_summary(e['obj']))} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def unlinked() -> list[str]:
    """Public classes and functions the API pages do not render, as `module.name`."""
    anchors = api_anchors()
    return sorted(
        {
            f"{e['obj'].__module__}.{e['obj'].__name__}"
            for _, _, _, modules, _ in PAGES
            for e in _entries(modules)
            if (inspect.isclass(e["obj"]) or inspect.isfunction(e["obj"]))
            and _api_link(e["obj"], anchors, e["module"]) is None
        }
    )


def undocumented() -> list[str]:
    """Public classes and functions without a docstring, as `module.name`."""
    missing = []
    for _, _, _, modules, _ in PAGES:
        for e in _entries(modules):
            obj = e["obj"]
            if (inspect.isclass(obj) or inspect.isfunction(obj)) and not _summary(obj):
                missing.append(f"{e['module']}.{e['name']}")
    for modname in OPTION_MODULES.values():
        helps = option_help(modname)
        for opt in importlib.import_module(modname).OPTIONS:
            if opt not in helps:
                missing.append(f"{modname}.OPTIONS[{opt!r}] (no `- `{opt}`: ...` bullet)")
    return missing


def render_index() -> str:
    lines = [
        "# Catalogue",
        "",
        "<!-- Generated by scripts/gen_catalogue.py from the code; do not edit by hand. -->",
        "",
        "Every public name with a one-line description, by application. Each name links to its "
        "entry in the [API reference](../api/index.md), which gives the signature and every "
        "parameter.",
        "",
    ]
    lines += [f"- [{title}]({stem}.md): {intro}" for stem, title, _, _, intro in PAGES]
    return "\n".join(lines) + "\n"


def generate() -> dict[Path, str]:
    pages = {
        OUT / f"{stem}.md": render(stem, title, link, mods, intro)
        for stem, title, link, mods, intro in PAGES
    }
    pages[OUT / "index.md"] = render_index()
    return pages


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    missing = undocumented()
    if missing:
        print("public names without a docstring:\n  " + "\n  ".join(missing))
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    for path, text in generate().items():
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
