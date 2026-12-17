# noodl physics

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/noodl-physics-full-dark.svg">
    <img src="docs/assets/noodl-physics-full-light.svg" alt="noodl physics — complex networks, differentiable by design" width="640">
  </picture>
</p>

**noodl physics** is an open-source framework for differentiable network modelling of physical
systems, built on PyTorch. It combines graph
topology, conservation laws, and modular descriptions of physical processes to model flows,
storage, transport, and reactions within a common framework. Different physical systems can be
composed and coupled through shared network structures, while differentiable solvers support
simulation, parameter estimation, and optimisation.

**[Documentation](https://mvreeuwijk.github.io/noodl/)** ·
[Installation](https://mvreeuwijk.github.io/noodl/get-started/installation/) ·
[Quick start](https://mvreeuwijk.github.io/noodl/get-started/first-model/) ·
[User guide](https://mvreeuwijk.github.io/noodl/guide/) ·
[Concepts](https://mvreeuwijk.github.io/noodl/concepts/) ·
[Applications](https://mvreeuwijk.github.io/noodl/applications/) ·
[Catalogue](https://mvreeuwijk.github.io/noodl/reference/catalogue/) ·
[API reference](https://mvreeuwijk.github.io/noodl/reference/api/) ·
[Examples](https://mvreeuwijk.github.io/noodl/examples/)

## Installation

```
pip install noodl-physics
```

Python 3.11 or newer; PyTorch, NetworkX and NumPy are the only hard dependencies. The optional
extras are genuinely optional — `[sparse]` (sparse-direct linear solver), `[street_aq]` (the
street air quality application's NetCDF I/O), `[wsimod]` (PyYAML for reading WSIMOD `config.yml`
files), `[contam]` (ContamX parity, Windows x86-64 only), `[docs]` (MkDocs documentation build),
`[test]` (the core test suite), `[reference]` (SWMM, EPANET and WSIMOD for the parity
tests) and `[dev]` (both: everything the full test suite needs). For a checkout:

```
git clone https://github.com/mvreeuwijk/noodl.git
cd noodl
pip install -e ".[dev]"
```

See [Installation](https://mvreeuwijk.github.io/noodl/get-started/installation/) for what each
extra buys you.

## Quick start

```python
import torch

from noodl.elements.powerlaw import PowerLaw
from noodl.layers.kirchhoff import KirchhoffLayer
from noodl.topology import Network

net = Network(dtype=torch.float64)
net.add_node("ambient")
net.add_node("room")
net.add_edge("room", "ambient", kind="airpath")

leak = PowerLaw(C=torch.tensor(0.01), n=torch.tensor(0.65))
layer = KirchhoffLayer(net, "air", [leak], boundary=["ambient"])

phi_boundary = torch.zeros(1, dtype=torch.float64)
# sources is indexed in full node order (ambient, room); 0.05 m3/s injected into "room"
sources = torch.tensor([0.0, 0.05], dtype=torch.float64)
phi, q = layer.solve(phi_boundary, sources=sources, differentiable=False)

print("pressures (Pa):", dict(zip(net.nodes, phi.tolist())))
print("flows (m3/s):  ", dict(zip(("room->ambient",), q.tolist())))
```

## Applications

noodl physics is one generic solver for networks whose edges carry a flow and whose nodes conserve it.
The applications are physical systems modelled with that solver, each a thin layer of domain
physics over the shared core:

| Application | Physical system | Flow determination | Entry point |
|---|---|---|---|
| Building physics | Multi-zone airflow, heat and contaminant transport | Kirchhoff: Newton on zone pressure | `build_model` |
| Street air quality | Urban air quality, canyon exchange and routing | Closure: flows computed from the wind aloft | `build_model`, `StreetNetwork` |
| Sewers | Gravity sewer hydraulics, headspace air, sulfide | Continuity on a tree for the water; Kirchhoff solve for the headspace air | `build_model` |
| Water distribution | Pressurised mains, pumps, tanks, demand | Kirchhoff: Newton on hydraulic head | `build_model` |
| Flow allocation | Requested flows clipped to arc capacity and free storage at the receiving node | Clip and allocate | `AllocatedFlowLayer` |
| Electrical circuits | Lumped circuits: DC, transient and AC | Kirchhoff: node voltages, with the flows of ideal sources and storing laws as unknowns | `build_model`, `Circuit` |
| WSIMOD | Urban water cycle: land, groundwater, rivers, sewers, treatment and demand, day by day | Closure: WSIMOD's push and pull requests, transcribed (bitwise equal to WSIMOD 0.8.1) | `build_model`, `read_wsimod_config` |
| Coupling | Two models meeting at a shared boundary | Two models exchanging values, iterated to a fixed point | `union` |

## Reading model files

A model can be built directly in Python or, where a reader exists, read from a file in an
established exchange format. A model read from a file can be batched, differentiated and coupled
exactly like one built by hand.

| Format | Reader | What it describes | Produces a model for |
|---|---|---|---|
| CONTAM `.prj` / `.wth` / `.ctm` | `read_prj`, `project_to_model`, `simulate_project`, `read_wth`, `read_ctm` | Multi-zone building airflow, contaminants and occupants; weather; ambient concentrations | Building physics |
| EnergyPlus `.epw` | `read_epw` | Weather files for building simulations (also writes `.wth` via `write_wth`) | Building physics |
| Modelica Buildings Library (JSON + CSV export) | `read_modelica` | Multi-zone airflow models built from MBL components | Building physics |
| MUNICH / SIRANE cases | `read_case`, `write_case` | Street-canyon networks, meteorology, emissions and background concentrations | Street air quality |
| SWMM `.inp` | `read_swmm_inp` | Gravity sewer and drainage networks | Sewers |
| EPANET `.inp` | `read_epanet_inp` | Pressurised water distribution | Water distribution |
| WSIMOD `config.yml` + CSV forcing | `read_wsimod_config` | Urban water-cycle models: land, groundwater, rivers, sewers, treatment and demand | WSIMOD / Water resources |
| Modelica Standard Library and Buildings Library circuits (JSON + CSV export) | `read_modelica_circuit` | Lumped electrical circuits | Electrical circuits |
| MATPOWER `.m` | `read_matpower` | Balanced power networks: buses, lines, transformers, loads, shunts, generators | Electrical power flow |

## Repository layout

```
src/noodl/        the package: topology, elements (every branch law, grouped by physics),
                  drives, layers, solvers, operators, Model and couple, and apps/
                  (building_physics with its CONTAM and Modelica readers, street_aq, sewer,
                  water, wsimod, electrical with its Modelica and MATPOWER readers, and
                  inpfile, the tokenizer the two .inp readers share)
tests/            the suite, including verification/ — code-to-code comparisons against
                  reference models and analytical solutions — and the performance gates
benchmarks/       timing and scaling scripts, and the composed model: eight buildings
                  joined through street and sewer networks
docs/             the published documentation
scripts/          fixture-regeneration scripts (Modelica, WSIMOD) and the catalogue generator
```

Every model is set up and run the same way: see [Using noodl](docs/guide/workflow.md). The
[catalogue](docs/reference/catalogue/core.md) lists every type each application offers, what it
does and how to call it, and the [API reference](docs/reference/api/index.md) is organised module by
module. Contributions: [CONTRIBUTING.md](CONTRIBUTING.md).

## Status

Version 0.1.0. The core, the six application areas (flow allocation and WSIMOD together form
water resources) and coupling are implemented, each with its verification cases in the test suite.

## The name

*noodl* stands for **N**etwork-**O**riented **O**pen **D**ifferentiable **L**ibrary; *physics*
says what it is for. The package is installed as `noodl-physics` and imported as `noodl`. The
mark is a single continuous pipe between two nodes — flow through a network, drawn in one
stroke.

## Credits and licence

The topology layer is built on PyTorch, and the physics is implemented as nodal state-space
modules with storage at nodes, typed edges, and batching over instances.

Copyright (c) 2026, Maarten van Reeuwijk, John Craske and Imperial College London. Licensed under the BSD 3-Clause License; see `LICENSE`.
