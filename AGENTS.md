# Notes for coding agents

Follow [CONTRIBUTING.md](CONTRIBUTING.md): code, tests and documentation change together, and
`ruff check .` and `ruff format --check .` run before every commit.

## Running the tests

The full suite takes about 45 minutes. The applications (`building_physics`, `sewer`,
`street_aq`, `water`, `wsimod`, `electrical`) are large and independent of each other. While developing, run the core
tests plus the application you are changing. Run the full suite, with coverage, once, just
before opening a pull request.

Core (always include):

```bash
tests/test_*.py tests/layers tests/solvers tests/operators tests/elements tests/components tests/apps/test_*.py
```

Add the application you are changing. CI's `branch` job uses the same table
(`.github/scripts/select_tests.py`): keep the two in step.

| Application | Paths |
| --- | --- |
| building | `tests/apps/building_physics tests/verification/test_contam_parity.py tests/verification/test_modelica_parity.py tests/verification/test_airflow_closed_forms.py tests/verification/test_natural_ventilation.py` |
| sewer | `tests/apps/sewer tests/apps/inp tests/verification/test_sewer_*.py tests/benchmarks/test_swmm_corpus.py` |
| water | `tests/apps/water tests/apps/inp tests/verification/test_water_parity.py tests/verification/test_water_networks.py tests/verification/test_water_quality*.py` |
| wsimod | `tests/apps/wsimod tests/verification/test_allocation_wsimod_*.py tests/verification/test_wsimod_*.py` |
| street air quality | `tests/apps/street_aq tests/verification/test_munich*.py tests/verification/test_sirane*.py` |
| electrical | `tests/apps/electrical tests/layers/test_mna*.py tests/test_model_mna.py tests/operators/test_mna_operator.py tests/verification/test_power_flow_parity.py tests/verification/test_modelica_electrical_parity.py tests/benchmarks/test_floating_capacitors_smoke.py tests/benchmarks/test_mna_stepping_smoke.py` |
| coupling | `tests/verification/test_coupling_*.py tests/verification/test_composed_*.py tests/benchmarks` |

The wsimod row (`tests/apps/wsimod`, the allocation and `test_wsimod_*` verification files,
1,854 tests) takes about 15 minutes with `-n 4` on the development machine: 891 s at the end of 3c,
against 810 s and 917 s before it. The four whole-demo parity items take 90 to 97 s each, a tenth
of the row. The default composition is quickstart in full (1456 days, both modes), oxford for its
first 365 days (both modes), the sampled replays, the gradients and the cases; `river_nutrients`
and the growing cases run a prefix of their days by default. Full oxford (1456 days) and the long
horizons run under `-m slow`.

For example, for the building application:

```bash
python -m pytest -q -n 4 tests/test_*.py tests/layers tests/solvers tests/operators \
  tests/elements tests/components tests/apps/test_*.py tests/apps/building_physics \
  tests/verification/test_contam_parity.py tests/verification/test_modelica_parity.py \
  tests/verification/test_airflow_closed_forms.py tests/verification/test_natural_ventilation.py
```

- Coverage is not enabled by default, so running `pytest` on a subset needs no extra flag. Check
  the 90 % coverage threshold on the full suite with
  `pytest --cov=noodl --cov-report=term-missing --cov-fail-under=90` (CI's `test` job runs this).
- Tests marked `slow` (full reference-model runs) are deselected by default; select them with
  `-m slow` when you change what they compare.
- Before the pull request: `ruff check .`, `ruff format --check .`, the full `pytest --cov=noodl --cov-report=term-missing --cov-fail-under=90`, and `python -m mkdocs build --strict`.
