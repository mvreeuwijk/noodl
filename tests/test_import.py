import importlib.metadata
import importlib.resources
from pathlib import Path

import noodl


def test_version():
    assert noodl.__version__
    assert noodl.__version__ == importlib.metadata.version("noodl-physics")


def test_py_typed_marker_is_packaged():
    assert importlib.resources.files("noodl").joinpath("py.typed").is_file()


def test_the_imported_package_is_this_checkouts_src():
    """A second checkout may share a venv with another whose editable install would
    otherwise win: every test must exercise the source tree it lives next to."""
    repo = Path(__file__).resolve().parents[1]
    assert Path(noodl.__file__).resolve().is_relative_to(repo / "src")


def test_components_all_excludes_private_registry():
    import noodl.components as components

    assert "_registry" not in components.__all__
