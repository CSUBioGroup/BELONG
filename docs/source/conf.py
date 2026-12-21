"""Sphinx configuration for BELONG documentation."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

project = "BELONG"
copyright = "2026, CSUBioGroup"
author = "CSUBioGroup"
release = "1.0.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "myst_nb",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Pre-executed notebooks: render saved outputs directly on Read the Docs
nb_execution_mode = "off"
myst_enable_extensions = ["dollarmath", "amsmath"]

# Lightweight RTD builds without installing PyTorch/Scanpy
autodoc_mock_imports = [
    "torch",
    "anndata",
    "scanpy",
    "scipy",
    "sklearn",
    "numpy",
    "pandas",
]
autodoc_member_order = "bysource"
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_ivar = True

html_theme = "sphinx_rtd_theme"
html_theme_options = {
    "navigation_depth": 2,
    "collapse_navigation": True,
    "titles_only": False,
}
html_static_path = ["_static"]
