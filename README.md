# BELONG

## Overview

**BELONG** (*BELONG harnesses taxonomic and semantic knowledge from the Cell Ontology to identify unseen cell types*) is a deep learning framework for single-cell RNA-sequencing (scRNA-seq) cell-type annotation beyond reference coverage. BELONG represents 2,209 Cell Ontology terms as fixed identity anchors encoding both their intrinsic biological attributes (curated term names and definitions) and their taxonomic relationships. During training, relational supervision aligns cellular expression profiles with these anchors through cell–type alignment, neighborhood contrastive learning, and ontology-wide taxonomic supervision, enabling unseen identities to guide representation learning through their taxonomic connections to seen types. At inference, query cells are matched directly against all 2,209 identity anchors within a unified representation space, supporting both seen/unseen cell-type annotation and targeted cell-type retrieval across wide abundance spans.

## Documentation & Tutorials

Full documentation and executable tutorials are available in [`docs/`](docs/source/) (Read the Docs: [belong.readthedocs.io](https://belong.readthedocs.io/)):

* **Tutorial 1 — Cell-Type Annotation (TS Liver)**: [`docs/source/tutorials/tutorial_annotation_hierarchy.ipynb`](docs/source/tutorials/tutorial_annotation_hierarchy.ipynb)
* **Tutorial 2 — Targeted Retrieval of Unseen Cell Types (Bernard)**: [`docs/source/tutorials/tutorial_targeted_retrieval.ipynb`](docs/source/tutorials/tutorial_targeted_retrieval.ipynb)
* **Tutorial 3 — Simultaneous Recovery Across Wide Abundance Spans (Antoine)**: [`docs/source/tutorials/tutorial_abundance_recovery.ipynb`](docs/source/tutorials/tutorial_abundance_recovery.ipynb)

## Installation

We recommend using a Conda environment with Python 3.9+.

```bash
conda create -n belong python=3.9.16 -y
conda activate belong

git clone https://github.com/CSUBioGroup/BELONG.git
cd BELONG
pip install -r requirements.txt
pip install -e .
```

## Requirements

Core package versions used in the reference environment:

```text
python==3.9.16
torch==2.0.1
anndata==0.10.4
scanpy==1.9.3
numpy==1.26.3
pandas==2.1.4
scipy==1.11.4
scikit-learn==1.3.2
```

## Package Structure

```text
BELONG/
|-- BELONG/
|   |-- __init__.py       Public package interface
|   |-- config.py         Default model and training hyperparameters
|   |-- ontology.py       Cell Ontology parsing, 2,209 identity anchors, and taxonomic supervision weights
|   |-- model.py          Dual-head cell encoder, momentum queue, and relational supervision losses
|   |-- utils.py          Expression preprocessing, k-NN neighbor construction, and mini-batch sampling
|   |-- BELONG.py         End-to-end training and full-vocabulary inference workflow
|   |-- run.py            Command-line training and annotation entry point
|-- data/
|   |-- cl.obo                        Cell Ontology release (2019-08-12)
|   |-- cl2209_dual_prototypes.npz    Prebuilt 2,209 x 1,024 fixed identity anchors
|-- docs/
|   |-- requirements.txt              Sphinx / Read the Docs build dependencies
|   |-- source/                       Documentation pages and executable tutorial notebooks
|-- examples/
|   |-- quickstart.py                 Minimal end-to-end verification script
|-- .readthedocs.yaml                 Read the Docs build configuration
|-- pyproject.toml
|-- requirements.txt
```

## Quick Start

### Python API

Built-in Cell Ontology (`data/cl.obo`) and 2,209-term identity anchors (`data/cl2209_dual_prototypes.npz`) are loaded automatically by default.

```python
import anndata as ad
from BELONG import Config, run

adata_ref = ad.read_h5ad("reference.h5ad")
adata_query = ad.read_h5ad("query.h5ad")

config = Config(epochs=15, device="cuda:0")
result = run(
    adata_ref=adata_ref,
    adata_query=adata_query,
    label_key="cell_ontology_id",
    config=config,
    top_k=5,
)

# result["scores"]:     (n_query, 2209) full-vocabulary similarity scores across all Cell Ontology terms
# result["top1_ids"]:   Top-1 predicted Cell Ontology ID per query cell
# result["top5_ids"]:   Top-5 predicted Cell Ontology IDs per query cell
# result["top5_names"]: Top-5 predicted Cell Ontology names per query cell
```

### Command-Line Interface

```bash
python -m BELONG.run \
    --ref reference.h5ad \
    --query query.h5ad \
    --label-key cell_ontology_id \
    --out-dir results \
    --device cuda:0
```

To verify the installation with a self-contained synthetic example:

```bash
python examples/quickstart.py
```

## Compared Tools

The following methods were used for performance benchmarking:

* [OnClass](https://github.com/wangshenguiuc/OnClass)
* [CeLLTra](https://github.com/Zhaoli1999/CeLLTra)
* [CellTypist](https://github.com/Teichlab/celltypist)
* [TOSICA](https://github.com/JackieHanLab/TOSICA)
* [SCLSC](https://github.com/yaozhang/SCLSC)
* [scSwinFormer](https://github.com/CSUBioGroup/scSwinFormer)
* [Logistic Regression (LR)](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)
* [Support Vector Machine (SVM)](https://scikit-learn.org/stable/modules/svm.html)

## Download Data

The prebuilt 2,209-term Cell Ontology identity anchors (`data/cl2209_dual_prototypes.npz`) and `data/cl.obo` are bundled directly in this repository.

The eight benchmark scRNA-seq datasets used in this study are archived on Figshare:

* **Figshare DOI**: [https://doi.org/10.6084/m9.figshare.35383564](https://doi.org/10.6084/m9.figshare.35383564)

## License

This project is covered under the **MIT License**.

## Contact

If you have any questions, please feel free to contact us at:

**Email:** [fkliu1023@csu.edu.cn](mailto:fkliu1023@csu.edu.cn)
