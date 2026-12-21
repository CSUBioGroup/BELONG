BELONG harnesses taxonomic and semantic knowledge from the Cell Ontology to identify unseen cell types
======================================================================================================

**BELONG** is a deep learning framework for single-cell RNA-sequencing (scRNA-seq) cell-type annotation under incomplete reference atlases.

Overview
--------

Reference atlases rarely cover all cell types present in a query tissue or condition. BELONG integrates taxonomic structure and biological descriptions from the Cell Ontology so that query cells can be matched directly against all 2,209 Cell Ontology terms within a unified representation space.

Key capabilities include:

* **Seen and unseen cell-type annotation** across the full Cell Ontology vocabulary;
* **Targeted cell-type retrieval**, directly ranking query cells for any target Cell Ontology term;
* **Multi-scale population recovery**, simultaneously identifying abundant and rare unseen cell types.

.. toctree::
   :maxdepth: 1
   :caption: Getting Started

   installation

.. toctree::
   :maxdepth: 2
   :caption: Tutorials & Usage

   tutorials/tutorial_annotation_hierarchy
   tutorials/tutorial_targeted_retrieval
   tutorials/tutorial_abundance_recovery
   cli

.. toctree::
   :maxdepth: 1
   :caption: Reference

   api
