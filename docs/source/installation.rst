Installation
============

We recommend installing **BELONG** inside a dedicated Conda environment with Python 3.9+.

.. rubric:: Create a Conda environment

.. code-block:: bash

   conda create -n belong python=3.9.16 -y
   conda activate belong

.. rubric:: Install BELONG

.. code-block:: bash

   git clone https://github.com/CSUBioGroup/BELONG.git
   cd BELONG
   pip install -r requirements.txt
   pip install -e .

.. rubric:: Data Availability

The benchmark scRNA-seq datasets (stored in standard ``.h5ad`` AnnData format with Cell Ontology labels in ``.obs["cell_ontology_id"]``) are available on Figshare:

* `https://doi.org/10.6084/m9.figshare.35383564 <https://doi.org/10.6084/m9.figshare.35383564>`_
