Command-Line Interface
======================

BELONG provides a command-line entry point (``BELONG.run``) for end-to-end training and query annotation.

Basic Usage
-----------

.. code-block:: bash

   python -m BELONG.run \
       --ref reference.h5ad \
       --query query.h5ad \
       --label-key cell_ontology_id \
       --out-dir results \
       --epochs 30 \
       --top-k 5 \
       --device cuda:0

Key Arguments
-------------

.. list-table:: Command-line options for ``python -m BELONG.run``
   :header-rows: 1
   :widths: 22 14 64

   * - Argument
     - Default
     - Description
   * - ``--ref``
     - *(required)*
     - Path to reference ``.h5ad`` file containing annotated cells.
   * - ``--query``
     - *(required)*
     - Path to query ``.h5ad`` file to annotate.
   * - ``--label-key``
     - ``cell_ontology_id``
     - Column in ``adata_ref.obs`` storing Cell Ontology IDs (``CL:XXXXXXX``).
   * - ``--out-dir``
     - ``results``
     - Output directory for predicted annotations and score matrices.
   * - ``--epochs``
     - ``30``
     - Number of training epochs.
   * - ``--batch-size``
     - ``256``
     - Mini-batch size for training.
   * - ``--lr``
     - ``1e-3``
     - Learning rate for the Adam optimizer.
   * - ``--no-preprocess``
     - ``False``
     - Skip automatic normalization and HVG selection when inputs are already preprocessed.
   * - ``--top-k``
     - ``5``
     - Number of top-ranked Cell Ontology candidates saved per query cell.
   * - ``--seed``
     - ``0``
     - Random seed for reproducibility.
   * - ``--device``
     - ``auto``
     - Compute device (``auto``, ``cuda:0``, or ``cpu``).

Output Files
------------

* ``predictions.csv``: Per-cell Top-*k* predicted Cell Ontology IDs and names.
* ``scores_2209.npy``: Full-vocabulary score matrix of shape ``(n_query, 2209)``.
