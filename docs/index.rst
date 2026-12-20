.. BayeSpace documentation master file, created by
   sphinx-quickstart on Mon Sep  9 02:36:37 2024.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

BayeSpace documentation
=======================

BayeSpace fits closed-form spatial models to data by Bayesian inference. Write the forward model as
an equation, attach a prior to each unknown coefficient and choose a likelihood; BayeSpace samples the
posterior with NUTS in NumPyro and returns samples, diagnostics and predictions. Every run is saved with
its full configuration, so a repeated configuration reloads instead of resampling. A second toolbox fits
Gaussian process regressions on scikit-learn kernels.

Install with ``pip install git+https://github.com/cradsdavis-cell/BayeSpace.git``. The README has a
quickstart, and ``notebooks/`` has worked examples for regression, Gaussian processes and the plume and
species case studies. The pages below are the API reference, generated from the docstrings.

Questions and bug reports: https://github.com/cradsdavis-cell/BayeSpace/issues. How to contribute:
``CONTRIBUTING.md`` in the repository.

.. toctree::
   :maxdepth: 2
   :caption: Regression Toolbox:

   regression_toolbox/likelihood
   regression_toolbox/model
   regression_toolbox/parameter
   regression_toolbox/sampler
   regression_toolbox/diagnostics
   regression_toolbox/tr_norm

.. toctree::
   :maxdepth: 2
   :caption: Visualisation Toolbox:

   visualisation_toolbox/domain
   visualisation_toolbox/visualiser

.. toctree::
   :maxdepth: 2
   :caption: Data Processing:

   data_processing/data_processor
   data_processing/sim_data_processor
   data_processing/raw_data_processor
   data_processing/frame_data_processor
   data_processing/box_gridder
   data_processing/precision

.. toctree::
   :maxdepth: 2
   :caption: Gaussian Processing

   gaussian_process_toolbox/gaussian_processor
   gaussian_process_toolbox/residual_gp
   gaussian_process_toolbox/kernel
   gaussian_process_toolbox/transformation