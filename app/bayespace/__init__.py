"""
BayeSpace: Bayesian regression and Gaussian-process inference for spatial environmental models.

Everything a script needs, under one name::

    from bayespace import Model, Parameter, Likelihood, Sampler

The toolboxes can still be imported directly (``regression_toolbox``, ``gaussian_process_toolbox``,
``data_processing``, ``visualisation_toolbox``), as in versions up to 0.2.0.
"""
from importlib.metadata import PackageNotFoundError, version

from data_processing.precision import enable_double_precision

enable_double_precision()

from regression_toolbox.model import Model, add_model, delete_model
from regression_toolbox.parameter import Parameter
from regression_toolbox.likelihood import Likelihood
from regression_toolbox.sampler import Sampler
from regression_toolbox.diagnostics import convergence_summary, summarise_modes
from data_processing.frame_data_processor import DataFrameProcessor
from data_processing.sim_data_processor import SimDataProcessor
from data_processing.raw_data_processor import RawDataProcessor
from gaussian_process_toolbox.gaussian_processor import GP
from gaussian_process_toolbox.kernel import Kernel
from gaussian_process_toolbox.transformation import Transformation
from gaussian_process_toolbox.residual_gp import ResidualGP
from visualisation_toolbox.domain import Domain
from visualisation_toolbox.visualiser import RegressionVisualiser, GPVisualiser

try:
    __version__ = version('bayespace')
except PackageNotFoundError:        # running from a source tree that was never installed
    __version__ = 'unknown'

__all__ = ['Model', 'add_model', 'delete_model', 'Parameter', 'Likelihood', 'Sampler', 'convergence_summary',
           'summarise_modes', 'DataFrameProcessor', 'SimDataProcessor', 'RawDataProcessor', 'GP', 'Kernel',
           'Transformation', 'ResidualGP', 'Domain', 'RegressionVisualiser', 'GPVisualiser']
