import os

import numpy as np
import pandas as pd

from data_processing.data_processor import DataProcessor
from gaussian_process_toolbox.gaussian_processor import GP
from gaussian_process_toolbox.kernel import Kernel
from gaussian_process_toolbox.transformation import Transformation
from regression_toolbox.sampler import Sampler


class _ResidualData(DataProcessor):
    """The residuals of a fitted model, on the same training and testing rows the sampler used."""

    def __init__(self, name, training, testing, independent_variables, dependent_variable, record):
        super().__init__(name, None, 0.8, 'data')
        self._training, self._testing = training, testing
        self.independent_variables = independent_variables
        self.dependent_variable = dependent_variable
        self._record = record

    def process_data(self):
        return self._training, self._testing

    def get_construction(self):
        return self._record


class ResidualGP:
    """
    A physical model with a Gaussian process for what the model leaves over.

    The physical model is fitted first, by a Sampler. Its residuals (data minus the model at the posterior
    medians) are then given to a Gaussian process over the same inputs, and a prediction is the model's
    value plus the Gaussian process's estimate of the leftover. Where the model is right the leftover is
    noise and the Gaussian process adds nothing; where the model is structurally wrong, in a way that is
    smooth in space or time, the Gaussian process learns the error and corrects it near the data.

    This is a two-stage fit (regression kriging). The model's parameters are not estimated again once the
    Gaussian process is in place, so they still carry whatever bias the model's error gave them: read the
    combined prediction as a better predictor, and the parameters as before. A joint fit of the two
    (Kennedy and O'Hagan, 2001) is not implemented.

    Args:
        - sampler (Sampler): A sampler that has been run.
        - kernel (Kernel): The kernel of the Gaussian process, over the model's independent variables.
        - noise_sd (float, optional): The standard deviation of the measurement noise, which the Gaussian
          process must leave alone. Defaults to the sampler's 'sigma' (its posterior median if inferred,
          its fixed value otherwise).
        - root_results_path (str, optional): Folder for the results. Defaults to 'results/residual_gp_results'.

    Attributes:
        - gp (GP): The Gaussian process fitted to the residuals.
        - medians (dict): The posterior medians the residuals were taken at.
    """

    def __init__(self, sampler: Sampler, kernel: Kernel, noise_sd: float = None,
                 root_results_path: str = 'results/residual_gp_results'):
        if not isinstance(sampler, Sampler):
            raise TypeError('ResidualGP - sampler must be an instance of the Sampler class')
        if not sampler.sampled:
            raise Exception('ResidualGP - the sampler has not been run')
        self.sampler = sampler
        self.dependent = sampler._dependent_name()
        self.independent_variables = list(sampler.independent_variables)
        self.medians = {c: float(sampler.samples[c].median()) for c in sampler.samples.columns}

        if noise_sd is None:
            if 'sigma' in self.medians:
                noise_sd = self.medians['sigma']
            elif 'sigma' in sampler.fixed_likelihood_params:
                noise_sd = float(sampler.fixed_likelihood_params['sigma'])
            else:
                raise ValueError("ResidualGP - give noise_sd: the likelihood has no 'sigma' to take it from")
        self.noise_sd = float(noise_sd)

        name = self.dependent + '_residual'
        training = self._with_residual(sampler.training_data, name)
        testing = self._with_residual(sampler.testing_data, name)
        record = {'processed_data_name': sampler.data_processor.processed_data_name,
                  'residuals_of': os.path.relpath(sampler._instance_folder(), os.getcwd()),
                  'n_training': int(len(training)),
                  'checksum': int(pd.util.hash_pandas_object(training[[*self.independent_variables, name]], index=False).sum() % (2 ** 53))}
        data = _ResidualData(sampler.data_processor.processed_data_name, training, testing,
                             self.independent_variables, name, record)
        self.gp = GP(data, kernel, uncertainty_method='constant', uncertainty_params={'constant_error': self.noise_sd ** 2},
                     transformation=Transformation('identity'), root_results_path=root_results_path)

    def _model(self, values, points):
        params = self.sampler._row_params(values, points)
        return np.asarray(self.sampler.model_func(params, points), dtype=float) * np.ones(len(points))

    def _with_residual(self, data, name):
        data = data.reset_index(drop=True).copy()
        data[name] = data[self.dependent].to_numpy(dtype=float) - self._model(self.medians, data)
        return data

    def train(self) -> 'ResidualGP':
        """Fit the Gaussian process to the residuals (or load it, if this fit was saved before)."""
        self.gp.train()
        return self

    def predict(self, points: pd.DataFrame, n_draws: int = 200, seed: int = 0) -> pd.DataFrame:
        """
        Predict at new points.

        Args:
            - points (pd.DataFrame): The points, with a column for each independent variable.
            - n_draws (int, optional): Posterior draws used for the model's own uncertainty. Defaults to 200.
            - seed (int, optional): Seed for choosing the draws. Defaults to 0.

        Returns:
            - pd.DataFrame: One row per point: 'model' (the physical model at the posterior medians),
              'residual' (the Gaussian process's estimate of what the model leaves over), 'mean' (their sum),
              'std' (the uncertainty of the mean: the Gaussian process's, combined with the spread of the
              model across posterior draws), and 'lower' and 'upper' (mean minus and plus 1.96 std). The
              band is for the underlying value; a new measurement also carries the noise, noise_sd.
        """
        if not self.gp.trained:
            raise ValueError('ResidualGP - call train first')
        points = points.reset_index(drop=True)
        model = self._model(self.medians, points)
        residual, gp_std, _, _ = self.gp.predict(points[self.independent_variables].values)
        samples = self.sampler.samples
        rows = np.random.default_rng(seed).choice(len(samples), size=min(n_draws, len(samples)), replace=False)
        spread = np.std([self._model({c: float(samples[c].iloc[r]) for c in samples.columns}, points) for r in rows], axis=0)
        mean = model + residual
        std = np.sqrt(np.asarray(gp_std) ** 2 + spread ** 2)
        return pd.DataFrame({'model': model, 'residual': residual, 'mean': mean, 'std': std,
                             'lower': mean - 1.96 * std, 'upper': mean + 1.96 * std})

    def score(self) -> dict:
        """
        How much the Gaussian process adds, measured on the testing data the sampler held back.

        Returns:
            - dict: 'rmse_model' (the physical model alone), 'rmse_combined' (model plus Gaussian process),
              'coverage' (the share of test points within 1.96 standard deviations of the combined prediction,
              with the measurement noise included; near 0.95 if the uncertainty is honest) and 'n_test'.
              If the two errors are alike, the model's leftover is noise and the Gaussian process is not needed.
        """
        test = self.sampler.testing_data.reset_index(drop=True)
        pred = self.predict(test)
        y = test[self.dependent].to_numpy(dtype=float)
        total_sd = np.sqrt(pred['std'].to_numpy() ** 2 + self.noise_sd ** 2)
        return {'rmse_model': float(np.sqrt(np.mean((y - pred['model']) ** 2))),
                'rmse_combined': float(np.sqrt(np.mean((y - pred['mean']) ** 2))),
                'coverage': float(np.mean(np.abs(y - pred['mean']) <= 1.96 * total_sd)),
                'n_test': int(len(test))}
