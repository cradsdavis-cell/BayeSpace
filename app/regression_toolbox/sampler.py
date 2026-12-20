import os
import json
import warnings
import numpyro
import jax.numpy as jnp
from data_processing.json_encoder import NumpyEncoder
import pandas as pd
import numpy as np
from jax import Array as ArrayImpl  # public type; jaxlib.xla_extension was removed in newer jaxlib
from jax import random
import jax

from regression_toolbox.model import Model
from regression_toolbox.likelihood import Likelihood
from data_processing.data_processor import DataProcessor
from data_processing.precision import warn_if_single_precision
from regression_toolbox.diagnostics import convergence_summary, report_convergence, summarise_modes


class Sampler:
    """
    A class for performing sampling using the NUTS algorithm. The Sampler class is used to generate samples from the posterior distribution of the inference parameters.

    Attributes:
        - inference_params (pd.Series): A pandas Series containing the inference parameters.
        - n_samples (int): The number of samples to draw.
        - n_chains (int): The number of chains to run in parallel.
        - p_warmup (float): The proportion of warmup samples.
        - n_warmup (int): The number of warmup samples.
        - thinning_rate (int): The thinning rate for the samples.
        - data_processor (RawDataProcessor, SimDataProcessor): The data processor object.
        - model (Model): The model object.
        - likelihood (Likelihood): The likelihood object.
        - training_data (pd.DataFrame): The training data.
        - testing_data (pd.DataFrame): The testing data.
        - data_construction (dict): The construction of the data processor.
        - model_func (callable): The model function.
        - independent_variables (list): The independent variable names of the model.
        - dependent_variable (str): The dependent variable name of the model.
        - all_model_param_names (list): All parameter names of the model.
        - fixed_model_params (pd.Series): The fixed model parameters.
        - likelihood_func (callable): The likelihood function.
        - fixed_likelihood_params (pd.Series): The fixed likelihood parameters.
        - results_path (str): The path to save the results.
        - root_results_path (str): The root path to save the results.
        - sampler_construction (dict): The construction of the sampler.
        - data_exists (bool): Flag indicating if the data exists.
        - instance (int): The instance number.
        - sampled (bool): Flag indicating if the sampler has been sampled.
        - samples (pd.DataFrame): The samples.
        - chain_samples (pd.DataFrame): The chain samples.
        - fields (dict): The fields dictionary.
        - diagnostics (dict): R-hat, effective sample size and divergences for the run, set by sample_all.
        - pooled (dict): The parameters that vary by group (Parameter.vary_by), with their group labels.

    """

    def __init__(self, inference_params: pd.Series, 
                 model: Model, 
                 likelihood:Likelihood, 
                 data_processor:DataProcessor, 
                 n_samples:int=10000, 
                 p_warmup:float=0.5, 
                 n_chains:int=1, 
                 thinning_rate:int=1, 
                 root_results_path:str='results/regression_results',
                 target_accept:float=0.8):
        """
        Initializes the Sampler class.

        Args:
            - inference_params (pd.Series): A pandas Series containing the inference parameters. Each element is a parameter object
            - model: The model object.
            - likelihood: The likelihood object.
            - data_processor: The data processor object.
            - n_samples (int, optional): The number of samples to draw. Defaults to 10000.
            - p_warmup (float, optional): The proportion of warmup samples. Defaults to 0.5.
            - n_chains (int, optional): The number of chains to run in parallel. Defaults to 1.
            - thinning_rate (int, optional): The thinning rate for the samples. Defaults to 1.
            - root_results_path (str, optional): The root path to save the results. Defaults to '/results/regression_results'.
            - target_accept (float, optional): The acceptance rate NUTS aims for. Defaults to 0.8. Raise it (0.95, 0.99) if the run reports divergent transitions: the sampler then takes smaller steps.
        """
        
        if not isinstance(inference_params, pd.Series):
            raise TypeError("Sampler - inference_params must be a pandas Series")
        if not isinstance(model, Model):
            raise TypeError("Sampler - model must be an instance of the Model class")
        if not isinstance(likelihood, Likelihood):
            raise TypeError("Sampler - likelihood must be an instance of the Likelihood class")
        if not isinstance(data_processor, DataProcessor):
            raise TypeError("Sampler - data_processor must be an instance of the DataProcessor class")
        if not isinstance(n_samples, int) and n_samples > 0:
            raise TypeError("Sampler - n_samples must be a positive integer")
        if not (isinstance(p_warmup, float) and 0 <= p_warmup <= 1) and not (isinstance(p_warmup, int) and 0 <= p_warmup <= 1):
            raise TypeError("Sampler - p_warmup must be a float or an int between 0 and 1")
        if not isinstance(n_chains, int) and n_chains > 0:
            raise TypeError("Sampler - n_chains must be a positive integer")
        if not isinstance(thinning_rate, int) and thinning_rate > 0:
            raise TypeError("Sampler - thinning_rate must be a positive integer")
        if not isinstance(root_results_path, str):
            raise TypeError("Sampler - root_results_path must be a string")
        if not isinstance(target_accept, float) or not 0 < target_accept < 1:
            raise TypeError("Sampler - target_accept must be a float between 0 and 1")
        self.target_accept = target_accept
        
        # Relative to the working directory; a leading slash is accepted for backward compatibility.
        root_results_path = os.path.join(os.getcwd(), root_results_path.lstrip('/\\'))

        self.inference_params = inference_params
        # Build every prior distribution now, outside any JAX trace. The six-mode equal-peak
        # log-normal mixture uses scipy root finding that cannot run on traced values.
        for param in self.inference_params:
            if param.prior_func is None:
                param.prior_func = param.get_prior_function()
        self.n_samples = n_samples
        self.n_chains = n_chains
        self.p_warmup = p_warmup
        self.n_warmup = int(p_warmup * n_samples)
        self.thinning_rate = thinning_rate
        
        self.data_processor = data_processor
        self.model = model
        self.likelihood = likelihood

        self.training_data, self.testing_data = data_processor.process_data()
        self.data_construction = data_processor.get_construction()
        
        self.model_func = model.get_model()
        self.independent_variables = model.independent_variables
        self.dependent_variable = model.dependent_variable
        self.all_model_param_names = model.all_param_names
        self.fixed_model_params = model.fixed_model_params

        self.likelihood_func = likelihood.get_likelihood_function()
        self.fixed_likelihood_params = likelihood.fixed_likelihood_params
       
        self.samples = None
        self.chain_samples = None
        self.fields = None
        self.diagnostics = None

        warn_if_single_precision('Sampler')
        self.pooled = self._set_up_groups()

        self.sampled = False

        self.results_path = os.path.join(root_results_path, data_processor.processed_data_name)

        os.makedirs(self.results_path, exist_ok=True)

        self.root_results_path = root_results_path
        self.sampler_construction = self.get_construction()

        self.data_exists, self.instance = self._check_data_exists()
        self._check_data_validity(self.training_data)
        self._check_data_validity(self.testing_data)

    def _dependent_name(self):
        """The dependent variable's column name (models store it as a string, older code as a one-item list)."""
        dep = self.dependent_variable
        return dep if isinstance(dep, str) else dep[0]

    def _set_up_groups(self):
        """
        For every parameter that varies by group (Parameter.vary_by), read the group labels from the
        training data and index each training row by its group.
        """
        pooled = {}
        for name in self.inference_params.index:
            param = self.inference_params[name]
            column = getattr(param, 'group_by', None)
            if column is None:
                continue
            if column not in self.training_data.columns:
                raise Exception(f"Sampler - parameter '{name}' varies by '{column}', but the data has no such column")
            labels = sorted(self.training_data[column].unique().tolist(), key=str)
            if len(labels) < 2:
                raise Exception(f"Sampler - parameter '{name}' varies by '{column}', which has only one value in the training data")
            unseen = set(self.testing_data[column].unique().tolist()) - set(labels)
            if unseen:
                raise Exception(f"Sampler - the testing data has groups of '{column}' that the training data lacks: {sorted(unseen, key=str)}")
            pooled[name] = {'column': column, 'labels': labels, 'scale': param.group_scale, 'spread': param.group_spread,
                            'index': self._group_index(self.training_data, column, labels)}
        return pooled

    @staticmethod
    def _group_index(data, column, labels):
        """Position of each row's group in the list of group labels."""
        lookup = {label: i for i, label in enumerate(labels)}
        return np.array([lookup[v] for v in data[column].tolist()], dtype=int)

    def _row_params(self, values, data=None):
        """
        The parameters as the model needs them for a set of rows. For a parameter that varies by group,
        each row gets its own group's value; rows with no group column (a prediction grid) get the
        typical value across groups.

        Args:
            - values (dict): Parameter values in real units, keyed as the samples table is: '<name>' and, for a
              parameter that varies by group, '<name>[<group>]'.
            - data (pd.DataFrame, optional): The rows. Defaults to the training data.
        """
        params = {k: values[k] for k in values.keys()}
        for name, info in self.pooled.items():
            if data is None:
                index = info['index']
            elif info['column'] in data.columns:
                index = self._group_index(data, info['column'], info['labels'])
            else:
                continue
            by_group = jnp.stack([jnp.asarray(values[f"{name}[{label}]"]) for label in info['labels']])
            params[name] = by_group[index]
        return params

    def get_construction(self):
        """
        Get the construction of the sampler. The conctruction parameters includes all of the config information used to construct the sampler object. It includes:
            - inference_params: The inference parameters.
            - model: The construction of the model object.
            - likelihood: The construction of the likelihood object.
            - data_processor: The construction of the data processor object.
            - n_samples: The number of samples to draw.
            - n_chains: The number of chains to run in parallel.
            - thinning_rate: The thinning rate for the samples.
            - p_warmup: The proportion of warmup samples.
        """
        construction = {
            'inference_params': [param.get_construction() for param in self.inference_params],
            'model': self.model.get_construction(),
            'likelihood': self.likelihood.get_construction(),
            'data_processor': self.data_processor.get_construction(),
            'n_samples': self.n_samples,
            'n_chains': self.n_chains,
            'thinning_rate': self.thinning_rate,
            'p_warmup': self.p_warmup,
        }
        if self.target_accept != 0.8:
            # only recorded when changed, so runs saved before the option existed still match their record
            construction['target_accept'] = self.target_accept
        return construction

    def _save_samples(self, samples, chain_samples, fields):
        """
        Save the samples, chain samples, and fields to disk.

        Args:
            - samples (pd.DataFrame): The samples.
            - chain_samples (pd.DataFrame): The chain samples.
            - fields (dict): The fields dictionary.
        """
        instance_folder = os.path.join(self.results_path, f'instance_{self.instance}')
        os.makedirs(instance_folder, exist_ok=True)
        samples.to_csv(os.path.join(instance_folder, 'samples.csv'))
        chain_samples.to_csv(os.path.join(instance_folder, 'chain_samples.csv'))

        
        with open(os.path.join(instance_folder, 'fields.json'), 'w') as fp:
            json.dump(fields, fp, cls=NumpyEncoder, separators=(', ',': '), indent=4)
        
        with open(os.path.join(instance_folder, 'sampler_construction.json'), "w") as fp:
            json.dump(self.sampler_construction,fp, cls=NumpyEncoder, separators=(', ',': '), indent=4)

        print('Samples saved to ' + instance_folder)

    def _load_samples(self):
        """
        Load the samples, chain samples, and fields from disk.

        """
        instance_folder = os.path.join(self.results_path, f'instance_{self.instance}')
        try:
            samples = pd.read_csv(os.path.join(instance_folder, 'samples.csv'))
        except:
            raise FileNotFoundError('Sampler - samples.csv not found')
        try:
            chain_samples = pd.read_csv(os.path.join(instance_folder, 'chain_samples.csv'))
        except:
            raise FileNotFoundError('Sampler - chain_samples.csv not found')
        try:
            with open(os.path.join(instance_folder, 'fields.json'), 'r') as f:
                fields = json.load(f)
        except:
            raise FileNotFoundError('Sampler - fields.json not found')
        
        if 'Unnamed: 0' in samples.columns:
            samples = samples.drop(columns=['Unnamed: 0'])
        if 'Unnamed: 0' in chain_samples.columns:
            chain_samples = chain_samples.drop(columns=['Unnamed: 0'])

        print('Samples loaded from ' + instance_folder)
        
        return samples, chain_samples, fields

    def _check_data_validity(self, data):
        """
        Check the validity of the data.

        Args:
            - data: The data to check.

        """
        if data.isnull().values.any():
            raise Exception('Sampler - Data contains missing values!')

        if not set(self.independent_variables).issubset(data.columns):
            raise Exception('Sampler - Data does not contain all independent variables of the model!')
        if not set([self.dependent_variable]).issubset(data.columns):
            raise Exception('Sampler - Data does not contain all dependent variables of the model!')

    def sample_one(self):
        """
        Sample one set of parameters. This function is used by the MCMC sampler to generate samples from the posterior distribution. The sampler itterated through this function to generate the samples.

        """
        current_params_sample = {}
        for param_ind in self.inference_params.index:
            sample = self.inference_params[param_ind].sample_param()
            # 'order' is the parameter's order of magnitude: the prior is set in units of 10**order.
            # (Up to v0.2.0 a negative draw was passed to the model unscaled, while the saved samples were scaled.)
            current_params_sample[param_ind] = sample * 10.0 ** self.inference_params[param_ind].order
        current_params_sample = self._format_params(current_params_sample)

        for name, info in self.pooled.items():
            # partial pooling, non-centred: the prior on the parameter is the prior on its typical value,
            # each group gets a standard-normal offset, and the between-group spread is inferred
            typical = current_params_sample[name]
            spread = numpyro.sample(f'{name}_spread', numpyro.distributions.HalfNormal(info['spread']))
            with numpyro.plate(f'{name}_groups', len(info['labels'])):
                offset = numpyro.sample(f'{name}_offset', numpyro.distributions.Normal(0.0, 1.0))
            if info['scale'] == 'log':
                by_group = typical * jnp.exp(spread * offset)
            else:
                by_group = typical + spread * 10.0 ** self.inference_params[name].order * offset
            by_group = numpyro.deterministic(f'{name}_by_group', by_group)
            current_params_sample[name] = by_group[info['index']]

        mu = self.model_func(current_params_sample, self.training_data)
        mu = jnp.where(jnp.isinf(-1*mu), -1e20, mu)

        mu = numpyro.deterministic('mu', mu)
        observed = jnp.array(self.training_data[self._dependent_name()].values)
        with numpyro.plate('data', observed.shape[0]):
            numpyro.sample('obs', self.likelihood_func(mu, current_params_sample), obs=observed)

    def _safe_exponentiation(self, base, exponent):
        """
        Use logarithms to handle large exponents safely

        Returns:
            - float: The result of the exponentiation.

        """
        res = jnp.exp(jnp.log(base) + exponent * jnp.log(10))
        return res

    def sample_all(self, rng_key=random.PRNGKey(0), resample: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        """
        Sample all sets of parameters. This function is used to generate all samples from the posterior distribution.

        Args:
            - rng_key: The random number generator key.

        Returns:
            - pd.DataFrame: The samples.
            - pd.DataFrame: The chain samples.
            - dict: The fields dictionary.
        """
        if resample or not self.data_exists:
            kernel = numpyro.infer.NUTS(self.sample_one, target_accept_prob=self.target_accept)
            # parallel chains need one JAX device per chain; with fewer, NumPyro falls back to sequential
            # chains with a warning, so choose sequential up front (same draws, no warning)
            chain_method = 'parallel' if jax.local_device_count() >= self.n_chains else 'sequential'
            mcmc = numpyro.infer.MCMC(kernel, num_warmup=self.n_warmup, num_samples=self.n_samples, num_chains=self.n_chains, thinning=self.thinning_rate, chain_method=chain_method)
            with numpyro.validation_enabled():
                mcmc.run(rng_key=rng_key)
            samples = mcmc.get_samples(group_by_chain=True)
            fields = mcmc.get_extra_fields(group_by_chain=True)
            fields = self._convert_arrays_to_lists(fields)
            samples, chain_samples = self._format_samples(samples)
            self._save_samples(samples, chain_samples, fields)
            self.samples, self.chain_samples, self.fields = samples, chain_samples, fields, 
        else:
            self.samples, self.chain_samples, self.fields = self._load_samples()
        self.sampled = True
        self.diagnostics = self.diagnose()
        report_convergence(self.diagnostics, os.path.join(self.results_path, f'instance_{self.instance}'))
        return self.samples, self.chain_samples, self.fields

    def _instance_folder(self):
        return os.path.join(self.results_path, f'instance_{self.instance}')

    def _require_sampled(self):
        if not self.sampled:
            raise Exception('Sampler - run sample_all first')

    def diagnose(self) -> dict:
        """
        Convergence checks for the run: split R-hat and effective sample size for every parameter, each
        chain's median, and the number of divergent transitions. Saved as diagnostics.json beside the
        samples. sample_all runs this and raises a warning listing anything that failed; a run saved by
        an earlier version is checked when it is loaded.

        Returns:
            - dict: See regression_toolbox.diagnostics.convergence_summary.
        """
        self._require_sampled()
        diverging = self.fields.get('diverging') if isinstance(self.fields, dict) else None
        summary = convergence_summary(self.chain_samples, diverging)
        with open(os.path.join(self._instance_folder(), 'diagnostics.json'), 'w') as fp:
            json.dump(summary, fp, cls=NumpyEncoder, separators=(', ', ': '), indent=4)
        return summary

    def summarise_modes(self, params: list = None, bandwidth: float = None, min_weight: float = 0.02) -> pd.DataFrame:
        """
        The modes of the posterior and how much of it each holds: one row per mode with its weight, the
        value of each parameter at the peak, a 90 percent range within the mode, and how much of the mode
        each chain supplied. Saved as modes.csv beside the samples. Use it when the posterior has more
        than one peak, where a single median and interval describe a place no draw came from.

        Args:
            - params (list, optional): The parameters to use. Defaults to all of them.
            - bandwidth (float, optional): The kernel width in standardised units; smaller splits more.
            - min_weight (float, optional): Smallest share of the draws that counts as a mode. Defaults to 0.02.

        Returns:
            - pd.DataFrame: See regression_toolbox.diagnostics.summarise_modes.
        """
        self._require_sampled()
        table = summarise_modes(self.chain_samples, params=params, bandwidth=bandwidth, min_weight=min_weight)
        table.to_csv(os.path.join(self._instance_folder(), 'modes.csv'), index=False)
        return table

    def _draws(self):
        """The samples as a dict of arrays, chain after chain, with the number of chains and of draws per chain."""
        ordered = self.chain_samples.sort_values(['chain', 'sample_index'])
        n_chains = int(ordered['chain'].nunique())
        n_draws = int(len(ordered) // n_chains)
        draws = {c: jnp.asarray(ordered[c].to_numpy(dtype=float)) for c in ordered.columns if c not in ('chain', 'sample_index')}
        return draws, n_chains, n_draws

    def pointwise(self, data: pd.DataFrame = None, predictive: bool = False, seed: int = 0, batch_size: int = 500):
        """
        The log-likelihood of every data point under every posterior draw, and optionally one simulated
        data set per draw. These are what leave-one-out cross-validation and posterior predictive checks
        are computed from.

        Args:
            - data (pd.DataFrame, optional): The rows to evaluate. Defaults to the training data.
            - predictive (bool, optional): Also return simulated data. Defaults to False.
            - seed (int, optional): Seed for the simulated data. Defaults to 0.
            - batch_size (int, optional): Draws evaluated at once. Defaults to 500.

        Returns:
            - np.ndarray: Log-likelihood, shape (chains, draws, rows).
            - np.ndarray: Simulated data of the same shape (only if predictive is True).
        """
        self._require_sampled()
        data = self.training_data if data is None else data
        observed = jnp.array(data[self._dependent_name()].values)
        draws, n_chains, n_draws = self._draws()
        keys = random.split(random.PRNGKey(seed), n_chains * n_draws)

        def one(args):
            draw, key = args
            params = self._row_params(draw, data)
            mu = self.model_func(params, data)
            mu = jnp.where(jnp.isinf(-1*mu), -1e20, mu)
            dist = self.likelihood_func(mu, params)
            log_lik = jnp.broadcast_to(dist.log_prob(observed), observed.shape)
            if predictive:
                return log_lik, jnp.broadcast_to(dist.sample(key), observed.shape)
            return log_lik

        out = jax.lax.map(one, (draws, keys), batch_size=batch_size)
        shape = (n_chains, n_draws, observed.shape[0])
        if predictive:
            return np.asarray(out[0]).reshape(shape), np.asarray(out[1]).reshape(shape)
        return np.asarray(out).reshape(shape)

    def to_arviz(self, log_likelihood: bool = True, posterior_predictive: bool = True, seed: int = 0):
        """
        The run as an ArviZ object, for everything ArviZ offers on top of BayeSpace: leave-one-out
        cross-validation (az.loo), model comparison (az.compare), posterior predictive checks and its
        plots. Needs ArviZ: pip install "bayespace[arviz]".

        Args:
            - log_likelihood (bool, optional): Include the pointwise log-likelihood (needed for az.loo). Defaults to True.
            - posterior_predictive (bool, optional): Include one simulated data set per draw. Defaults to True.
            - seed (int, optional): Seed for the simulated data. Defaults to 0.

        Returns:
            - The ArviZ data object (InferenceData before ArviZ 1.0, a DataTree from 1.0), with groups
              posterior, sample_stats, observed_data and, if asked for, log_likelihood and posterior_predictive.
              Parameters are in real units, named as in the samples table.
        """
        self._require_sampled()
        try:
            import arviz as az
        except ImportError as e:
            raise ImportError('Sampler - to_arviz needs ArviZ: pip install "bayespace[arviz]"') from e
        draws, n_chains, n_draws = self._draws()
        name = self._dependent_name()
        groups = {'posterior': {k: np.asarray(v).reshape(n_chains, n_draws) for k, v in draws.items()},
                  'observed_data': {name: self.training_data[name].to_numpy(dtype=float)}}
        diverging = self.fields.get('diverging') if isinstance(self.fields, dict) else None
        if diverging is not None and np.asarray(diverging).shape == (n_chains, n_draws):
            groups['sample_stats'] = {'diverging': np.asarray(diverging, dtype=bool)}
        if log_likelihood or posterior_predictive:
            log_lik, simulated = self.pointwise(predictive=True, seed=seed)
            if log_likelihood:
                groups['log_likelihood'] = {name: log_lik}
            if posterior_predictive:
                groups['posterior_predictive'] = {name: simulated}
        dims = {name: ['obs_id']}
        coords = {'obs_id': np.arange(len(self.training_data))}
        if int(az.__version__.split('.')[0]) >= 1:
            return az.from_dict(groups, coords=coords, dims=dims)
        return az.from_dict(coords=coords, dims=dims, **groups)

    def recovery_check(self, truth: dict = None, n_repeats: int = 1, interval: float = 0.9, seed: int = 0,
                       n_samples: int = None) -> dict:
        """
        Tests whether this model, with these priors and this much data, can find its own parameters.
        Data is simulated from the fitted model at known parameter values (at the same inputs as the
        training data, with noise drawn from the likelihood), the model is fitted to it again, and the
        known values are compared with what comes back. If they do not come back, the estimates from the
        real data should not be trusted either, however well the chains agree with each other.

        Args:
            - truth (dict, optional): The parameter values to simulate from, keyed as the samples table is.
              Defaults to the posterior medians. Pass the values of one mode (from summarise_modes) when the
              posterior has several, since the median can then fall between them.
            - n_repeats (int, optional): Number of simulated data sets. Defaults to 1. An interval at 90 percent
              misses a true value one time in ten by chance, so one miss in one repeat is weak evidence;
              use more repeats to tell a real failure from bad luck.
            - interval (float, optional): The central posterior interval the known value should fall in. Defaults to 0.9.
            - seed (int, optional): Seed for the simulated data and the refits. Defaults to 0.
            - n_samples (int, optional): Samples per refit. Defaults to this sampler's n_samples.

        Returns:
            - dict: For each parameter the known value, and per repeat the recovered median, interval and
              whether the interval covers the known value ('covered'), with 'coverage' the share of repeats
              that do; 'refit_warnings' holds the convergence warnings of the refits; 'recovered' is True if
              every parameter was covered in every repeat. Saved as recovery_check.json beside the samples.
        """
        from data_processing.frame_data_processor import DataFrameProcessor
        self._require_sampled()
        columns = [c for c in self.samples.columns]
        medians = self.samples.median()
        truth = {c: float(truth[c]) if truth is not None and c in truth else float(medians[c]) for c in columns}
        name = self._dependent_name()
        true_values = {c: jnp.asarray(v) for c, v in truth.items()}
        params = self._row_params(true_values)
        mu = self.model_func(params, self.training_data)
        dist = self.likelihood_func(mu, params)
        root = os.path.relpath(os.path.join(self._instance_folder(), 'recovery_check'), os.getcwd())
        lower_q, upper_q = (1 - interval) / 2, 1 - (1 - interval) / 2

        result = {'interval': interval, 'n_repeats': n_repeats, 'refit_warnings': [],
                  'parameters': {c: {'truth': truth[c], 'median': [], 'lower': [], 'upper': [], 'covered': []} for c in columns}}
        for r in range(n_repeats):
            simulated = np.asarray(jnp.broadcast_to(dist.sample(random.PRNGKey(seed + r)), (len(self.training_data),)))
            data = self.training_data.reset_index(drop=True).copy()
            data[name] = simulated
            processor = DataFrameProcessor(f'repeat_{r + 1}', data, self.independent_variables, name, train_test_split=1.0)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                refit = Sampler(self.inference_params, self.model, self.likelihood, processor,
                                n_samples=n_samples or self.n_samples, p_warmup=self.p_warmup, n_chains=self.n_chains,
                                thinning_rate=self.thinning_rate, root_results_path=root, target_accept=self.target_accept)
                samples, _, _ = refit.sample_all(rng_key=random.PRNGKey(seed + 1000 + r))
            result['refit_warnings'] += [f'repeat {r + 1}: {w.message}' for w in caught if issubclass(w.category, RuntimeWarning)]
            for c in columns:
                lo, med, hi = (float(samples[c].quantile(q)) for q in (lower_q, 0.5, upper_q))
                entry = result['parameters'][c]
                entry['median'].append(med); entry['lower'].append(lo); entry['upper'].append(hi)
                entry['covered'].append(bool(lo <= truth[c] <= hi))
        for c in columns:
            result['parameters'][c]['coverage'] = float(np.mean(result['parameters'][c]['covered']))
        result['recovered'] = bool(all(all(result['parameters'][c]['covered']) for c in columns))
        with open(os.path.join(self._instance_folder(), 'recovery_check.json'), 'w') as fp:
            json.dump(result, fp, cls=NumpyEncoder, separators=(', ', ': '), indent=4)
        return result
  
    def _format_samples(self, samples):
        """
        Format the samples.

        Args:
            - samples (dict): The unformatted samples.
        
        """

        chain_new_samples = pd.DataFrame({}, dtype='float64')
        for param in self.inference_params.index:

            if '_and_' in param:

                sub_params = param.split('_and_')
                for i in range(len(sub_params)):
                    chain_array = np.array([])
                    chain_new_samples_array = np.array([])
                    sample_index_array = np.array([])

                    sub_param = sub_params[i]
                    sample_chains = samples[param][:,:,i]
                    chains = range(sample_chains.shape[0])
                
                    for chain in chains:
                        chain_new_samples_array = np.concatenate((chain_new_samples_array, sample_chains[chain]))
                        chain_array = np.concatenate((chain_array, (chain+1)*np.ones(sample_chains[chain].shape)))
                        sample_index_array = np.concatenate((sample_index_array, np.array(range(sample_chains.shape[1]))+1))
                    
                    chain_new_samples[sub_param] = chain_new_samples_array
                    chain_new_samples[sub_param]=chain_new_samples[sub_param]*10**self.inference_params[param].order
            else:
                chain_array = np.array([])
                chain_new_samples_array = np.array([])
                sample_index_array = np.array([])
                sample_chains = np.array(samples[param])
                chains = range(sample_chains.shape[0])
                
                for chain in chains:
                    a = sample_chains[chain]
                    chain_new_samples_array = np.concatenate((chain_new_samples_array, sample_chains[chain]))
                    chain_array = np.concatenate((chain_array, (chain+1)*np.ones(sample_chains[chain].shape)))
                    sample_index_array = np.concatenate((sample_index_array, np.array(range(sample_chains.shape[1]))+1))
                
                chain_new_samples[param] = chain_new_samples_array
                chain_new_samples[param]=chain_new_samples[param]*10**self.inference_params[param].order
        
        for name, info in self.pooled.items():
            # a parameter that varies by group: its between-group spread, then its value in each group
            spread = np.asarray(samples[f'{name}_spread']).reshape(-1)
            if info['scale'] == 'linear':
                spread = spread * 10.0 ** self.inference_params[name].order
            chain_new_samples[f'{name}_spread'] = spread
            by_group = np.asarray(samples[f'{name}_by_group'])
            for g, label in enumerate(info['labels']):
                chain_new_samples[f'{name}[{label}]'] = by_group[:, :, g].reshape(-1)

        chain_new_samples['chain'] = chain_array
        chain_new_samples['sample_index'] = sample_index_array

        formatted_samples = chain_new_samples.sort_values(['sample_index']).reset_index().drop(columns=['chain', 'sample_index','index'])

        return formatted_samples, chain_new_samples

    def _format_params(self, current_params_sample):
        """
        Format the current parameter samples.

        Args:
            - current_params_sample: The current parameter samples.

        """
        formatted_current_params_sample = {}
        for param_ind in self.inference_params.index:
            if '_and_' in param_ind:
                names = param_ind.split('_and_')
                for i in range(len(names)):
                    temp = current_params_sample[param_ind]
                    formatted_current_params_sample[names[i]] = temp[i]
            else:
                formatted_current_params_sample[param_ind] = current_params_sample[param_ind]
        return formatted_current_params_sample

    def _check_data_exists(self):
        """
        Check if the data exists.

        Returns:
            bool: Flag indicating if the data exists.
            int: The instance number where the data is to be saved if the data does not exist. Or the instance number where the data is saved if the data exists.
        """

        data_exists = False
        if not os.path.exists(self.results_path):
            return False, 1
        instance_folders = os.listdir(self.results_path)
        for instance_folder in os.listdir(self.results_path):
            folder_path = self.results_path + '/' + instance_folder
            if not os.path.exists(folder_path + '/sampler_construction.json'):
                continue
            with open(folder_path + '/sampler_construction.json') as f:
                instance_hyperparams = json.load(f)
            if self._convert_arrays_to_lists(self.get_construction()) == instance_hyperparams:
                data_exists = True
                instance = int(instance_folder.split('_')[1])
        if not data_exists:
            instances = [int(folder.split('_')[1]) for folder in instance_folders]
            instance = 1 if len(instances) == 0 else min(i for i in range(1, max(instances) + 2) if i not in instances)
        return data_exists, instance
    
    def _convert_arrays_to_lists(self, obj):
        """
        Utility function which recursively converts NumPy arrays to lists within a dictionary.

        Args:
            - obj (dict or list or np.ndarray): The input object to convert.

        Returns:
            - dict or list or list: The converted object with NumPy arrays replaced by lists.
        """
        if isinstance(obj, dict):
            # If the object is a dictionary, convert arrays within its values
            return {k: self._convert_arrays_to_lists(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            # If the object is a list, convert arrays within its elements
            return [self._convert_arrays_to_lists(elem) for elem in obj]
        elif isinstance(obj, np.ndarray):
            # If the object is a NumPy array, convert it to a list
            return obj.tolist()
        elif isinstance(obj, ArrayImpl):
            return np.asarray(obj).tolist()
        else:
            # If the object is neither a dictionary, list, nor NumPy array, return it unchanged
            return obj
