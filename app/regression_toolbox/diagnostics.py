"""
Checks on a finished run: convergence numbers for every parameter, and a summary of a posterior that
has more than one mode.

Both functions work on the ``chain_samples`` table a ``Sampler`` saves (one column per parameter, plus
``chain`` and ``sample_index``), so they can be run on any saved run, including runs made before these
checks existed.
"""
import warnings

import numpy as np
import pandas as pd
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

R_HAT_LIMIT = 1.01      # Vehtari et al. (2021): above this the chains have not mixed
ESS_LIMIT = 400         # the same paper's floor for a usable estimate of a posterior mean


def _chain_array(chain_samples: pd.DataFrame, param: str) -> np.ndarray:
    """One parameter's draws as an array of shape (chains, draws)."""
    chains = sorted(chain_samples['chain'].unique())
    rows = [chain_samples.loc[chain_samples['chain'] == c].sort_values('sample_index')[param].to_numpy(dtype=float)
            for c in chains]
    n = min(len(r) for r in rows)
    return np.stack([r[:n] for r in rows])


def parameter_columns(chain_samples: pd.DataFrame) -> list:
    """The parameter columns of a chain_samples table."""
    return [c for c in chain_samples.columns if c not in ('chain', 'sample_index')]


def convergence_summary(chain_samples: pd.DataFrame, diverging=None) -> dict:
    """
    Convergence numbers for a run.

    Args:
        - chain_samples (pd.DataFrame): The sampler's chain_samples table.
        - diverging (array-like, optional): The sampler's ``diverging`` field, shape (chains, draws).

    Returns:
        - dict: ``parameters`` maps each parameter to its split R-hat (``r_hat``), effective sample size
          (``ess``) and the median of each chain (``chain_medians``); ``divergences`` is the number of
          divergent transitions (None if not recorded); ``n_chains`` and ``n_draws`` describe the run;
          ``warnings`` lists, in words, everything that looks wrong. An empty list means no check failed.
          It does not mean the answer is right: a sampler can agree with itself in the wrong place, so
          pair this with ``Sampler.recovery_check``.
    """
    params = parameter_columns(chain_samples)
    out = {'parameters': {}, 'warnings': []}
    n_chains = n_draws = 0
    for p in params:
        x = _chain_array(chain_samples, p)
        n_chains, n_draws = x.shape
        constant = bool(np.ptp(x) == 0)
        if constant or n_draws < 4:
            r_hat, ess = float('nan'), float('nan')
        else:
            r_hat = float(split_gelman_rubin(x))
            ess = float(effective_sample_size(x))
        out['parameters'][p] = {'r_hat': r_hat, 'ess': ess, 'chain_medians': [float(np.median(c)) for c in x]}
        if constant:
            out['warnings'].append(f"{p}: every draw is identical, so the sampler did not move")
        else:
            if np.isfinite(r_hat) and r_hat > R_HAT_LIMIT:
                out['warnings'].append(f"{p}: R-hat is {r_hat:.3f} (above {R_HAT_LIMIT}); the chains disagree or have not mixed")
            if np.isfinite(ess) and ess < ESS_LIMIT:
                out['warnings'].append(f"{p}: effective sample size is {ess:.0f} (below {ESS_LIMIT})")
    out['n_chains'], out['n_draws'] = int(n_chains), int(n_draws)
    if n_chains == 1:
        out['warnings'].append("only one chain was run: R-hat then compares the two halves of that chain and cannot "
                               "see a second mode; run at least three chains")
    if diverging is None:
        out['divergences'] = None
    else:
        n_div = int(np.sum(np.asarray(diverging, dtype=bool)))
        out['divergences'] = n_div
        if n_div > 0:
            out['warnings'].append(f"{n_div} divergent transitions: the sampler could not follow the posterior "
                                   f"somewhere, and estimates may be biased; try Sampler(target_accept=0.95)")
    return out


def report_convergence(summary: dict, where: str = '') -> None:
    """Raise one Python warning listing everything ``convergence_summary`` flagged. Silent if nothing was."""
    if summary['warnings']:
        head = 'Sampler - convergence checks flagged this run' + (f' ({where})' if where else '') + ':\n  - '
        warnings.warn(head + '\n  - '.join(summary['warnings']), RuntimeWarning, stacklevel=3)


def summarise_modes(chain_samples: pd.DataFrame, params: list = None, bandwidth: float = None,
                    min_weight: float = 0.02, max_points: int = 4000, seed: int = 0) -> pd.DataFrame:
    """
    Find the modes of a posterior and say how much of it each one holds.

    The draws are standardised (each parameter divided by its robust spread) and clustered with mean
    shift, which climbs the estimated density from every point and groups the points that reach the
    same peak. Unlike a mixture model it does not need the number of modes in advance and does not
    assume a mode is Gaussian. Clusters holding less than ``min_weight`` of the draws are merged into
    the nearest larger one.

    Args:
        - chain_samples (pd.DataFrame): The sampler's chain_samples table.
        - params (list, optional): The parameters to use. Defaults to all of them.
        - bandwidth (float, optional): The kernel width in standardised units. Smaller values split the
          posterior into more modes. Defaults to scikit-learn's estimate from the draws, which suits
          well-separated modes; set it by hand, and check the result against a plot, when modes overlap.
        - min_weight (float, optional): Smallest share of the draws that counts as a mode. Defaults to 0.02.
        - max_points (int, optional): Draws used to find the modes (all draws are then assigned). Defaults to 4000.
        - seed (int, optional): Seed for the subsample. Defaults to 0.

    Returns:
        - pd.DataFrame: One row per mode, largest first: ``mode`` (1, 2, ...), ``weight`` (share of all
          draws), then for each parameter its value at the peak (``<param>``) and the 5th and 95th
          percentiles of the draws in the mode (``<param>_lower``, ``<param>_upper``), and ``chains``, the
          share of the mode's draws that each chain contributed. A mode fed by a single chain means the
          chains did not mix between modes, so the weights are then not to be trusted.
    """
    from sklearn.cluster import MeanShift, estimate_bandwidth

    params = params or parameter_columns(chain_samples)
    X = chain_samples[params].to_numpy(dtype=float)
    centre = np.median(X, axis=0)
    q25, q75 = np.percentile(X, [25, 75], axis=0)
    spread = (q75 - q25) / 1.349                      # equals the standard deviation for a Gaussian
    sd = X.std(axis=0)
    spread = np.where(spread > 0, spread, np.where(sd > 0, sd, 1.0))
    Z = (X - centre) / spread

    rng = np.random.default_rng(seed)
    sub = Z if len(Z) <= max_points else Z[rng.choice(len(Z), max_points, replace=False)]
    if bandwidth is None:
        bandwidth = estimate_bandwidth(sub, quantile=0.3, random_state=seed)
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            bandwidth = 1.0
    ms = MeanShift(bandwidth=bandwidth, bin_seeding=True).fit(sub)
    centres = ms.cluster_centers_
    labels = np.argmin(((Z[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2), axis=1) if len(centres) > 1 \
        else np.zeros(len(Z), dtype=int)

    weights = np.bincount(labels, minlength=len(centres)) / len(Z)
    keep = np.where(weights >= min_weight)[0]
    if len(keep) == 0:
        keep = np.array([int(np.argmax(weights))])
    if len(keep) < len(centres):                      # fold the crumbs into the nearest mode that is kept
        kept = centres[keep]
        labels = keep[np.argmin(((Z[:, None, :] - kept[None, :, :]) ** 2).sum(axis=2), axis=1)]

    chains = sorted(chain_samples['chain'].unique())
    chain_col = chain_samples['chain'].to_numpy()
    rows = []
    for k in keep:
        member = labels == k
        row = {'weight': float(member.mean())}
        peak = centres[k] * spread + centre
        for j, p in enumerate(params):
            lo, hi = np.percentile(X[member, j], [5, 95])
            row[p], row[p + '_lower'], row[p + '_upper'] = float(peak[j]), float(lo), float(hi)
        row['chains'] = {int(c): round(float(np.mean(chain_col[member] == c)), 3) for c in chains}
        rows.append(row)
    table = pd.DataFrame(rows).sort_values('weight', ascending=False).reset_index(drop=True)
    table.insert(0, 'mode', np.arange(1, len(table) + 1))
    return table
