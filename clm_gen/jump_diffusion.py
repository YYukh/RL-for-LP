"""Merton hourly returns: empirical-CF minimum distance and exact Poisson events.

ECF: Feuerverger & McDunnough (1981), JRSS B 43, 20–27.
Simulation: Glasserman, Monte Carlo Methods in Financial Engineering, §3.5.
"""

import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import least_squares
from scipy.special import ndtr

HOURS_PER_YEAR = 365 * 24


def estimate_jump_returns(returns):
    """The same ECF estimator on observed consecutive train-hour returns, without joining gaps."""
    returns = np.asarray(returns, dtype=float)
    if len(returns) < 2 or not np.isfinite(returns).all():
        raise ValueError('At least two finite train-hour returns are required.')
    location, scale = returns.mean(), returns.std()
    if scale == 0:
        return dict(drift=location * HOURS_PER_YEAR, sigma=0., intensity=0., jump_mean=0., jump_sigma=0.,
                    fit_loss=0., gbm_loss=0., converged=True, jacobian_rank=0,
                    train_steps=len(returns), expected_train_jumps=0., negative_jump_probability=np.nan)
    y = (returns - location) / scale
    nodes, weights = hermgauss(64)
    weights = weights[nodes > 0]
    u = nodes[nodes > 0]
    root_weight = np.sqrt(weights / weights.sum())
    empirical = np.exp(1j * y[:, None] * u).mean(axis=0)

    def value_and_jacobian(parameters):
        drift, sd, rate, mean, jump_sd = parameters
        mark = np.exp(1j * u * mean - .5 * (u * jump_sd)**2)
        value = np.exp(1j * u * drift - .5 * (u * sd)**2 + rate * (mark - 1))
        derivative = value[:, None] * np.column_stack([
            1j * u, -sd * u**2, mark - 1, rate * 1j * u * mark, -rate * jump_sd * u**2 * mark,
        ])
        return value, derivative

    def residual(parameters):
        error = (value_and_jacobian(parameters)[0] - empirical) * root_weight
        return np.r_[error.real, error.imag]

    def jacobian(parameters):
        derivative = value_and_jacobian(parameters)[1] * root_weight[:, None]
        return np.r_[derivative.real, derivative.imag]

    null = least_squares(lambda p: residual([*p, 0., 0., 0.]), [0., 1.],
                         jac=lambda p: jacobian([*p, 0., 0., 0.])[:, :2],
                         bounds=([-np.inf, 0.], np.inf))
    best = np.r_[null.x, 0., 0., 0.]
    best_loss = gbm_loss = float(np.sum(residual(best)**2))
    converged = bool(null.success)
    # Tail moments initialize the optimizer; no return is classified as a historical jump.
    for probability in [.01, .05, .1]:
        for side in [-1, 0, 1]:
            score = np.abs(y) if side == 0 else side * y
            tail = y[score >= np.quantile(score, 1 - probability)]
            rate, mean, jump_sd = len(tail) / len(y), tail.mean(), tail.std()
            sd = np.sqrt(max(1 - rate * np.mean(tail**2), np.finfo(float).eps))
            fit = least_squares(residual, [-rate * mean, sd, rate, mean, jump_sd], jac=jacobian,
                                bounds=([-np.inf, 0., 0., -np.inf, 0.], np.inf),
                                max_nfev=2000, ftol=1e-11, xtol=1e-11, gtol=1e-11)
            loss = float(fit.fun @ fit.fun)
            if fit.success and loss < best_loss:
                best, best_loss, converged = fit.x, loss, True
    if not converged:
        raise RuntimeError('Hourly jump-model ECF estimation did not converge.')
    b, sd, rate, mean, jump_sd = best
    sigma, intensity = sd * scale * np.sqrt(HOURS_PER_YEAR), rate * HOURS_PER_YEAR
    mean, jump_sd = mean * scale, jump_sd * scale
    drift = (location + b * scale) * HOURS_PER_YEAR + sigma**2 / 2 + intensity * np.expm1(mean + jump_sd**2 / 2)
    rank = int(np.linalg.matrix_rank(jacobian(best)))
    negative = ndtr(-mean / jump_sd) if jump_sd > 0 else float(mean < 0)
    return dict(drift=float(drift), sigma=float(sigma), intensity=float(intensity),
                jump_mean=float(mean), jump_sigma=float(jump_sd), fit_loss=best_loss, gbm_loss=gbm_loss,
                converged=converged, jacobian_rank=rank, train_steps=len(returns),
                expected_train_jumps=float(rate * len(returns)),
                negative_jump_probability=float(negative) if intensity > 0 else np.nan)


def sample_jumps(steps, parameters, rng):
    """Unconditional Poisson count; continuous event times in hours and normal log marks."""
    count = rng.poisson(parameters['intensity'] * steps / HOURS_PER_YEAR)
    times = np.sort(rng.uniform(0., steps, count))
    marks = rng.normal(parameters['jump_mean'], parameters['jump_sigma'], count)
    return np.column_stack([times, marks])


def close_return_counts(prices, sigma):
    """Histogram counts at 0.2 train-hour sigma resolution, including all tails."""
    values = np.asarray(prices)
    returns = values[1:] / values[:-1] - 1
    bins, counts = np.unique(np.floor(returns / (sigma / np.sqrt(HOURS_PER_YEAR)) / .2).astype(int),
                             return_counts=True)
    return pd.Series(counts, index=bins)


def close_return_metrics(frame):
    """Observable hourly changes; include diffusion and all jumps in that hour."""
    returns = frame.price.to_numpy()[1:] / frame.price.to_numpy()[:-1] - 1
    low, high = np.quantile(returns, [.01, .99])
    return dict(min_close_return=float(returns.min()), max_close_return=float(returns.max()),
                close_return_q01=float(low), close_return_q99=float(high))


def jump_metrics(frame, attributes=None):
    attributes = frame.attrs if attributes is None else attributes
    events = np.asarray(attributes.get('jump_events', ()), dtype=float).reshape(-1, 2)
    marks = events[:, 1]
    sizes = np.expm1(marks)
    return dict(**close_return_metrics(frame), jump_count=len(marks), has_jumps=bool(len(marks)),
                positive_jumps=int((marks > 0).sum()), negative_jumps=int((marks < 0).sum()),
                mean_jump=float(sizes.mean()) if len(sizes) else np.nan,
                max_up_jump=float(sizes[sizes > 0].max()) if (sizes > 0).any() else np.nan,
                max_down_jump=float(sizes[sizes < 0].min()) if (sizes < 0).any() else np.nan,
                expected_jump_count=attributes.get('jump_intensity', 0.) * (len(frame) - 1) / HOURS_PER_YEAR)

