"""SB3 normalization with fixed units for clocks, shares and missing-value flags."""

import numpy as np
from stable_baselines3.common.vec_env import VecNormalize


class StructuredNormalize(VecNormalize):
    @classmethod
    def from_running(cls, vector, names=None, horizon=None, decision_every=None, previous=None):
        # Keep SB3's buffers/statistics and its live environments without resetting them.
        result = object.__new__(cls)
        result.__dict__ = vector.__dict__.copy()
        result.clip_obs = 10.  # SB3's ordinary default, previously disabled in this project.
        if previous is not None:
            result.fixed_units = previous.fixed_units.copy()
        else:
            units = {'since_reset': horizon / decision_every,
                     'steps_since_reset': horizon, 'steps_outside': horizon}
            units.update(dict.fromkeys(['events_left', 'until_planned', 'tau', 'cash_share',
                'liquidity_share', 'time_remaining', 'in_range', 'in_range_share', 'reset_frequency'], 1.))
            result.fixed_units = np.array([1. if name.startswith('missing:') else units.get(name, 0.)
                                           for name in names])
        result.fixed_columns = np.flatnonzero(result.fixed_units)
        return result

    def _normalize_obs(self, obs, obs_rms):
        result = super()._normalize_obs(obs, obs_rms)
        columns = self.fixed_columns
        result[..., columns] = obs[..., columns] / self.fixed_units[columns]
        return result

    def _unnormalize_obs(self, obs, obs_rms):
        result = super()._unnormalize_obs(obs, obs_rms)
        columns = self.fixed_columns
        result[..., columns] = obs[..., columns] * self.fixed_units[columns]
        return result


def resume(model, vector, previous):
    """Preserve the same transform when the final live environment group shrinks."""
    if isinstance(previous, StructuredNormalize):
        vector = StructuredNormalize.from_running(vector, previous=previous)
        model.set_env(vector, force_reset=False)
        model._last_obs = vector.normalize_obs(vector.old_obs)
    return model, vector
