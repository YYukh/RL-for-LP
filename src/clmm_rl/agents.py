"""SB3 agents with a compulsory initial OPEN and ordinary HOLD/RESET thereafter."""

from io import BytesIO
import random

import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib import MaskablePPO


class OpeningDQN(DQN):
    """Mask action selection; optimization and replay remain the stock SB3 DQN.

    Every nonterminal successor already has a position, so all its actions are
    valid. The ordinary SB3 Bellman target needs no extra masking.
    """

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "exploration_schedule"]

    @classmethod
    def load(cls, path, env=None, device="auto", custom_objects=None,
             print_system_info=False, force_reset=True, **kwargs):
        # SB3 rebuilds this schedule in _setup_model. Older archives stored a
        # training callback here that references the original module name.
        replacements = {"exploration_schedule": None, **(custom_objects or {})}
        return super().load(path, env, device, replacements, print_system_info, force_reset, **kwargs)

    def predict(self, observation, state=None, episode_start=None, deterministic=False, action_masks=None):
        if action_masks is None:
            raise ValueError('Pass LPEnv.action_masks() when predicting an action.')
        if self.policy.training:
            self.policy.set_training_mode(False)
        tensor, vectorized = self.policy.obs_to_tensor(observation)
        mask = np.atleast_2d(np.asarray(action_masks, dtype=bool))
        if mask.shape != (tensor.shape[0], self.action_space.n) or not mask.any(axis=1).all():
            raise ValueError('Each observation needs a mask with at least one valid action.')
        if not deterministic and np.random.rand() < self.exploration_rate:
            actions = np.array([np.random.choice(np.flatnonzero(row)) for row in mask])
        else:
            with torch.no_grad():
                values = self.q_net(tensor)
                values = values.masked_fill(~torch.as_tensor(mask, device=values.device), -torch.inf)
                actions = values.argmax(dim=1).cpu().numpy()
        return actions if vectorized else actions.squeeze(axis=0), state

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        mask = np.asarray(self.env.env_method('action_masks'), dtype=bool)
        if self.num_timesteps < learning_starts:
            actions = np.array([np.random.choice(np.flatnonzero(row)) for row in mask])
        else:
            actions, _ = self.predict(self._last_obs, action_masks=mask)
        return actions, actions

ALGORITHMS = {'DQN': OpeningDQN, 'PPO': MaskablePPO}


class LPVector(DummyVecEnv):
    """SB3's step order, with copies tailored to our scalar LP metadata."""
    def __init__(self, factories):
        super().__init__(factories)
        self.positions = [e.unwrapped for e in self.envs]

    def step_wait(self):
        for i, environment in enumerate(self.envs):
            obs, self.buf_rews[i], terminated, truncated, info = environment.step(self.actions[i])
            self.buf_dones[i] = terminated or truncated
            info['TimeLimit.truncated'] = truncated and not terminated
            if self.buf_dones[i]:
                info['terminal_observation'] = obs.copy()
                if 'episode' in info:
                    info['episode'] = info['episode'].copy()
                obs, self.reset_infos[i] = environment.reset()
            self.buf_infos[i] = info
            self.buf_obs[None][i] = obs
        return (self.buf_obs[None].copy(), self.buf_rews.copy(), self.buf_dones.copy(),
                [info.copy() for info in self.buf_infos])

    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name == 'action_masks' and not args and not kwargs:
            ids = self._get_indices(indices)
            return [self.positions[i].action_masks() for i in ids]
        return super().env_method(method_name, *args, indices=indices, **kwargs)


class ReplayArchive:
    """Keep DQN's existing experience when the final group uses fewer environments."""
    def __init__(self, current, previous):
        self.current, self.previous = current, previous

    def __getattr__(self, name):
        return getattr(self.current, name)

    def sample(self, batch_size, env=None):
        buffers = [b for b in [*self.previous, self.current] if b.size()]
        weights = np.array([b.size() * b.n_envs for b in buffers], dtype=float)
        counts = np.random.multinomial(batch_size, weights / weights.sum())
        samples = [b.sample(int(n), env=env) for b, n in zip(buffers, counts) if n]
        return type(samples[0])(*(None if values[0] is None else torch.cat(values)
                                  for values in zip(*samples)))


def training_vector(environments, previous=None, indices=None):
    vector = VecNormalize(LPVector([lambda e=e: e for e in environments]),
                          norm_obs=True, norm_reward=False, clip_obs=np.inf)
    if previous is not None:
        vector.obs_rms, vector.ret_rms = previous.obs_rms, previous.ret_rms
        vector.returns = previous.returns[indices].copy()
        vector.old_obs = previous.old_obs[indices].copy()
        vector.old_reward = previous.old_reward[indices].copy()
    return vector


def remaining_environments(model, vector, indices):
    """Resume live positions through SB3's supported save/load API for a new env count."""
    environments = [vector.venv.envs[i] for i in indices]
    resumed = training_vector(environments, vector, indices)
    state = BytesIO()
    model.save(state)
    state.seek(0)
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    loaded = type(model).load(state, env=resumed, device=model.device, force_reset=False)
    random.setstate(rng[0])
    np.random.set_state(rng[1])
    torch.set_rng_state(rng[2])
    # A callback stops collection before SB3 updates its last-observation fields.
    loaded._last_obs = vector.normalize_obs(vector.old_obs)[indices].copy()
    loaded._last_episode_starts = vector.venv.buf_dones[indices].copy()
    if hasattr(model, '_last_original_obs') and model._last_original_obs is not None:
        loaded._last_original_obs = vector.old_obs[indices].copy()
    # Schedules continue to reference the shared count of completed episodes.
    loaded.lr_schedule = model.lr_schedule
    if hasattr(model, 'replay_buffer'):
        replay = model.replay_buffer
        previous = [*replay.previous, replay.current] if isinstance(replay, ReplayArchive) else [replay]
        loaded.replay_buffer = ReplayArchive(loaded.replay_buffer, previous)
        loaded.exploration_schedule = model.exploration_schedule
    return loaded, resumed
