"""HOLD / RESET Gymnasium environment with native Fractal accounting."""

from math import log
from collections import deque
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from clmm_rl.fractal_adapter import FractalLP, reset_actions
from clmm_rl.features import POLICY_NAMES

FIELDS = ['price', 'liquidity', 'volume', 'fees']
OBSERVATIONS = ['from_lower', 'to_upper', 'since_reset', 'events_left', 'until_planned', 'tau',
                'capital_ratio', 'cash_share', 'liquidity_share', 'time_remaining']


# Per observed market step in hourly data; independent of episode length and N.
DEFAULT_DRAWDOWN_WEIGHT = 0.01 / (720 * 0.10)
DEFAULT_WIN_SCORE_WEIGHT = 0.01 / 720


def aggregate_weights(drawdown_weight, win_score_weight):
    weights = (drawdown_weight, win_score_weight)
    if any(w is None or not np.isfinite(w) or w < 0 for w in weights):
        raise ValueError('aggregate requires finite, nonnegative drawdown_weight and win_score_weight.')
    return dict(drawdown_weight=float(drawdown_weight), win_score_weight=float(win_score_weight))


class LPEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, markets, pool, taus=(5, 10, 20, 40, 80), fixed_tau=None,
                 decision_every=24, event_limit=2, initial_balance=1e6,
                 traversal=None, record_equity=False, costs=None, episode_source=None, reward_type='capital',
                 drawdown_weight=DEFAULT_DRAWDOWN_WEIGHT, win_score_weight=DEFAULT_WIN_SCORE_WEIGHT,
                 decision_mode="scheduled_or_exit"):
        self.markets, self.pool, self.traversal = markets, pool, traversal
        self.episode_source, self.exhausted, self.epoch = episode_source, False, 0
        if reward_type not in ('capital', 'aggregate'):
            raise ValueError('reward_type must be capital or aggregate.')
        self.reward_type = reward_type
        if reward_type == 'aggregate':
            weights = aggregate_weights(drawdown_weight, win_score_weight)
            self.drawdown_weight = weights['drawdown_weight']
            self.win_score_weight = weights['win_score_weight']
        self.taus = tuple(int(t) for t in taus)
        if not self.taus or len(set(self.taus)) != len(self.taus) or min(self.taus) < 1:
            raise ValueError('taus must contain distinct positive integers.')
        self.fixed_tau = None if fixed_tau is None else int(fixed_tau)
        if self.fixed_tau is not None and self.fixed_tau not in self.taus:
            raise ValueError('fixed_tau must belong to the action grid.')
        if decision_mode not in ('scheduled_or_exit', 'exit_only'):
            raise ValueError("decision_mode must be 'scheduled_or_exit' or 'exit_only'.")
        self.decision_mode = decision_mode
        if decision_every is None or int(decision_every) != decision_every or decision_every < 1:
            raise ValueError('decision_every must be a positive number of market steps.')
        if decision_mode == 'exit_only':
            self.outside_recheck_steps = int(decision_every)
            # No global clock or event quota in this mode. since_reset is in market steps.
            self.n, self.k = 1, None
        else:
            if event_limit is not None and (int(event_limit) != event_limit or event_limit < 1):
                raise ValueError('event_limit must be positive or None.')
            self.n, self.k = int(decision_every), event_limit
        self.initial_balance, self.costs = float(initial_balance), costs
        self.spacing = {100: 1, 500: 10, 3000: 60, 10000: 200}[int(pool.fee_bps)]
        self.record_equity, self.episodes = record_equity, 0
        self.action_space = spaces.Discrete(2 if fixed_tau is not None else 1 + len(self.taus))
        self.feature_names = getattr(markets, 'feature_names', [])
        self.use_policy_features = getattr(markets, 'policy_features', False)
        extra = len(self.feature_names) + (len(POLICY_NAMES) if self.use_policy_features else 0)
        self.observation_names = OBSERVATIONS + list(self.feature_names)
        if self.use_policy_features:
            self.observation_names += list(POLICY_NAMES)
        self.observation_names += ['missing:' + name for name in self.observation_names[len(OBSERVATIONS):]]
        self.base_observation_size = len(OBSERVATIONS) + 2 * extra
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(len(self.observation_names),), dtype=np.float32)

    @property
    def balance(self):
        return self.account.balance

    @property
    def outside(self):
        return self.position_open and self.account.outside

    @property
    def position_open(self):
        return self.account.entity.is_position

    def action_masks(self):
        mask = np.ones(self.action_space.n, dtype=bool)
        mask[0] = self.position_open
        return mask

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if 'path' in options:
            index = int(options['path'])
        elif self.episode_source is not None:
            assignment = next(self.episode_source, None)
            if assignment is None:
                self.exhausted = True
                return self.observe(), self._info()
            self.epoch, index = assignment
        elif self.traversal is not None:
            rank, stride = self.traversal
            if seed is not None:
                self.episodes = 0
            index = int(self.markets.order[(rank + self.episodes * stride) % len(self.markets)])
            self.episodes += 1
        else:
            index = int(self.np_random.integers(len(self.markets)))
        self.index = index
        start, stop = int(options.get('start', 0)), options.get('stop')
        self.values = self.markets.get(index)[start:stop]
        self.market_features = self.markets.features(index)[start:stop] if self.feature_names else None
        if len(self.values) < 2:
            raise ValueError('An episode needs at least two market observations.')
        self.capital = float(options.get('initial_balance', self.initial_balance))
        if not np.isfinite(self.capital) or self.capital <= 0:
            raise ValueError('initial_balance must be positive and finite.')
        self.tvl = float(self.markets.tvls[index])
        self.account = FractalLP(self.pool, self.capital, self.costs)
        self.account.update(self.values[0], self.tvl)
        self.t, self.tau, self.last_reset = 0, None, 0
        self.opening_tau = None
        self.outside_streak = self.position_observations = self.in_range_observations = 0
        self.position_budget = self.capital
        self.recent_resets = deque()
        self.events_used = self.event_calls = self.planned_calls = self.resets = self.decisions = 0
        self.outside_steps, self.reward_sum = 0, 0.
        self.anchor = self.capital
        if self.reward_type == 'aggregate':
            self.equity_peak = self.capital
            self.profit_area = self.loss_area = 0.
        self.kind, self.finished = 'initial', False
        self.equity = np.empty(len(self.values)) if self.record_equity else None
        self.tau_history = np.empty(len(self.values), dtype=np.int32) if self.record_equity else None
        self.action_history = np.full(len(self.values), -1, dtype=np.int16) if self.record_equity else None
        if self.equity is not None:
            self.equity[0] = self.capital
            self.tau_history[0] = 0
        return self.observe(), self._info()

    def observe(self):
        return self._observation()

    def _observation(self):
        state = self.account.entity.internal_state
        p = self.account.bar.price
        width = log(state.price_upper / state.price_lower) if self.position_open else None
        left = 1. if self.k is None else (self.k - self.events_used) / self.k
        minimal = np.array([log(p / state.price_lower) / width if width else 0.,
                         log(state.price_upper / p) / width if width else 0.,
                         (self.t - self.last_reset) / self.n, left,
                         (self.n - self.t % self.n) / self.n,
                         self.tau / max(self.taus) if self.tau is not None else 0.,
                         *self._account_observation()], dtype=np.float32)
        extra = []
        if self.market_features is not None:
            extra.extend(self.market_features[self.t])
        if self.use_policy_features:
            extra.extend(self._policy_observation())
        if not extra:
            return minimal
        extra = np.asarray(extra, dtype=np.float32)
        missing = ~np.isfinite(extra)
        return np.r_[minimal, np.where(missing, 0., extra), missing.astype(np.float32)]

    def _account_observation(self):
        balance = float(self.balance)
        # Zero equity only occurs at termination, where no next action is taken.
        cash_share = float(self.account.entity.internal_state.cash) / balance if balance else 0.
        remaining = (len(self.values) - 1 - self.t) / (len(self.values) - 1)
        return balance / self.capital, cash_share, self.account.liquidity_share, remaining

    def _policy_observation(self):
        if not self.position_open:
            return [np.nan] * len(POLICY_NAMES)
        entity = self.account.entity
        state, p = entity.internal_state, self.account.bar.price
        lower, upper = log(p / state.price_lower), log(state.price_upper / p)
        principal = entity.volatile_amount * p + entity.stable_amount
        hodl = entity.entry_volatile_amount * p + entity.entry_stable_amount
        n = self.markets.options['window']
        while self.recent_resets and self.recent_resets[0] <= self.t - n:
            self.recent_resets.popleft()
        tau_log = (lower + upper) / 2
        return [tau_log, lower, upper, lower / (lower + upper), float(not self.outside),
                self.t - self.last_reset, self.outside_streak,
                self.in_range_observations / max(1, self.position_observations), log(p / state.price_init),
                principal / hodl - 1 if hodl > 0 else np.nan,
                self.balance / self.position_budget - 1,
                len(self.recent_resets) / n if self.t + 1 >= n else np.nan]

    def _info(self):
        return dict(path_id=int(self.markets.path_ids[self.index]), market_steps=self.t,
                    training_epoch=self.epoch,
                    accumulated_fees=float(self.account.accumulated_fees),
                    terminal_capital=float(self.balance), resets=self.resets,
                    events_used=self.events_used, event_calls=self.event_calls,
                    planned_calls=self.planned_calls, decision_kind=self.kind,
                    decisions=self.decisions, tau=self.tau, opening_tau=self.opening_tau)

    def _aggregate_adjustment(self, value):
        self.equity_peak = max(self.equity_peak, value)
        drawdown = (self.equity_peak - value) / self.equity_peak
        pnl = value - self.capital
        self.profit_area += max(pnl, 0.)
        self.loss_area += max(-pnl, 0.)
        area = self.profit_area + self.loss_area
        win_score = self.profit_area / area if area else 0.5
        return self.win_score_weight * (win_score - 0.5) - self.drawdown_weight * drawdown

    def step(self, action):
        if self.finished:
            raise RuntimeError('Reset the terminated episode before stepping again.')
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError('Action is outside the configured discrete space.')
        opening = not self.position_open
        if opening and action == 0:
            raise ValueError('The first decision must choose tau and OPEN a position; HOLD is unavailable.')
        if action:
            self.position_budget = float(self.balance)
            self.tau = self.fixed_tau if self.fixed_tau is not None else self.taus[action - 1]
            self.account.execute(reset_actions(self.account.bar.price, self.tau, self.spacing, close=not opening))
            self.last_reset, self.events_used = self.t, 0
            self.outside_streak = 0
            self.position_observations, self.in_range_observations = 1, 1
            if opening:
                self.opening_tau = self.tau
            else:
                self.resets += 1
                self.recent_resets.append(self.t)
        if self.equity is not None:
            if self.t > 0:
                self.equity[self.t] = self.balance
            self.tau_history[self.t] = self.tau
            self.action_history[self.t] = action
        self.decisions += 1
        adjustment = 0.
        while self.t < len(self.values) - 1:
            self.t += 1
            self.account.update(self.values[self.t], self.tvl)
            value = float(self.balance)
            if self.reward_type == 'aggregate':
                adjustment += self._aggregate_adjustment(value)
            if self.equity is not None:
                self.equity[self.t] = value
                self.tau_history[self.t] = self.tau
            outside = self.outside
            self.outside_steps += int(outside)
            self.outside_streak = self.outside_streak + 1 if outside else 0
            self.position_observations += 1
            self.in_range_observations += int(not outside)
            if not outside:
                self.events_used = 0
            self.finished = self.t == len(self.values) - 1 or value <= 0
            if self.finished:
                break
            if self.decision_mode == 'exit_only':
                if outside and (self.outside_streak - 1) % self.outside_recheck_steps == 0:
                    self.kind = 'event'
                    self.event_calls += 1
                    break
                continue
            if self.t % self.n == 0:
                self.kind = 'planned'
                self.planned_calls += 1
                break
            if outside and (self.k is None or self.events_used < self.k):
                self.events_used += 1
                self.event_calls += 1
                self.kind = 'event'
                break
        value = float(self.balance)
        if not np.isfinite(value):
            raise FloatingPointError('Fractal returned a nonfinite capital value.')
        reward = 100 * (value - self.anchor) / self.capital
        reward += 100 * adjustment
        self.anchor = value
        self.reward_sum += reward
        info = self._info()
        if self.finished:
            info.update(accumulated_return=value / self.capital - 1,
                        episode_reward=self.reward_sum, outside_steps=self.outside_steps)
        return self.observe(), float(reward), self.finished, False, info
