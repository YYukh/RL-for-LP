from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import pandas as pd
import pytest

from lp_env import LPEnv, OBSERVATIONS
from fractal_adapter import FractalLP, reset_actions, UniswapV3LPEntity


class FixtureMarkets(SimpleNamespace):
    def __len__(self):
        return len(self.path_ids)


def market(prices):
    p = np.asarray(prices, dtype=float)
    values = np.column_stack([p, np.full(len(p), 2e18), np.full(len(p), 1e5), np.full(len(p), 300.)])
    dates = pd.date_range('2025-01-01', periods=len(p), freq='h', tz='UTC')
    return FixtureMarkets(get=lambda i: values, dates=lambda i: dates, tvls=np.array([2e7]),
        path_ids=np.array([0]), order=np.array([0]), __len__=lambda: 1), values


def env(prices, **kwargs):
    data, _ = market(prices)
    pool = pd.Series(dict(decimals0=18, decimals1=6, fee_bps=3000))
    return LPEnv(data, pool, taus=[5, 20], record_equity=True, **kwargs)


@pytest.mark.parametrize('reward_type', ['capital', 'aggregate'])
def test_exit_only_returns_at_crossings_and_keeps_all_hourly_cashflows(reward_type):
    prices = [100, 100, 100, 110, 108, 109, 100, 99, 90, 90, 90, 80, 80, 80]
    event = env(prices, fixed_tau=5, decision_mode='exit_only', decision_every=6, reward_type=reward_type)
    hourly = env(prices, fixed_tau=5, decision_every=1, reward_type=reward_type)
    for e in (event, hourly):
        e.reset(options={'path': 0})
    seen = []
    while not event.finished:
        t = event.t
        seen.append(t)
        action = int(t in (0, 8))
        _, reward, *_ = event.step(action)
        total = hourly.step(action)[1]
        while hourly.t < event.t:
            total += hourly.step(0)[1]
        assert reward == pytest.approx(total)
    assert seen == [0, 3, 8, 11]
    assert event.planned_calls == 0 and event.event_calls == 3
    np.testing.assert_array_equal(event.equity, hourly.equity)
    assert np.flatnonzero(event.action_history >= 0).tolist() == seen


@pytest.mark.parametrize('period, calls', [(3, [2, 5, 8, 12, 15, 17, 20]),
                                        (1, [2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 17, 18, 19, 20])])
def test_exit_recheck_is_relative_to_exit_and_rearms_after_reentry_and_reset(period, calls):
    prices = [100]*2 + [110]*8 + [100]*2 + [90]*5 + [80]*5
    e = env(prices, fixed_tau=5, decision_mode='exit_only', decision_every=period, event_limit=1)
    e.reset(options={'path': 0})
    seen = []
    e.step(1)
    while not e.finished:
        seen.append(e.t)
        assert e.outside
        e.step(int(e.t == 15))
    assert seen == calls
    assert e.planned_calls == 0 and e.event_calls == len(calls)


def test_exit_only_path_without_exits_finishes_after_open():
    e = env(np.full(30, 100.), fixed_tau=5, decision_mode='exit_only')
    e.reset(options={'path': 0})
    assert e.step(1)[2]
    assert e.t == 29 and e.event_calls == e.planned_calls == 0


@pytest.mark.parametrize('decision_every', [1, 6])
def test_aggregate_reward_matches_prefix_areas_and_resets_each_episode(decision_every):
    prices = [100., 97., 95., 100., 108., 103., 102., 105., 101.]
    e = env(prices, decision_every=decision_every, reward_type='aggregate',
            drawdown_weight=.002, win_score_weight=.0003)
    for _ in range(2):
        e.reset(options={'path': 0})
        observed = [e.capital]
        total = 0.
        while not e.finished:
            start = e.t
            _, reward, *_ = e.step(1 if not e.position_open or e.outside else 0)
            total += reward
            # Copy before a later RESET updates the recorded balance at that timestamp.
            observed.extend(e.equity[start+1:e.t+1])
            v = np.array(observed)
            pnl = v[1:] - e.capital
            positive = np.maximum(pnl, 0).cumsum()
            area = np.abs(pnl).cumsum()
            win = np.divide(positive, area, out=np.full_like(area, .5), where=area>0)
            dd = (1 - v / np.maximum.accumulate(v))[1:]
            expected = 100 * (pnl[-1] / e.capital - .002 * dd.sum() + .0003 * (win - .5).sum())
            assert total == pytest.approx(expected)


def test_outside_episode_quota_and_reentry():
    prices = np.full(31, 104.); prices[:3] = 100.; prices[8:10] = 100.
    e = env(prices, decision_every=24, event_limit=2)
    e.reset(options={'path': 0})
    seen = []
    while True:
        _, _, done, _, info = e.step(0 if e.position_open else 1)
        if done: break
        seen.append((e.t, info['decision_kind'], info['events_used']))
    assert seen == [(3, 'event', 1), (4, 'event', 2), (10, 'event', 1), (11, 'event', 2), (24, 'planned', 2)]
    assert e.resets == 0


def test_reset_replenishes_events_and_never_resets_planned_clock():
    prices = [100., 104., 104., 108., 108., 108., 108., 108.]
    e = env(prices, decision_every=6, event_limit=1)
    e.reset(options={'path': 0})
    e.step(1); assert (e.t, e.events_used, e.resets) == (1, 1, 0)
    e.step(1); assert (e.t, e.events_used, e.resets) == (3, 1, 1)
    e.step(0); assert (e.t, e.kind, e.events_used) == (6, 'planned', 1)


def test_planned_and_event_coincidence_is_one_call():
    e = env([100., 100., 100., 104., 104., 104., 104., 104.], decision_every=3, event_limit=2)
    e.reset(options={'path': 0})
    e.step(1); assert (e.t, e.kind, e.events_used) == (3, 'planned', 0)
    e.step(0); assert (e.t, e.kind, e.events_used) == (4, 'event', 1)
    e.step(0); assert (e.t, e.kind, e.events_used) == (5, 'event', 2)
    e.step(0); assert (e.t, e.kind, e.events_used) == (6, 'planned', 2)


@pytest.mark.parametrize('decimals,fee', [(18, 100), (18, 500), (18, 3000), (8, 500), (8, 3000)])
def test_native_fractal_execution_and_reward_conservation(decimals, fee):
    rng = np.random.default_rng(42)
    prices = 2000 * np.exp(rng.normal(0, .02, 81).cumsum())
    data, values = market(prices)
    pool = pd.Series(dict(decimals0=decimals, decimals1=6, fee_bps=fee))
    e = LPEnv(data, pool, taus=[5, 20], decision_every=1,
              record_equity=True, reward_type="capital")
    e.reset(options={'path': 0})
    reference = FractalLP(pool, 1e6)
    assert isinstance(e.account.entity, UniswapV3LPEntity)
    reference.update(values[0], data.tvls[0])
    total, earned_fees = 0., 0.
    while True:
        decision_step = e.t
        action = int(rng.integers(1 if not e.position_open else 0, 3))
        if action:
            actions = reset_actions(prices[e.t], e.taus[action - 1], e.spacing,
                                    close=reference.entity.is_position)
            # Execute through Fractal's public dispatcher as an independent control.
            for item in actions:
                args = {k: v(reference) if callable(v) else v for k, v in item.action.args.items()}
                reference.entity.execute(type(item.action)(item.action.action, args))
        reference.update(values[e.t + 1], data.tvls[0])
        earned_fees += reference.entity.calculate_fees()
        _, reward, done, _, _ = e.step(action)
        assert e.action_history[decision_step] == action
        assert np.all(e.tau_history[decision_step:e.t + 1] == e.tau)
        np.testing.assert_allclose(e.balance, reference.balance, rtol=1e-14)
        total += reward
        if done: break
    expected = 100 * (e.balance / 1e6 - 1)
    np.testing.assert_allclose(total, expected, atol=1e-10)
    np.testing.assert_allclose(e.account.accumulated_fees, earned_fees, atol=1e-8)
    assert e.account.config.pool_fee_rate == fee / 1e6
    assert e.account.config.notional_side == 'token1'
    assert e.account.config.fee_model == 'aggregate'


def test_minimal_observation_and_gym_interface():
    e = env(np.full(30, 100.), decision_every=4)
    obs, _ = e.reset(options={'path': 0})
    assert obs.shape == (len(OBSERVATIONS),)
    assert e.action_space.n == 3
    e.step(2)
    assert e.tau == 20
    while not e.finished:
        action = int(np.random.choice(np.flatnonzero(e.action_masks())))
        obs, reward, terminated, truncated, info = e.step(action)
        assert e.observation_space.contains(obs)
        assert isinstance(reward, float) and not truncated


def test_start_is_cash_and_first_action_opens_without_reset():
    e = env(np.full(30, 100.), decision_every=1)
    for action, tau in enumerate(e.taus, 1):
        obs, _ = e.reset(options={'path': 0})
        assert e.balance == e.capital and not e.position_open and e.tau is None
        assert e.account.accumulated_fees == 0.
        assert obs[OBSERVATIONS.index('tau')] == 0. and e.action_masks().tolist() == [False, True, True]
        with pytest.raises(ValueError, match='first decision'):
            e.step(0)
        e.step(action)
        assert e.position_open and e.tau == tau and e.opening_tau == tau
        assert e.resets == 0 and e.action_masks().all()
        assert e.tau_history[0] == tau


def test_dqn_masks_initial_hold_in_greedy_exploration_and_warmup():
    import torch
    from stable_baselines3 import DQN
    from agents import OpeningDQN
    e = env(np.full(30, 100.), decision_every=1)
    model = OpeningDQN('MlpPolicy', e, seed=42, buffer_size=100, learning_starts=10)
    assert OpeningDQN.train is DQN.train
    with torch.no_grad():
        for parameter in model.q_net.parameters():
            parameter.zero_()
        model.q_net.q_net[-1].bias[0] = 100.
        model.q_net.q_net[-1].bias[2] = 10.
    obs, _ = e.reset()
    action, _ = model.predict(obs, deterministic=True, action_masks=e.action_masks())
    assert action == 2
    model.exploration_rate = 1.
    for _ in range(50):
        action, _ = model.predict(obs, action_masks=e.action_masks())
        assert action in (1, 2)
    model._last_obs = model.env.reset()
    for _ in range(50):
        action, replay_action = model._sample_action(learning_starts=10)
        assert action[0] in (1, 2) and action[0] == replay_action[0]
    obs, _, _, _, _ = e.step(2)
    action, _ = model.predict(obs, deterministic=True, action_masks=e.action_masks())
    assert action == 0
    model.env.close()


