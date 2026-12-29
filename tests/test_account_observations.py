from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import pandas as pd
import pytest

from _compiled_env import environment
from lp_env import LPEnv, OBSERVATIONS
from test_environment import market


@pytest.mark.parametrize('decimals,fee', [(18, 100), (18, 500), (18, 3000), (8, 500), (8, 3000)])
def test_account_features_match_native_account_and_fee_share(decimals, fee):
    prices = np.r_[np.full(5, 2000.), np.full(5, 8000.), np.full(5, 2000.)]
    data, _ = market(prices)
    pool = pd.Series(dict(decimals0=decimals, decimals1=6, fee_bps=fee))
    env = LPEnv(data, pool, taus=[20], fixed_tau=20, decision_every=1, initial_balance=250_000.,
                costs=dict(protocol_fee=.1, gas_cost_per_mint=1.))
    obs, _ = env.reset(options={'path': 0})
    np.testing.assert_array_equal(obs[6:10], [1., 1., 0., 1.])
    while not env.finished:
        obs, _, _, _, _ = env.step(int(not env.position_open))
        state = env.account.entity.internal_state
        expected_share = env.account.entity.calculate_fees() / (env.account.bar.fees * .9)
        np.testing.assert_allclose(obs[6:10], [env.balance / env.capital, state.cash / env.balance,
            expected_share, (len(prices) - 1 - env.t) / (len(prices) - 1)], rtol=1e-6)
        if env.outside:
            assert obs[OBSERVATIONS.index('liquidity_share')] == 0.
        cash, fees = state.cash, env.account.accumulated_fees
        env._observation(); env._observation()
        assert state.cash == cash and env.account.accumulated_fees == fees
    assert obs[OBSERVATIONS.index('time_remaining')] == 0.


def test_capital_ratio_survives_reset_and_distinguishes_position_sizes():
    data, values = market(np.full(20, 2000.))
    values[:, 3] = 100_000.
    pool = pd.Series(dict(decimals0=18, decimals1=6, fee_bps=100))
    env = LPEnv(data, pool, taus=[20], fixed_tau=20, decision_every=1)
    env.reset(options={'path': 0}); env.step(1)
    obs, *_ = env.step(1)
    assert env.resets == 1 and env.position_budget != env.capital
    assert obs[6] == np.float32(env.balance / env.capital)
    assert obs[6] != np.float32(env.balance / env.position_budget)
    small = LPEnv(data, pool, taus=[20], fixed_tau=20, decision_every=1, initial_balance=100_000.)
    small.reset(options={'path': 0}); small.step(1)
    assert small.account.liquidity_share < env.account.liquidity_share


def test_compiled_observations_match_reference_with_policy_features_and_future_changes():
    prices = 2000 * np.exp(.03 * np.sin(np.arange(45)))
    data, values = market(prices)
    data.feature_names = ['known']
    data.policy_features = True
    data.options = dict(window=24)
    data.features = lambda i: np.arange(45, dtype=np.float32)[:, None]
    changed = values.copy(); changed[30:] *= 10
    future, _ = market(prices)
    future.get = lambda i: changed
    future.feature_names, future.policy_features, future.options = data.feature_names, True, data.options
    future.features = data.features
    pool = pd.Series(dict(decimals0=18, decimals1=6, fee_bps=100))
    settings = dict(taus=[20], fixed_tau=20, decision_every=1, record_equity=True)
    a, b, c = LPEnv(data, pool, **settings), environment()(data, pool, **settings), LPEnv(future, pool, **settings)
    for env in [a, b, c]:
        env.reset(options={'path': 0})
    while not a.finished:
        action = int(a.t == 0 or a.t % 7 == 0)
        x, y = a.step(action), b.step(action)
        np.testing.assert_array_equal(x[0], y[0])
        assert x[1:] == y[1:]
        if a.t < 30:
            z = c.step(action)
            np.testing.assert_array_equal(x[0], z[0])
            assert x[1] == z[1]
    np.testing.assert_array_equal(a.equity, b.equity)
