from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import json
import numpy as np
import pandas as pd
import pytest
import pyarrow as pa
import pyarrow.parquet as pq

import experiment
from clmm_rl.results import load


def test_small_sb3_run_cache_and_historical_only_outputs(tmp_path, monkeypatch):
    dates = pd.date_range('2025-01-01', periods=25, freq='h', tz='UTC')
    p = 2000 * np.exp(.03 * np.sin(np.arange(25)))
    market = pd.DataFrame(dict(timestamp=dates, price=p, liquidity=3e18, volume=1e5, fees=10.))
    folder = tmp_path / 'input'; (folder / 'trajectories').mkdir(parents=True)
    with pq.ParquetWriter(folder / 'trajectories/00000.parquet', pa.Table.from_pandas(market.assign(path=0), preserve_index=False).schema) as writer:
        for path in range(5):
            writer.write_table(pa.Table.from_pandas(market.assign(path=path), preserve_index=False), row_group_size=len(market))
    real = market.iloc[1:].copy()
    real['interval_start'] = dates[:-1]
    real['open'] = p[:-1]
    real['source_pool'], real['split'] = 'E1', 'train'
    ctx = dict(folder=folder, plan=pd.DataFrame(dict(path=range(5), tvl=[2e7] * 5,
                                                   is_stress=[False] * 4 + [True])),
        history=real, pool=pd.Series(dict(asset='ETH', decimals0=18, decimals1=6, fee_bps=100)),
        entries=[dict(code='E1', tvl_usd=2e7)], settings=dict(shard_paths=1000, dataset_steps=24, initial_balance=1e6),
        source=dict(generate={'key': 'synthetic'}, prepare={'key': 'real'}),
        calibration_end='2025-01-01', history_before='2026-01-01')
    monkeypatch.setattr(experiment, 'context', lambda *args, **kw: ctx)
    output = tmp_path / 'output'
    kwargs = dict(paths=5, n_envs=4, fixed_taus=[5, 20], epochs=2, use_cache=False,
                  decision_every=4, event_limit=2, initial_balance=250_000., algorithm_options={
                      'DQN': dict(batch_size=8, train_freq=1, learning_starts=0),
                      'PPO': dict(n_steps=8, batch_size=8, n_epochs=1)})
    experiment.run(folder, output, **kwargs)
    run = json.loads((output / 'run.json').read_text())
    assert set(run['models']) == {'DQN_fixed_20', 'PPO_fixed_20', 'DQN_fixed_5', 'PPO_fixed_5'}
    assert set(run['benchmarks']) == {'tau_5', 'tau_20', 'buy_and_hold', 'hodl'}
    assert len(run['config']['features']['scaler']['mean']) == 42
    assert len(run['config']['features']['columns']) == 36
    assert len(run['config']['features']['policy_columns']) == 12
    assert run['config']['n_envs'] == 4
    assert all(v['completed_episodes'] == 10 for v in run['models'].values())
    for name in run['models']:
        log = pd.read_parquet(output / f'{name}_training.parquet')
        assert sorted(zip(log.epoch, log.path)) == [(e, p) for e in [1, 2] for p in range(5)]
        assert log.market_steps.eq(24).all()
        assert log.opening_tau.isin([5, 20]).all()
    metrics = pd.read_parquet(output / 'metrics.parquet')
    assert metrics.end.lt(pd.Timestamp('2026-01-01', tz='UTC')).all()
    assert 'split' not in metrics
    assert metrics.groupby(['source_pool', 'strategy']).size().eq(1).all()
    assert metrics.step_seconds.eq(3600).all()
    assert metrics.accumulated_fees.ge(0).all()
    for name in [*run['models'], *run['benchmarks']]:
        curve = pd.read_parquet(output / f'{name}_equity.parquet')
        assert curve.is_opening.sum() == 1 and curve.action.iloc[0] > 0
        recorded = metrics.loc[metrics.strategy.eq(name), 'resets'].iloc[0]
        assert recorded == (curve.action.gt(0) & ~curve.is_opening).sum()
    assert run['config']['initial_balance'] == 250_000.
    summary = pd.read_csv(output / 'summary.csv')
    assert {'accumulated_return', 'terminal_capital', 'accumulated_fees'} <= set(summary)
    assert not {'episodes', 'mean_return', 'mean_terminal_capital'} & set(summary)
    # No synthetic equity replay or distribution artifacts are produced.
    assert not list(output.glob('*synthetic*'))
    assert not (output / 'curves.npz').exists()
    results = load(output)
    rewards, equity = results.plot_rewards(), results.plot_equity()
    assert all(trace.type == 'scatter' for trace in [*rewards.data, *equity.data])
    assert len(rewards.data) == 4
    assert all(t.mode == 'lines' and t.opacity == .25 for t in rewards.data)
    smoothed = results.plot_rewards(window=3)
    assert len(smoothed.data) == 8
    assert sum(t.opacity in (None, 1) for t in smoothed.data) == 4
    assert all('τ-reset · 10' not in trace.name for trace in equity.data)
    actions = results.plot_actions()
    assert all(t.line.shape == 'hv' for t in actions.data if t.mode == 'lines')
    assert sum(t.mode == 'lines' for t in actions.data) == len(run['models']) + len(run['benchmarks']) - 2
    before = {p.name: experiment.stamp(p) for p in output.glob('*.zip')}
    monkeypatch.setattr(experiment, 'train', lambda *a, **k: (_ for _ in ()).throw(AssertionError('Training cache missed')))
    (output / 'DQN_fixed_5_training.parquet').touch()
    experiment.run(folder, output, **(kwargs | dict(use_cache=True)))
    assert before == {p.name: experiment.stamp(p) for p in output.glob('*.zip')}
    with pytest.raises(ValueError, match='обучение не запущено: изменились признаки'):
        experiment.run(folder, output, **(kwargs | dict(use_cache=True, feature_groups=['price'])))
    with pytest.raises(ValueError, match='обучение не запущено.*initial_balance'):
        experiment.run(folder, output, **(kwargs | dict(use_cache=True, initial_balance=500_000.)))


@pytest.mark.parametrize('min_episodes,rewards', [
    (0, [1., 1., 1., 2., 2., 2., 2., 2.]),
    (6, [100., 100., 0., 0., 0., 0., 0., 0.]),
])
def test_plateau_waits_for_full_window_and_closes_only_new_assignments(tmp_path, min_episodes, rewards):
    exhausted = [False] * 4
    def set_attr(name, value, indices):
        assert name == 'exhausted'
        exhausted[indices] = value
    vector = SimpleNamespace(get_attr=lambda name: exhausted, set_attr=set_attr)
    assignments = (i for i in range(100))
    progress = dict(completed=0, total=100, early_stopped=False, stop_episode=None)
    callback = experiment.TrainingProgress('test', tmp_path / 'log.parquet', progress,
                                           assignments, reward_window=3, patience=2, min_episodes=min_episodes)
    callback.model = SimpleNamespace(get_env=lambda: vector)
    callback._on_training_start()
    try:
        for i, reward in enumerate(rewards, 1):
            callback.num_timesteps = i
            info = dict(episode=dict(r=reward, l=1), training_epoch=1, terminal_capital=1e6,
                        path_id=i, accumulated_fees=0., market_steps=24, resets=0)
            callback.locals = dict(infos=[{}, info, {}, {}], dones=np.array([False, True, False, False]))
            assert callback._on_step() == (i < 8)
        assert progress['stop_episode'] == 8
        assert callback.best_episode == 6
        assert exhausted == [False, True, False, False]
        assert np.isnan(callback.rows[0]['rolling_reward'])
        assert not any(row['early_stop_eligible'] for row in callback.rows[:max(2, min_episodes - 1)])
        with pytest.raises(StopIteration):
            next(assignments)
    finally:
        callback.bar.close()
