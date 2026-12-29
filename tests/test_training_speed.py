"""Optimizations preserve data, SB3 updates and deterministic policies."""

from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from markets import stamp
from agents import ALGORITHMS
from parallel import run_groups
from _compiled_env import environment
from lp_env import LPEnv
import parallel


def test_notebook_progress_updates_one_output_without_widgets(monkeypatch):
    import IPython.display
    shown, updates = [], []
    class Handle:
        def update(self, value):
            updates.append(value.data)
    def display(value, **kwargs):
        shown.append((value.data, kwargs))
        return Handle()
    monkeypatch.setattr(parallel, '_notebook', lambda: True)
    monkeypatch.setattr(IPython.display, 'display', display)
    monkeypatch.setattr(parallel, 'tqdm', lambda *a, **k: (_ for _ in ()).throw(AssertionError('Text progress used')))
    bars = parallel.progress_bars(['ETH 0.01%', 'ETH 0.05%', 'ETH 0.3%'])
    bars[0].reset(total=1000)
    bars[0].set_description('ETH 0.01% DQN')
    bars[0].set_postfix(mean=-10., stale=5)
    bars[0].update(20)
    bars[1].reset(total=1000)
    bars[1].update(21)
    bars[0].close()
    assert len(shown) == 1 and shown[0][1] == {'display_id': True}
    assert updates[-1].count('<progress ') == 3
    assert '20/1,000' in updates[-1] and '21/1,000' in updates[-1]
    assert 'mean=-10.000' in updates[-1]
    assert '\x1b' not in updates[-1] and '\r' not in updates[-1]


def test_compiled_environment_is_loaded():
    compiled = environment()
    assert compiled is not LPEnv
    assert compiled.__module__.startswith('clmm_rl_env_')


def small_generator(folder):
    output = folder / 'output'; (output / 'trajectories').mkdir(parents=True)
    dates = pd.date_range('2025-01-01', periods=97, freq='h', tz='UTC')
    price = 2000 * np.exp(.03 * np.sin(np.arange(len(dates))))
    market = pd.DataFrame(dict(timestamp=dates, price=price, liquidity=3e18, volume=1e5, fees=10.))
    with pq.ParquetWriter(output / 'trajectories/00000.parquet', pa.Table.from_pandas(market.assign(path=0), preserve_index=False).schema) as writer:
        for path in range(8):
            writer.write_table(pa.Table.from_pandas(market.assign(path=path), preserve_index=False), row_group_size=len(market))
    pd.DataFrame(dict(path=range(8), asset='ETH', fee_bps=[100, 500] * 4,
                      tvl=2e7, is_stress=False)).to_parquet(output / 'scenarios.parquet', index=False)
    history = market.iloc[1:].assign(interval_start=dates[:-1], open=price[:-1], split='train')
    pd.concat([history.assign(source_pool='E1'), history.assign(source_pool='E2')]).to_parquet(output / 'history.parquet', index=False)
    run = dict(schema=4, pools=[dict(code=f'E{i+1}', asset='ETH', fee_bps=f, decimals0=18, decimals1=6, tvl_usd=2e7)
                               for i, f in enumerate([100, 500])],
               settings=dict(dataset_steps=96, shard_paths=1000, initial_balance=1e6, taus=[5, 20]),
               calibration=dict(fit_end='2025-01-01'), artifacts={})
    for stage, names in [('prepare', ['history.parquet']), ('generate', ['scenarios.parquet', 'trajectories/00000.parquet'])]:
        run['artifacts'][stage] = dict(key=stage, files={name: stamp(output / name) for name in names})
    (output / 'manifest.json').write_text(json.dumps(run))


def test_serial_and_parallel_training_have_identical_weights_rewards_and_equity(tmp_path):
    generator = tmp_path / 'generator'; small_generator(generator)
    settings = dict(fixed_taus=[20], adaptive_taus=[], epochs=1, n_envs=2, seed=42,
                    decision_every=6, use_cache=False, feature_cache=tmp_path / 'features',
                    algorithm_options=dict(DQN=dict(batch_size=8, train_freq=1, learning_starts=0),
                                           PPO=dict(n_steps=8, batch_size=8, n_epochs=1)))
    paths = {}
    for mode, workers in [('serial', 1), ('parallel', 2)]:
        jobs = [dict(asset='ETH', fee_tier=f, paths=3, output=tmp_path / mode / str(f)) for f in [100, 500]]
        paths[mode] = run_groups(generator, jobs, workers=workers, **settings)
    for a, b in zip(paths['serial'], paths['parallel']):
        ra, rb = (json.loads((folder / 'run.json').read_text()) for folder in (a, b))
        for label in ra['models']:
            assert ra['models'][label]['training_inputs'] == rb['models'][label]['training_inputs']
            one = ALGORITHMS[label.split('_')[0]].load(a / f'{label}.zip', device='cpu')
            two = ALGORITHMS[label.split('_')[0]].load(b / f'{label}.zip', device='cpu')
            for name, value in one.policy.state_dict().items():
                assert torch.equal(value, two.policy.state_dict()[name]), name
            pd.testing.assert_frame_equal(pd.read_parquet(a / f'{label}_training.parquet').drop(columns='seconds'),
                                          pd.read_parquet(b / f'{label}_training.parquet').drop(columns='seconds'), check_exact=True)
            pd.testing.assert_frame_equal(pd.read_parquet(a / f'{label}_equity.parquet'),
                                          pd.read_parquet(b / f'{label}_equity.parquet'), check_exact=True)
