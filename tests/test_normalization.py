"""Clocks and missing bits keep their units, including after vector shrink/save/load."""

from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import pandas as pd
from stable_baselines3.common.vec_env import VecNormalize

from clmm_rl.normalization import StructuredNormalize
from agents import training_vector
from _compiled_env import environment
from test_environment import market


def test_known_clocks_and_flags_are_not_scaled_by_policy_visitation():
    data, _ = market(np.full(49, 2000.))
    data.feature_names = ['test']
    data.features = lambda i: np.full((49, 1), np.nan, dtype=np.float32)
    pool = pd.Series(dict(decimals0=18, decimals1=6, fee_bps=500))
    env = environment()(data, pool, decision_every=6)
    vector = StructuredNormalize.from_running(training_vector([env]), env.observation_names, 48, 6)
    obs, _ = env.reset(options={'path': 0})
    names = env.observation_names
    vector.obs_rms.var[:] = .00001
    vector.obs_rms.mean[:] = .7
    obs[names.index('since_reset')] = 8.
    obs[names.index('time_remaining')] = .25
    x = vector.normalize_obs(obs)
    assert x[names.index('since_reset')] == 1.
    assert x[names.index('time_remaining')] == .25
    assert x[names.index('missing:test')] == 1.
    assert np.abs(x).max() <= 10.
    decoded = vector.unnormalize_obs(x)
    for key in ['since_reset', 'events_left', 'tau', 'time_remaining', 'missing:test']:
        assert decoded[names.index(key)] == obs[names.index(key)]
    vector.close()


def test_structured_training_shrink_serialization_and_cache(tmp_path, monkeypatch):
    import experiment
    from test_training_speed import small_generator
    gen = tmp_path / 'generator'; small_generator(gen)
    output = tmp_path / 'structured'
    options = dict(asset='ETH', fee_tier=100, paths=3, algorithms=['DQN'],
        fixed_taus=[20],
        observation_normalization='structured',
        n_envs=2, feature_groups=[], include_benchmarks=False, train_missing_models=True,
        algorithm_options={'DQN':dict(n_steps=1,learning_starts=0,train_freq=1,batch_size=8)})
    experiment.run(gen, output, **options)
    log = pd.read_parquet(output/'DQN_fixed_20_training.parquet')
    assert len(log) == log.path.nunique() == 3
    record = json.loads((output/'run.json').read_text())
    assert record['models']['DQN_fixed_20']['training_inputs']['observation_normalization']['mode'] == 'structured'
    import pickle
    with (output/'DQN_fixed_20_normalization.pkl').open('rb') as f:
        normalizer = pickle.load(f)
    assert isinstance(normalizer, StructuredNormalize) and normalizer.clip_obs == 10.
    assert normalizer.fixed_columns.size
    monkeypatch.setattr(experiment,'train',lambda *a,**k:(_ for _ in ()).throw(AssertionError('retrained')))
    experiment.run(gen, output, use_cache=True, **options)


def test_normalization_does_not_change_market_rewards_or_account():
    prices = 2000 * np.exp(.01 * np.sin(np.arange(49)))
    data, _ = market(prices)
    pool = pd.Series(dict(decimals0=18, decimals1=6, fee_bps=3000))
    envs = [environment()(data,pool,taus=[5,20,80],decision_every=6) for _ in range(2)]
    plain = training_vector([envs[0]])
    stable = StructuredNormalize.from_running(training_vector([envs[1]]),envs[1].observation_names,48,6)
    plain.reset();stable.reset()
    rng=np.random.default_rng(42)
    while True:
        action=int(rng.choice(np.flatnonzero(envs[0].action_masks())))
        a,b=plain.step([action]),stable.step([action])
        np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[2],b[2])
        assert envs[0].balance==envs[1].balance
        if a[2][0]:break
    plain.close();stable.close()



def test_real_history_cannot_change_training__weights(tmp_path, monkeypatch):
    import experiment
    import torch
    from agents import ALGORITHMS
    from markets import SavedMarkets
    from test_training_speed import small_generator
    from markets import stamp
    train = experiment.train
    def checked(*args,**kwargs):
        assert isinstance(args[1],SavedMarkets)
        assert 'validation_data' not in kwargs
        return train(*args,**kwargs)
    monkeypatch.setattr(experiment,'train',checked)
    outputs=[]
    for variant in [1.,2.]:
        gen=tmp_path/str(variant);small_generator(gen)
        if variant==2.:
            file=gen/'output/history.parquet'
            df=pd.read_parquet(file);df[['price','open']]*=2.;df['fees']*=10.
            df.to_parquet(file,index=False)
            manifest=gen/'output/manifest.json';r=json.loads(manifest.read_text())
            r['artifacts']['prepare']['files']['history.parquet']=stamp(file)
            r['artifacts']['prepare']['key']='different-real-history';manifest.write_text(json.dumps(r))
        output=tmp_path/f'result_{variant}';outputs.append(output)
        experiment.run(gen,output,asset='ETH',fee_tier=100,paths=3,algorithms=['DQN','PPO'],
            fixed_taus=[20],n_envs=2,feature_groups=[],
            observation_normalization='structured',
            use_cache=False,include_benchmarks=False,
            algorithm_options={'DQN':dict(n_steps=8,learning_starts=0,train_freq=1,batch_size=8),
                               'PPO':dict(n_steps=8,batch_size=8,n_epochs=1)})
    for name in ['DQN_fixed_20','PPO_fixed_20']:
        a,b=[ALGORITHMS[name.split('_')[0]].load(p/(name+'.zip')) for p in outputs]
        for key,value in a.policy.state_dict().items():
            assert torch.equal(value,b.policy.state_dict()[key]),key
        assert all(not (p/(name+'_validation.parquet')).exists() for p in outputs)
