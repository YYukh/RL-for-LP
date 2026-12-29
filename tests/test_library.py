"""Public API, complete cache reuse."""

import json

import pandas as pd
import pytest
import torch

import clmm_rl as rl
from clmm_rl import experiment
from clmm_rl.agents import OpeningDQN
from clmm_rl.markets import stamp
from test_training_speed import small_generator


def test_exit_schedule_is_shared_by_training_evaluation_and_cache(tmp_path, monkeypatch):
    generator = tmp_path / 'generator'
    small_generator(generator)
    options = dict(assets=['ETH'], fee_tiers=[500], algorithms=['PPO', 'DQN'],
                   fixed_taus=[5], paths=3, epochs=1, n_envs=2, workers=1, feature_groups=[],
                   decision_every=6, decision_mode='exit_only',
                   algorithm_options={'PPO': dict(n_steps=8, batch_size=8, n_epochs=1)})
    evaluated = {}
    evaluate = experiment.evaluate

    def record(markets, pool, env_settings, label, *args, **kwargs):
        evaluated[label] = env_settings['decision_mode']
        return evaluate(markets, pool, env_settings, label, *args, **kwargs)

    monkeypatch.setattr(experiment, 'evaluate', record)
    result = rl.run(generator, tmp_path / 'output', **options)
    models = result.runs[result.outputs[0]]['models']
    assert models['PPO_fixed_5']['training_inputs']['decision_mode'] == 'exit_only'
    assert models['DQN_fixed_5']['training_inputs']['decision_mode'] == 'exit_only'
    # Even when a finite queue stops mid-rollout, PPO must use its last transitions.
    ppo = rl.algorithms['PPO'].load(result.outputs[0] / 'PPO_fixed_5.zip', device='cpu')
    assert ppo.policy.optimizer.state
    for parameter in ppo.policy.parameters():
        assert torch.isfinite(parameter).all()
    assert evaluated == dict.fromkeys(['PPO_fixed_5','DQN_fixed_5','tau_5'], 'exit_only')
    with pytest.raises(ValueError, match='отличаются параметры: .*decision_mode'):
        rl.run(generator, tmp_path / 'output', **(options | dict(decision_mode='scheduled_or_exit')))
    monkeypatch.setattr(experiment, 'train', lambda *a, **k: pytest.fail('Training cache missed'))
    evaluated.clear()
    rl.run(generator, tmp_path / 'output', **options)
    assert not evaluated


def test_public_run_all_algorithms_reuses_models_features_and_benchmarks(tmp_path, monkeypatch):
    gen = tmp_path / 'generator'
    small_generator(gen)
    output = tmp_path / 'experiment'
    options = dict(assets=['ETH'], fee_tiers=[100], algorithms=['DQN', 'PPO'],
        fixed_taus=[5,20], paths=3,
        epochs=1, n_envs=2, workers=1, decision_every=6,
        feature_groups=[], algorithm_options={
            'DQN': dict(n_steps=1, learning_starts=0, batch_size=8, train_freq=1),
            'PPO': dict(n_steps=8, batch_size=8, n_epochs=1)})
    result = rl.run(gen, output, **options)
    assert set(result.runs[result.outputs[0]]['models']) == {
        a + '_' + b for a in ['DQN','PPO'] for b in ['fixed_20','fixed_5']}
    assert len(result.summary()) == 4
    assert len(result.training_summary()) == 4
    assert not list(output.rglob('*_validation.parquet'))
    assert result.plot_rewards(window=2).data
    assert result.plot_equity().data and result.plot_actions().data
    before = {p: stamp(p) for p in output.rglob('*') if p.is_file()}
    monkeypatch.setattr(experiment, 'train', lambda *a, **k: (_ for _ in ()).throw(AssertionError('Retrained')))
    monkeypatch.setattr(experiment, 'evaluate', lambda *a, **k: (_ for _ in ()).throw(AssertionError('Replayed')))
    cached = rl.run(gen, output, **options)
    for p in before:
        if p.suffix in ('.zip', '.pkl', '.parquet'):
            assert stamp(p) == before[p]
    pd.testing.assert_frame_equal(cached.summary(), result.summary())
    # Independent old runs are loaded for comparison without a call to run().
    loaded = rl.load(output)
    assert loaded.summary().equals(result.summary())
    with pytest.raises(ValueError, match='обучение не запущено.*decision_every'):
        rl.run(gen, output, **(options | dict(decision_every=12)))


def test_reference_runs_are_read_only_and_duplicate_benchmarks_are_removed(tmp_path):
    gen = tmp_path / 'generator'; small_generator(gen)
    common = dict(assets=['ETH'],fee_tiers=[100],algorithms=['DQN'],fixed_taus=[20],adaptive_taus=[],
        paths=2,feature_groups=[],workers=1,n_envs=1,
        algorithm_options={'DQN':dict(n_steps=1,batch_size=8,learning_starts=0,train_freq=1)})
    old = rl.run(gen,tmp_path/'old',**common)
    snapshot = {p:stamp(p) for p in (tmp_path/'old').rglob('*') if p.is_file()}
    new = rl.run(gen,tmp_path/'new',references={'ранее':tmp_path/'old'},**common)
    assert snapshot == {p:stamp(p) for p in snapshot}
    eq = new._read('equity')
    assert 'DQN_fixed_20@ранее' in set(eq.strategy)
    assert not eq.duplicated(['group','source_pool','strategy','timestamp']).any()
    assert not new.runs[new.outputs[0]].get('benchmarks')
    with pytest.raises(ValueError,match='separate'):
        rl.run(gen,tmp_path/'old',references={'ранее':tmp_path/'old'},**common)


def test_plan_caps_paths_at_availability_and_accepts_all_groups(tmp_path):
    gen = tmp_path/'gen';small_generator(gen)
    p = rl.plan(gen,tmp_path/'out',paths=20000)
    assert p.paths.tolist() == [4,4]
    assert rl.plan(gen,tmp_path/'out',paths=None).paths.tolist()==[4,4]


def test_public_parallel_dqn_matches_serial(tmp_path):
    gen = tmp_path/'gen';small_generator(gen)
    settings = dict(algorithms=['DQN'], fixed_taus=[20], paths=3, n_envs=2, feature_groups=[],
        algorithm_options={'DQN':dict(n_steps=1,learning_starts=0,train_freq=1,batch_size=8)})
    serial = rl.run(gen,tmp_path/'serial',workers=1,**settings)
    parallel = rl.run(gen,tmp_path/'parallel',workers=2,**settings)
    for a,b in zip(serial.outputs,parallel.outputs):
        one = OpeningDQN.load(a/'DQN_fixed_20.zip')
        two = OpeningDQN.load(b/'DQN_fixed_20.zip')
        for key,value in one.policy.state_dict().items():
            assert torch.equal(value,two.policy.state_dict()[key]),key
        pd.testing.assert_frame_equal(pd.read_parquet(a/'DQN_fixed_20_equity.parquet'),
                                      pd.read_parquet(b/'DQN_fixed_20_equity.parquet'),check_exact=True)


def test_adaptive_grid_both_schedules_rewards_and_cache(tmp_path, monkeypatch):
    from clmm_rl.chartbook import payload

    gen = tmp_path / 'generator'
    small_generator(gen)
    options = dict(assets=['ETH'], fee_tiers=[500], algorithms=['DQN', 'PPO'],
                   reward_types=['capital', 'aggregate'], decision_modes=['exit_only', 'scheduled_or_exit'],
                   fixed_taus=[5], adaptive_taus=[5, 20], feature_groups=[], n_envs=1,
                   paths=2, workers=1, decision_every=6,
                   algorithm_options={'PPO': dict(n_steps=8, batch_size=8, n_epochs=1),
                                      'DQN': dict(learning_starts=0, batch_size=8)})
    results = rl.run_grid(gen, tmp_path / 'runs', **options)
    assert len(results.training_summary()) == 12
    data = payload(results)
    assert len(data['training']) == 12
    assert {row['reward_type'] for row in data['training']} == {'capital', 'aggregate'}
    assert all(isinstance(row['reward'], list) for row in data['training'])
    series = data['pools'][0]['series']
    assert len(series) == len({row['id'] for row in series})
    assert sorted(row['id'] for row in series if row['kind'] == 'tau') == ['tau_20', 'tau_5']
    summaries = results.summary(benchmarks=True)
    for _, values in summaries.groupby('source_pool').strategy:
        assert sorted(s for s in values if s.startswith('τ-reset')) == ['τ-reset · 20', 'τ-reset · 5']
    adaptive = [row for row in series if row['kind'] == 'adaptive']
    assert len(adaptive) == 8
    for row in adaptive:
        assert set(row['actions']['y']) <= {0, 5, 20}
    for path in results.outputs:
        run = results.runs[path]
        for label in run['active_models']:
            if label.endswith('_adaptive'):
                saved = run['models'][label]['training_inputs']
                assert saved['fixed_tau'] is None and saved['taus'] == [5, 20]
                model = rl.algorithms[label.split('_')[0]].load(path / (label + '.zip'))
                assert model.action_space.n == 3
    monkeypatch.setattr(experiment, 'train', lambda *a, **k: pytest.fail('retrained'))
    monkeypatch.setattr(experiment, 'evaluate', lambda *a, **k: pytest.fail('reevaluated'))
    monkeypatch.setattr(experiment, 'evaluate_benchmark', lambda *a, **k: pytest.fail('benchmark cache missed'))
    again = rl.run_grid(gen, tmp_path / 'runs', create_missing_fixed=False, **options)
    pd.testing.assert_frame_equal(results.summary(benchmarks=True), again.summary(benchmarks=True))
    with pytest.raises(ValueError, match='taus'):
        rl.run_grid(gen, tmp_path / 'runs', **(options | dict(adaptive_taus=[20, 5])))


def test_family_selection_uses_existing_caches(tmp_path, monkeypatch):
    generator = tmp_path / 'generator'
    small_generator(generator)
    spec = dict(taus=[5], algorithms=['DQN'], reward_types=['capital'], decision_modes=['scheduled_or_exit'])
    adaptive = dict(taus=[5, 20], algorithms=['PPO'], reward_types=['aggregate'], decision_modes=['exit_only'])
    settings = dict(fixed=spec, adaptive=adaptive, assets=['ETH'], fee_tiers=[500], paths=2,
                    workers=1, n_envs=1, feature_groups=[],
                    algorithm_options={'PPO': dict(n_steps=8, batch_size=8)})
    output = tmp_path / 'runs'
    results = rl.run_grid(generator, output, **settings)
    assert [r['active_models'] for r in results.runs.values()] == [['DQN_fixed_5'], ['PPO_adaptive']]
    comparison = results.policy_comparison(generator)
    assert set(zip(comparison.family, comparison.reward)) == {('fixed', 'capital'), ('adaptive', 'aggregate')}
    assert comparison.outside.between(0, 1).all()
    monkeypatch.setattr(experiment, 'train', lambda *a, **k: pytest.fail('unexpected training'))
    again = rl.run_grid(generator, output, create_missing_fixed=False, create_missing_adaptive=False, **settings)
    pd.testing.assert_frame_equal(results.training_summary(), again.training_summary())


def test_range_coverage_uses_bounds_before_reset():
    from clmm_rl.results import outside_fraction
    dates = pd.to_datetime(['2025-01-01', '2025-02-01', '2025-03-01'], utc=True)
    curve = pd.DataFrame(dict(timestamp=dates, tau=[5, 5, 5], action=[1, 1, -1]))
    prices = pd.DataFrame(dict(timestamp=dates, price=[100., 110., 110.]))
    assert outside_fraction(curve, prices, 10) == .5


def test_external_feature_cache_adds_selected_history_without_recomputing_paths(tmp_path, monkeypatch):
    from clmm_rl import features

    generator = tmp_path / 'clmm_gen'
    small_generator(generator)
    cache = tmp_path / 'external' / 'features'
    assert rl.prepare_features(generator, cache, fee_tiers=[100], workers=1) == cache.resolve()
    assert {p.stem for p in (cache / 'history').glob('*.npy')} == {'E1'}

    def unexpected_shard(*args):
        pytest.fail('A shared synthetic feature shard was recomputed')

    monkeypatch.setattr(features, '_write_shard', unexpected_shard)
    first_history = stamp(cache / 'history/E1.npy')
    rl.prepare_features(generator, cache, fee_tiers=[100, 500], workers=1)
    assert stamp(cache / 'history/E1.npy') == first_history
    assert (cache / 'history/E2.npy').is_file()


def test_missing_generator_data_explains_how_to_prepare_it(tmp_path):
    generator = tmp_path / 'clmm_gen'
    (generator / 'output').mkdir(parents=True)
    (generator / 'output/chartbook.html').write_text('<html></html>')
    for operation in (rl.plan, rl.prepare_features):
        with pytest.raises(FileNotFoundError, match='pipeline.generate'):
            operation(generator, tmp_path / 'output')
