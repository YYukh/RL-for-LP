"""One public runner for independent asset/fee groups and selectable agents."""

from pathlib import Path
import json

import pandas as pd

from clmm_rl.agents import ALGORITHMS
from clmm_rl.parallel import run_groups
from .results import Results
from clmm_rl.experiment import algorithm_defaults


def _available_groups(generator, assets, fee_tiers):
    folder = generator / 'output'
    required = ('manifest.json', 'history.parquet', 'scenarios.parquet')
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f'В {folder} нет рыночных данных: {", ".join(missing)}. '
            'Выполните clmm_gen/notebooks/pipeline.ipynb до pipeline.generate(OUTPUT) '
            'или перенесите готовую папку clmm_gen/output вместе с trajectories/.')
    frame = pd.read_parquet(folder / 'scenarios.parquet', columns=['asset', 'fee_bps'])
    groups = frame.groupby(['asset', 'fee_bps']).size().rename('available_paths').reset_index()
    if assets is not None:
        groups = groups.loc[groups.asset.isin([str(a).upper() for a in assets])]
    if fee_tiers is not None:
        groups = groups.loc[groups.fee_bps.isin(fee_tiers)]
    if groups.empty:
        raise ValueError('No saved synthetic markets for this selection.')
    return groups.copy()


def prepare_features(generator, cache, *, assets=None, fee_tiers=None, workers=4, options=None):
    """Reuse a feature directory in place and fill missing synthetic shards and pool histories."""
    from clmm_rl.features import prepare_groups

    generator, cache = Path(generator), Path(cache).expanduser().resolve()
    groups = _available_groups(generator, assets, fee_tiers)
    prepare_groups(generator, groups[['asset', 'fee_bps']].itertuples(index=False, name=None),
                   cache, workers=workers, options=options)
    return cache


def plan(generator, output, *, assets=None, fee_tiers=None, paths=1000):
    """List available groups and cap training paths to the available paths."""
    generator, output = Path(generator), Path(output)
    if paths is not None and (int(paths) != paths or paths < 1):
        raise ValueError('paths must be a positive integer or None.')
    groups = _available_groups(generator, assets, fee_tiers)
    available = groups.available_paths
    groups['paths'] = available if paths is None else available.clip(upper=int(paths))
    groups['output'] = [output / f'{r.asset}_fee_{r.fee_bps}_fractal' for r in groups.itertuples()]
    manifest = json.loads((generator / 'output/manifest.json').read_text())
    groups['pools'] = [', '.join(p['code'] for p in manifest['pools']
                               if p['asset'] == r.asset and p['fee_bps'] == r.fee_bps)
                       for r in groups.itertuples()]
    return groups.reset_index(drop=True)


def run(generator, output, *, assets=None, fee_tiers=None, algorithms=('DQN',),
        fixed_taus=(5, 10, 20, 40, 80), adaptive_taus=(), paths=1000,
        workers=3, references=None, use_cache=True,
        create_missing=True, decision_mode='scheduled_or_exit', **settings):
    """Train missing models once; validate existing caches before reusing them.

    `output` is an experiment root, with one folder per asset/fee group.
    `references` maps display labels to old experiment roots. They are read only.
    Changing a training parameter in a populated model folder raises an error;
    choose another output root for a different experiment.
    """
    algorithms = list(dict.fromkeys(algorithms))
    if not algorithms or set(algorithms) - ALGORITHMS.keys():
        raise ValueError(f'algorithms must be chosen from {list(ALGORITHMS)}.')
    if not (fixed_taus or adaptive_taus):
        raise ValueError('Select at least one fixed or adaptive width.')
    groups = plan(generator, output, assets=assets, fee_tiers=fee_tiers, paths=paths)
    selected = set(zip(groups.asset, groups.fee_bps))
    references = Results.reference_folders(references, selected)
    # Fail before training if a requested reference cache is incomplete.
    reference_results = Results([], references=references)
    destinations = [Path(p).resolve() for p in groups.output]
    for label, folders in references.items():
        for folder in folders:
            if any(folder == d or folder.is_relative_to(d) or d.is_relative_to(folder) for d in destinations):
                raise ValueError('New experiment folders must be separate from reference caches.')
    options = dict(settings)
    options.setdefault('verbose', False)
    required = {'hodl', 'buy_and_hold', *[f'tau_{tau}' for tau in (*fixed_taus, *adaptive_taus)]}
    covered = {(r['config']['asset'], r['config']['fee_tier']) for r in reference_results.runs.values()
               if required <= set(r.get('benchmarks', {}))}
    options.setdefault('include_benchmarks', not selected <= covered)
    algorithm_options = {a: dict(p) for a, p in (options.pop('algorithm_options', None) or {}).items()}
    for algorithm in algorithms:
        if algorithm == 'DQN':
            algorithm_options.setdefault(algorithm, {}).setdefault('n_steps', 1)
    jobs = [dict(asset=r.asset, fee_tier=int(r.fee_bps), paths=int(r.paths), output=r.output)
            for r in groups.itertuples()]
    outputs = run_groups(generator, jobs, workers=workers, algorithms=algorithms,
        fixed_taus=list(fixed_taus), adaptive_taus=list(adaptive_taus),
        algorithm_options=algorithm_options, use_cache=use_cache,
        train_missing_models=create_missing, decision_mode=decision_mode, **options)
    return Results(outputs, references=references)


def run_grid(generator, output, *, algorithms=(), reward_types=(), decision_modes=(),
             fixed_taus=(), adaptive_taus=(), fixed_decision_mode='exit_only',
             fixed=None, adaptive=None, create_missing_fixed=True, create_missing_adaptive=True,
             **settings):
    """Run independently configured fixed and adaptive families in separate directories."""
    if fixed is None:
        fixed = dict(taus=fixed_taus, algorithms=algorithms, reward_types=reward_types,
                     decision_modes=[fixed_decision_mode])
    if adaptive is None:
        adaptive = dict(taus=adaptive_taus, algorithms=algorithms, reward_types=reward_types,
                        decision_modes=decision_modes)
    jobs = []
    for family, spec, create in [('fixed', fixed, create_missing_fixed),
                                 ('adaptive', adaptive, create_missing_adaptive)]:
        unknown = set(spec) - {'taus', 'algorithms', 'decision_modes', 'reward_types'}
        if unknown:
            raise ValueError(f'{family}: unknown settings {sorted(unknown)}.')
        widths = list(spec.get('taus', ()))
        if not widths:
            continue
        agents = list(dict.fromkeys(spec['algorithms']))
        modes = list(dict.fromkeys(spec['decision_modes']))
        rewards = sorted(set(spec['reward_types']))
        if not agents or set(agents) - ALGORITHMS.keys():
            raise ValueError(f'{family}: select supported algorithms.')
        if not modes or set(modes) - {'exit_only', 'scheduled_or_exit'}:
            raise ValueError(f'{family}: select supported decision schedules.')
        if not rewards or set(rewards) - {'aggregate', 'capital'}:
            raise ValueError(f'{family}: select supported rewards.')
        for mode in modes:
            for reward in rewards:
                folder = Path(output) / family / mode / reward
                jobs.append((family, widths, agents, mode, reward, create, folder))
    if not jobs:
        raise ValueError('Select at least one fixed or adaptive width.')
    settings.setdefault('feature_cache', Path(output).parent / 'features')
    outputs = []
    references = None
    for family, widths, agents, mode, reward, create, folder in jobs:
        run_settings = dict(settings)
        if not create:
            run_settings['use_cache'] = True
        result = run(generator, folder, algorithms=agents, decision_mode=mode, reward_type=reward,
                     fixed_taus=widths if family == 'fixed' else (),
                     adaptive_taus=widths if family == 'adaptive' else (),
                     create_missing=create, references=references, **run_settings)
        outputs.extend(result.outputs)
        if any(result.runs[path].get('benchmarks') for path in result.outputs):
            references = {'benchmarks': result.outputs}
    return Results(outputs)
