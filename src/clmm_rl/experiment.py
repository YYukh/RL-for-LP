"""SB3 training on synthetic markets, native Fractal evaluation on pre-2026 history."""

from pathlib import Path
from hashlib import sha256
from collections import deque
from inspect import signature as constructor_signature, Parameter
import json
import time

import numpy as np
import pandas as pd
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from tqdm import tqdm

from clmm_rl.lp_env import LPEnv, OBSERVATIONS, aggregate_weights, DEFAULT_DRAWDOWN_WEIGHT, DEFAULT_WIN_SCORE_WEIGHT
from clmm_rl.markets import context, SavedMarkets, HistoricalMarkets, stamp
from clmm_rl.fractal_adapter import UniswapV3LPEntity
from clmm_rl.agents import ALGORITHMS, training_vector, remaining_environments
from clmm_rl._compiled_env import environment as compiled_environment
from clmm_rl import features


def signature(*values):
    return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def linear_rate(progress_remaining):
    # Kept for deserializing previously saved PPO schedules.
    return 3e-4 * (.1 + .9 * progress_remaining)


def algorithm_defaults(name):
    """Installed library defaults, excluding environment and execution arguments."""
    if name not in ALGORITHMS:
        raise ValueError(f'Choose from {list(ALGORITHMS)}.')
    execution = {'policy', 'env', 'seed', 'device', 'verbose', '_init_setup_model'}
    return {key: parameter.default for key, parameter in constructor_signature(ALGORITHMS[name].__init__).parameters.items()
            if key not in execution and parameter.default is not Parameter.empty}


def path_metrics(nav, dates, balance, accumulated_fees=0.):
    nav = np.asarray(nav)
    dates = pd.DatetimeIndex(dates)
    delta = (dates[1:] - dates[:-1]).total_seconds().to_numpy()
    if len(nav) != len(dates) or not len(delta) or not np.isfinite(delta).all() or (delta <= 0).any():
        raise ValueError('Metrics require matching equity and strictly increasing timestamps.')
    intervals, counts = np.unique(delta, return_counts=True)
    step_seconds = float(intervals[counts.argmax()])
    positive = (nav > 0).all() and np.isfinite(nav).all()
    returns = nav[1:] / nav[:-1] - 1 if positive else np.array([])
    sd = returns.std(ddof=1) if len(returns) > 1 else 0.
    losses = np.sort(-returns)[::-1]
    mass = len(losses) * .025
    cvar = float(losses @ np.clip(mass - np.arange(len(losses)), 0., 1.) / mass) if mass else np.nan
    return dict(terminal_capital=float(nav[-1]), accumulated_return=float(nav[-1] / balance - 1),
                sharpe=float(returns.mean() / sd * np.sqrt(365 * 86400 / step_seconds)) if sd > 0 else np.nan,
                max_drawdown=float(np.min(nav / np.maximum.accumulate(nav) - 1)),
                cvar_975=cvar, step_seconds=step_seconds, accumulated_fees=float(accumulated_fees))


class EpisodeSchedule:
    """Use completed dataset episodes as the clock of an SB3 schedule."""
    def __init__(self, progress, schedule):
        self.progress, self.schedule = progress, schedule

    def __call__(self, _):
        remaining = max(0., 1 - self.progress['completed'] / self.progress['total'])
        return self.schedule(remaining)


class TrainingProgress(BaseCallback):
    def __init__(self, label, file, progress, assignments, reward_window=100, patience=None, min_episodes=0,
                 progress_factory=None):
        super().__init__()
        self.label, self.file, self.rows = label, Path(file), []
        self.progress = progress
        self.assignments, self.window, self.patience = assignments, reward_window, patience
        self.recent = deque(maxlen=reward_window)
        self.window_sum, self.best_mean, self.best_episode = 0., -np.inf, 0
        self.min_episodes = min_episodes
        self.progress_factory = progress_factory

    def _on_training_start(self):
        if not hasattr(self, 'bar'):
            self.started = time.perf_counter()
            from clmm_rl.parallel import progress_bars
            self.bar = (self.progress_factory(self.label, self.progress['total']) if self.progress_factory else
                        progress_bars([self.label], total=self.progress['total'])[0])

    def _on_step(self):
        completed = False
        for info in self.locals['infos']:
            if 'episode' not in info:
                continue
            episode = info['episode']
            completed = True
            self.rows.append(dict(episode=len(self.rows) + 1, epoch=int(info['training_epoch']),
                timesteps=self.num_timesteps,
                seconds=time.perf_counter() - self.started, reward=float(episode['r']),
                terminal_capital=float(info['terminal_capital']), path=int(info['path_id']),
                accumulated_fees=float(info['accumulated_fees']),
                market_steps=int(info['market_steps']), decisions=int(episode['l']), resets=int(info['resets']),
                opening_tau=info.get('opening_tau')))
            self.progress['completed'] = len(self.rows)
            if len(self.recent) == self.window:
                self.window_sum -= self.recent[0]
            self.recent.append(float(episode['r']))
            self.window_sum += self.recent[-1]
            mean = self.window_sum / self.window if len(self.recent) == self.window else np.nan
            eligible = len(self.rows) >= self.min_episodes and np.isfinite(mean)
            if eligible:
                if mean > self.best_mean:
                    self.best_mean, self.best_episode = mean, len(self.rows)
                if (self.patience is not None and not self.progress['early_stopped']
                        and len(self.rows) - self.best_episode >= self.patience):
                    self.progress['early_stopped'] = True
                    self.progress['stop_episode'] = len(self.rows)
                    self.assignments.close()
                self.bar.set_postfix(mean=f'{mean:.3f}', best=f'{self.best_mean:.3f}',
                                     stale=len(self.rows) - self.best_episode, refresh=False)
            elif np.isfinite(mean):
                self.bar.set_postfix(mean=f'{mean:.3f}', warmup=self.min_episodes, refresh=False)
            self.rows[-1].update(rolling_reward=mean,
                                 early_stop_eligible=bool(eligible),
                                 early_stop_requested=self.progress['early_stopped'])
            self.bar.update(1)
        if self.progress['early_stopped']:
            # DummyVecEnv may have reset these slots already; discard their new,
            # unstepped paths and drain only positions that were still running.
            for i in np.flatnonzero(self.locals['dones']):
                self.training_env.set_attr('exhausted', True, indices=int(i))
        return not (completed and any(self.training_env.get_attr('exhausted')))

    def save(self):
        columns = ['episode', 'epoch', 'timesteps', 'seconds', 'reward', 'terminal_capital', 'path',
                   'market_steps', 'decisions', 'resets', 'accumulated_fees',
                   'rolling_reward', 'early_stop_eligible', 'early_stop_requested', 'opening_tau']
        pd.DataFrame(self.rows, columns=columns).to_parquet(self.file, index=False)

    def _on_training_end(self):
        self.save()


def finish_ppo_rollout(model, transition):
    """SB3 stops before storing the transition that exhausts our finite path queue."""
    buf = model.rollout_buffer
    buf.add(model._last_obs, transition['actions'].reshape(-1, 1), transition['rewards'],
            model._last_episode_starts, transition['values'], transition['log_probs'],
            action_masks=transition['action_masks'])
    capacity, size = buf.buffer_size, buf.pos
    # RolloutBuffer.add marks the last slot full without rewinding pos.
    for field in ('observations', 'actions', 'rewards', 'episode_starts', 'values',
                  'log_probs', 'action_masks', 'advantages', 'returns'):
        setattr(buf, field, getattr(buf, field)[:size])
    buf.buffer_size, buf.full = size, True
    obs = model.policy.obs_to_tensor(transition['new_obs'])[0]
    with torch.no_grad():
        last_values = model.policy.predict_values(obs)
    buf.compute_returns_and_advantage(last_values, transition['dones'])
    batch, normalize = model.batch_size, model.normalize_advantage
    samples = size * buf.n_envs
    # MaskablePPO normalizes each minibatch using its sample standard deviation.
    if samples == 1:
        model.normalize_advantage = False
    elif batch > 1 and samples % batch == 1:
        model.batch_size = batch + 1
        while samples % model.batch_size == 1:
            model.batch_size += 1
    try:
        model.train()
    finally:
        model.batch_size, model.normalize_advantage = batch, normalize
        buf.buffer_size = capacity
        buf.reset()


def train(name, data, pool, env_settings, epochs, seed, training_file, options=None, n_envs=4,
          reward_window=100, early_stop_patience=None, early_stop_start_fraction=.3, progress_factory=None,
          verbose=True,
          observation_normalization='running'):
    log = print if verbose else lambda *args, **kwargs: None
    training_file = Path(training_file)
    partial_file = training_file.with_name(training_file.stem + '_partial.parquet')
    progress = dict(completed=0, total=len(data) * epochs, early_stopped=False, stop_episode=None)
    assignments = iter((epoch, int(index)) for epoch in range(1, epochs + 1) for index in data.order)
    count = min(n_envs, progress['total'])
    environment = compiled_environment()
    vector = training_vector([Monitor(environment(data, pool, episode_source=assignments, **env_settings))
                              for _ in range(count)])
    if observation_normalization == 'structured':
        from clmm_rl.normalization import StructuredNormalize
        vector = StructuredNormalize.from_running(vector, vector.venv.positions[0].observation_names,
                                                   data.steps, vector.venv.positions[0].n)
    common = dict(policy='MlpPolicy', env=vector, seed=seed, device='cpu', verbose=0)
    params = algorithm_defaults(name) | dict(gamma=1.) | (options or {})
    if callable(params['learning_rate']):
        params['learning_rate'] = EpisodeSchedule(progress, params['learning_rate'])
    model = ALGORITHMS[name](**(common | params))
    if name == 'DQN':
        model.exploration_schedule = EpisodeSchedule(progress, model.exploration_schedule)
    start_fraction = max(early_stop_start_fraction, params['exploration_fraction']) if name == 'DQN' else early_stop_start_fraction
    min_episodes = int(np.ceil(progress['total'] * start_fraction)) if early_stop_patience is not None else 0
    width = env_settings['fixed_tau'] or "adaptive"
    callback = TrainingProgress(f"{name} τ={width}", partial_file, progress,
                                assignments, reward_window, early_stop_patience, min_episodes, progress_factory)
    try:
        api_upper_bound = progress['total'] * data.steps + 1
        while progress['completed'] < progress['total']:
            model.learn(total_timesteps=api_upper_bound - model.num_timesteps,
                        callback=callback, reset_num_timesteps=False)
            if name == 'PPO' and env_settings.get('decision_mode') == 'exit_only':
                finish_ppo_rollout(model, callback.locals)
            active = [i for i, done in enumerate(vector.get_attr('exhausted')) if not done]
            if not active:
                break
            # Only the last group shrinks. Live positions and DQN replay survive;
            # completed slots never generate waiting steps or repeat paths.
            previous_vector = vector
            model, vector = remaining_environments(model, vector, active)
            if observation_normalization == 'structured':
                from clmm_rl.normalization import resume
                model, vector = resume(model, vector, previous_vector)
        if not progress['early_stopped'] and len(callback.rows) != progress['total']:
            raise RuntimeError('Training ended before completing the requested dataset passes.')
        if progress['early_stopped']:
            log(f'{callback.label}: early stop requested at episode {progress["stop_episode"]}; '
                  f'finished {len(callback.rows)}/{progress["total"]} complete episodes.')
        partial_file.replace(training_file)
        total_timesteps = int(model.num_timesteps)
        model.training_timesteps = total_timesteps
    except BaseException:
        if hasattr(callback, 'bar'):
            callback.bar.close()
        callback.save()
        vector.close()
        raise
    finally:
        if hasattr(callback, 'bar'):
            callback.bar.close()
    vector.training, vector.norm_reward = False, False
    return model, vector


def evaluate(markets, pool, env_settings, label, model=None, normalizer=None, batch_size=32,
             compute_metrics=True, show_progress=True):
    records, curves = [], []
    with tqdm(total=int(markets.lengths.sum()), desc=label, unit='market step', disable=not show_progress) as bar:
        for left in range(0, len(markets), batch_size):
            ids = list(range(left, min(left + batch_size, len(markets))))
            envs = {i: LPEnv(markets, pool, record_equity=True, **env_settings) for i in ids}
            active = {i: envs[i].reset(options={'path': i})[0] for i in ids}
            while active:
                current = list(active)
                observations = np.stack([active[i] for i in current])
                if model is not None:
                    observations = normalizer.normalize_obs(observations)
                    masks = np.stack([envs[i].action_masks() for i in current])
                    actions = model.predict(observations, deterministic=True, action_masks=masks)[0]
                else:
                    actions = [int(not envs[i].position_open or envs[i].outside) for i in current]
                for i, action in zip(current, actions):
                    env = envs[i]
                    before = env.t
                    obs, _, done, _, info = env.step(action)
                    bar.update(env.t - before)
                    if not done:
                        active[i] = obs
                        continue
                    dates = markets.dates(i)[:env.t + 1]
                    nav = env.equity[:env.t + 1]
                    if compute_metrics:
                        records.append(dict(path=int(markets.path_ids[i]), source_pool=str(markets.sources[i]),
                            start=dates[0], end=dates[-1], steps=env.t, tvl=float(markets.tvls[i]),
                            strategy=label, resets=env.resets, opening_tau=env.opening_tau, decisions=env.decisions,
                            event_calls=env.event_calls, planned_calls=env.planned_calls,
                            **path_metrics(nav, dates, env.capital, env.account.accumulated_fees)))
                    curves.append(pd.DataFrame(dict(timestamp=dates, net_balance=nav,
                        tau=env.tau_history[:env.t + 1], action=env.action_history[:env.t + 1],
                        is_opening=np.arange(env.t + 1) == 0,
                        path=int(markets.path_ids[i]), source_pool=str(markets.sources[i]), strategy=label)))
                    env.close()
                    del active[i]
    return pd.DataFrame(records), pd.concat(curves, ignore_index=True)


def benchmark_names(config):
    return ['hodl', 'buy_and_hold', *[f'tau_{t}' for t in dict.fromkeys([*config['fixed_taus'], *config.get('adaptive_taus', [])])]]


def evaluate_benchmark(markets, pool, common, label, compute_metrics=True, show_progress=True):
    if label.startswith('tau_'):
        tau = int(label.removeprefix('tau_'))
        # A classical range reopens on every exit, regardless of the RL decision clock.
        settings = dict(initial_balance=common['initial_balance'], costs=common.get('costs'),
                        decision_mode='exit_only', decision_every=1, event_limit=None,
                        reward_type='capital', taus=[tau], fixed_tau=tau)
        return evaluate(markets, pool, settings, label, compute_metrics=compute_metrics,
                        show_progress=show_progress)
    risky_share = {'hodl': 0.5, 'buy_and_hold': 1.0}[label]
    from clmm_rl.fractal_adapter import FractalLP
    balance = common['initial_balance']
    fee = FractalLP(pool, balance, common.get('costs')).entity.effective_fee_rate
    records, curves = [], []
    for i in range(len(markets)):
        values, dates = markets.get(i), markets.dates(i)
        quantity = risky_share * balance * (1 - fee) / values[0, 0]
        cash = (1 - risky_share) * balance
        nav = cash + quantity * values[:, 0]
        nav[0] = balance  # Same pre-execution initial point as the LP curves.
        if compute_metrics:
            records.append(dict(path=int(markets.path_ids[i]), source_pool=str(markets.sources[i]),
                start=dates[0], end=dates[-1], steps=len(nav) - 1, tvl=float(markets.tvls[i]),
                strategy=label, resets=0, opening_tau=np.nan, decisions=1, event_calls=0, planned_calls=0,
                **path_metrics(nav, dates, balance)))
        action = np.full(len(nav), -1, dtype=np.int16); action[0] = 1
        curves.append(pd.DataFrame(dict(timestamp=dates, net_balance=nav, tau=np.nan, action=action,
            is_opening=np.arange(len(nav)) == 0, path=int(markets.path_ids[i]),
            source_pool=str(markets.sources[i]), strategy=label)))
    return pd.DataFrame(records), pd.concat(curves, ignore_index=True)


TRAINING_VERSION = 3


def training_inputs(config, label, generation_key, path_ids, steps, native_hash):
    algorithm = label.split('_')[0]
    fixed = None if label.endswith('_adaptive') else int(label.rsplit('_', 1)[-1])
    ids = list(map(int, path_ids))
    # Legacy key encoding only. New runs store resolved library options; these do not configure training.
    defaults = {'DQN': dict(n_steps=16, exploration_initial_eps=1., exploration_final_eps=0., exploration_fraction=.3),
                'PPO': dict(ent_coef=0.)}[algorithm]
    options = (config.get('algorithm_options') or {}).get(algorithm) or {}
    exploration = {key: options.get(key, value) for key, value in defaults.items()
                   if key.startswith('exploration') or key == 'ent_coef'}
    options = {k: v for k, v in options.items() if k not in defaults or v != defaults[k]}
    result = dict(version=TRAINING_VERSION, algorithm=algorithm, asset=config['asset'].upper(),
        fee_tier=int(config['fee_tier']), fixed_tau=fixed,
        taus=list(map(int, config['adaptive_taus'])) if fixed is None else [fixed],
        initial_position='agent_opens',
        epochs=int(config['epochs']), seed=int(config['seed']), n_envs=int(config['n_envs']),
        decision_every=config['decision_every'], event_limit=config['event_limit'],
        initial_balance=float(config.get('initial_balance', 1_000_000.)),
        reward_type=config.get('reward_type', 'capital'), costs=config.get('costs') or {},
        algorithm_options=options, exploration=exploration,
        generation_key=generation_key, paths=len(ids), steps=int(steps),
        path_ids_hash=sha256(json.dumps(ids).encode()).hexdigest(), fractal_hash=native_hash)
    if result['reward_type'] == 'aggregate':
        result['aggregate'] = dict(version=1, drawdown_weight=config['drawdown_weight'],
                                   win_score_weight=config['win_score_weight'])
    if config.get('decision_mode') == 'exit_only':
        result['decision_mode'] = 'exit_only'
    result['base_observations'] = config.get('base_observations', [])
    if config.get('features'):
        result['features'] = config['features']
    if algorithm == 'DQN':
        result['n_steps'] = int(options.get('n_steps', 16))
    if config.get('observation_normalization', 'running') != 'running':
        result['observation_normalization'] = dict(mode=config['observation_normalization'],
            code=sha256((Path(__file__).with_name('normalization.py')).read_bytes()).hexdigest())
    if config.get('early_stop_patience') is not None:
        result['early_stopping'] = dict(window=int(config.get('reward_window', 100)),
                                       patience=int(config['early_stop_patience']),
                                       start_fraction=float(config.get('early_stop_start_fraction', .3)))
    return result


def model_cache_error(previous, expected, files):
    if not previous:
        return 'модель ещё не сохранена'
    actual = previous.get('training_inputs')
    if actual is None:
        return 'нет сохранённых параметров обучения в кэше'
    changed = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
    if changed:
        return 'отличаются параметры: ' + ', '.join(changed)
    for path in files:
        if not path.exists():
            return 'отсутствует ' + path.name
        if previous.get('files', {}).get(path.name) != stamp(path):
            return 'изменён файл ' + path.name
    return None


def can_create_model(output, label, saved, allowed):
    return (allowed and label not in saved
            and not any(Path(output).glob(label + '*'))
            and not any(Path(output).glob('.' + label + '*')))


def run(generator, output, asset='ETH', fee_tier=100, fixed_taus=(5, 10, 20, 40, 80),
        adaptive_taus=(), algorithms=('DQN', 'PPO'), paths=100,
        epochs=1, episode_steps=0, decision_every=24, event_limit=2,
        seed=42, threads=1, use_cache=True, algorithm_options=None, costs=None, n_envs=4,
        reward_type='capital', initial_balance=1_000_000., reward_window=100, early_stop_patience=None,
        early_stop_start_fraction=.3, feature_groups=features.GROUPS, feature_options=None,
        feature_cache=None, feature_workers=4, data_cache_gb=2., progress_factory=None,
        include_benchmarks=True,
        train_missing_models=False, verbose=True,
        observation_normalization='running', drawdown_weight=DEFAULT_DRAWDOWN_WEIGHT,
        win_score_weight=DEFAULT_WIN_SCORE_WEIGHT, decision_mode='scheduled_or_exit'):
    log = print if verbose else lambda *args, **kwargs: None
    if int(epochs) != epochs or epochs < 1 or threads < 1 or int(n_envs) != n_envs or n_envs < 1:
        raise ValueError('epochs, n_envs and threads must be positive integers.')
    epochs = int(epochs)
    n_envs = int(n_envs)
    if int(reward_window) != reward_window or reward_window < 1:
        raise ValueError('reward_window must be a positive integer.')
    if early_stop_patience is not None and (int(early_stop_patience) != early_stop_patience or early_stop_patience < 1):
        raise ValueError('early_stop_patience must be positive, or None to disable early stopping.')
    reward_window = int(reward_window)
    early_stop_patience = None if early_stop_patience is None else int(early_stop_patience)
    if not 0 <= early_stop_start_fraction <= 1:
        raise ValueError('early_stop_start_fraction must be between 0 and 1.')
    initial_balance = float(initial_balance)
    if not np.isfinite(initial_balance) or initial_balance <= 0:
        raise ValueError('initial_balance must be positive and finite.')
    torch.set_num_threads(threads)
    algorithms = list(dict.fromkeys(algorithms))
    if not algorithms or set(algorithms) - ALGORITHMS.keys():
        raise ValueError('Choose DQN and/or PPO.')
    if decision_mode not in ('scheduled_or_exit', 'exit_only'):
        raise ValueError("decision_mode must be 'scheduled_or_exit' or 'exit_only'.")
    if decision_mode == 'exit_only':
        event_limit = None
    algorithm_options = {name: algorithm_defaults(name) | dict(gamma=1.) |
                        ((algorithm_options or {}).get(name) or {}) for name in algorithms}
    if observation_normalization not in ('running', 'structured'):
        raise ValueError('observation_normalization must be running or structured.')
    fixed_taus, adaptive_taus = list(dict.fromkeys(fixed_taus)), list(dict.fromkeys(adaptive_taus))
    variants = [(f'fixed_{tau}', int(tau), [int(tau)]) for tau in fixed_taus]
    if adaptive_taus:
        variants.append(('adaptive', None, adaptive_taus))
    if not variants:
        raise ValueError('Select at least one fixed tau.')
    if reward_type not in ('capital', 'aggregate'):
        raise ValueError('Unknown reward_type.')
    weights = aggregate_weights(drawdown_weight, win_score_weight) if reward_type == 'aggregate' else {}
    ctx = context(generator, asset, fee_tier)
    available = set(ctx['settings'].get('taus', [5, 10, 20, 40, 80]))
    if (set(fixed_taus) | set(adaptive_taus)) - available:
        raise ValueError(f'Choose tau values from {sorted(available)}.')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    config = dict(asset=asset, fee_tier=int(fee_tier), fixed_taus=fixed_taus, adaptive_taus=adaptive_taus,
                  algorithms=algorithms, paths=paths, epochs=epochs, episode_steps=episode_steps,
                  decision_every=decision_every, event_limit=event_limit, initial_position='agent_opens',
                  seed=seed, threads=threads, n_envs=n_envs, algorithm_options=algorithm_options, costs=costs,
                  reward_type=reward_type, initial_balance=initial_balance,
                  reward_window=reward_window, early_stop_patience=early_stop_patience,
                  early_stop_start_fraction=early_stop_start_fraction,
                  include_benchmarks=include_benchmarks,
                  base_observations=list(OBSERVATIONS))
    config.update(weights)
    config['decision_mode'] = decision_mode
    if observation_normalization != 'running':
        config['observation_normalization'] = observation_normalization
    config.update(feature_groups=list(feature_groups), feature_options=features.DEFAULTS | (feature_options or {}),
                  feature_cache=str(Path(feature_cache or output.parent / 'features').resolve()))
    code = ''.join(Path(__file__).with_name(name + '.py').read_text()
                   for name in ['experiment', 'markets', 'lp_env', 'fractal_adapter', 'agents',
                                'features'])
    import inspect
    native = Path(inspect.getfile(UniswapV3LPEntity))
    native_sources = [native, native.parents[1] / 'models/uniswap_v3_fees.py',
                      native.parents[2] / 'base/entity.py']
    native_hash = sha256(b''.join(p.read_bytes() for p in native_sources)).hexdigest()
    run_file = output / 'run.json'
    old = json.loads(run_file.read_text()) if run_file.exists() else {}
    saved = old.get('models', {})
    metadata = dict(config=config, calibration_end=ctx['calibration_end'], history_before=ctx['history_before'],
                    pools=ctx['entries'], fractal_source=str(native), fractal_hash=native_hash,
                    models=saved, complete=False)
    data = SavedMarkets(ctx, paths, episode_steps, seed)
    real = HistoricalMarkets(ctx)
    if feature_groups:
        methods = (LPEnv._observation, LPEnv._account_observation, LPEnv._policy_observation)
        definition = signature(features.observation_identity(feature_options), *map(inspect.getsource, methods))
        # The earlier key included reward code. These exact default observation formulas
        # and windows are identical to the ones used by the existing model caches.
        if definition == '41a7e5aaad11ca988dbe7cc93061aab65154971b932edd994779757bab9e7560':
            definition = 'bde300e4184367c3f07c17656bae33329ae9a3c31ae569292f9a7ba5795af12a'
        if use_cache:
            for variant, fixed, _ in variants:
                for algorithm in algorithms:
                    label = algorithm + '_' + variant
                    if can_create_model(output, label, saved, train_missing_models):
                        continue
                    if not saved.get(label):
                        data.close()
                        raise ValueError(f'{label}: USE_CACHE=True, обучение не запущено: '
                                         'нет сохранённой модели или обнаружен незавершённый кэш. '
                                         'Существующие файлы не перезаписаны.')
                    prior = saved.get(label, {}).get('training_inputs', {}).get('features', {})
                    if prior.get('definition') != definition or prior.get('groups') != list(feature_groups) or prior.get('options') != config['feature_options']:
                        data.close()
                        raise ValueError(f'{label}: USE_CACHE=True, обучение не запущено: изменились признаки. '
                                         'Для новых признаков нужно явно поставить USE_CACHE=False.')
        features.prepare(ctx, config['feature_cache'], workers=feature_workers, options=feature_options, verbose=verbose)
        data = features.FeaturedMarkets(data, config['feature_cache'], feature_groups, feature_options, cache_gb=data_cache_gb)
        real = features.FeaturedMarkets(real, config['feature_cache'], feature_groups, feature_options, scaler=data.scaler)
        config['features'] = dict(definition=definition, groups=list(feature_groups), columns=data.feature_names,
                                 policy_columns=list(features.POLICY_NAMES) if data.policy_features else [],
                                 options=config['feature_options'], scaler=data.scaler)
    pool, balance = ctx['pool'], initial_balance
    reuse = {}
    if use_cache:
        # Check all requested models before starting even one new training run.
        for variant, fixed, _ in variants:
            for name in algorithms:
                label = name + '_' + variant
                if can_create_model(output, label, saved, train_missing_models):
                    reuse[label] = False
                    continue
                inputs = training_inputs(config, label, ctx['source']['generate']['key'],
                                         data.path_ids, data.steps, native_hash)
                error = model_cache_error(saved.get(label, {}), inputs,
                    [output / f'{label}.zip', output / f'{label}_normalization.pkl'])
                if error:
                    data.close()
                    raise ValueError(f'{label}: USE_CACHE=True, обучение не запущено: {error}. '
                                     'Существующие веса не перезаписаны.')
                reuse[label] = True
    metadata.update(path_ids=data.path_ids.tolist(), available_paths=len(ctx['plan']),
                    history_pools=len(real), history_steps=int(real.lengths.sum()))
    log(f'{asset}, fee {int(fee_tier) / 10000:g}%: {len(data):,} synthetic training paths; '
          f'{len(variants) * len(algorithms)} agents; {min(n_envs, len(data) * epochs)} environments; '
          f'up to {epochs} dataset passes '
          f'({len(data) * epochs:,} full episodes per agent).')
    log(f'Historical evaluation: {len(real):,} pools, one equity per pool; '
          f'{ctx["history"].interval_start.min()} — {ctx["history"].timestamp.max()}.')
    tables, chosen_models = [], {}
    common_env = dict(initial_balance=balance, decision_every=decision_every, event_limit=event_limit,
                      costs=costs, reward_type=reward_type, decision_mode=decision_mode, **weights)
    requested = [name + '_' + variant for variant, _, _ in variants for name in algorithms]
    complete_cache = use_cache and old.get('complete') and old.get('config') == config
    complete_cache = complete_cache and old.get('active_models', list(saved)) == requested
    if complete_cache:
        for label in requested:
            previous = saved[label]
            files = [output / f'{label}_{suffix}.parquet' for suffix in ['metrics', 'equity']]
            key = signature(previous['key'], stamp(output / f'{label}.zip'),
                            stamp(output / f'{label}_normalization.pkl'), ctx['source']['prepare'], code, native_hash)
            complete_cache &= previous.get('evaluation_key') == key and all(
                f.exists() and previous.get('evaluation_files', {}).get(f.name) == stamp(f) for f in files)
        for label in benchmark_names(config) if include_benchmarks else []:
            previous = old.get('benchmarks', {}).get(label, {})
            complete_cache &= previous.get('key') == signature(ctx['source']['prepare'], common_env, label, code, native_hash)
            complete_cache &= all((output / name).exists() and stamp(output / name) == expected
                                  for name, expected in previous.get('files', {}).items())
        complete_cache &= all((output / name).exists() for name in ['metrics.parquet', 'summary.csv'])
        if complete_cache:
            data.close()
            return output
    # Validate the environment before launching any training.
    for _, fixed, grid in variants:
        LPEnv(data, pool, taus=grid, fixed_tau=fixed, **common_env)
    try:
        for variant, fixed, grid in variants:
            for name in algorithms:
                env_settings = dict(**common_env, fixed_tau=fixed, taus=grid)
                label = name + '_' + variant
                target, norm_file = output / f'{label}.zip', output / f'{label}_normalization.pkl'
                training_file = output / f'{label}_training.parquet'
                inputs = training_inputs(config, label, ctx['source']['generate']['key'],
                                         data.path_ids, data.steps, native_hash)
                train_key = signature(inputs)
                previous = saved.get(label, {})
                files = [target, norm_file, training_file]
                if reuse.get(label, False):
                    error = model_cache_error(previous, inputs, [target, norm_file])
                    if error:
                        raise ValueError(f'{label}: USE_CACHE=True, обучение не запущено: {error}. '
                                         'Для нового обучения явно поставь USE_CACHE=False.')
                    model = ALGORITHMS[name].load(target, device='cpu')
                    normalizer = VecNormalize.load(norm_file, DummyVecEnv([lambda: LPEnv(data, pool, **env_settings)]))
                    normalizer.training, normalizer.norm_reward = False, False
                    log(label + ': saved model loaded')
                else:
                    started = time.perf_counter()
                    model, normalizer = train(name, data, pool, env_settings, epochs, seed,
                                               training_file, (algorithm_options or {}).get(name), n_envs=n_envs,
                                               reward_window=reward_window, early_stop_patience=early_stop_patience,
                                               early_stop_start_fraction=early_stop_start_fraction,
                                               progress_factory=progress_factory,
                                               verbose=verbose,
                                               observation_normalization=observation_normalization)
                    model.save(target); normalizer.save(norm_file)
                    history = pd.read_parquet(training_file)
                    saved[label] = dict(key=train_key, training_inputs=inputs, seconds=time.perf_counter() - started,
                        timesteps=int(getattr(model, 'training_timesteps', model.num_timesteps)),
                        selected_timesteps=int(model.num_timesteps),
                        completed_episodes=len(history),
                        visited_paths=int(history.path.nunique()),
                        completed_epochs=int(history.groupby('epoch').size().eq(len(data)).sum()),
                        stopped_early=len(history) < len(data) * epochs,
                        stop_requested_episode=int(history.loc[history.early_stop_requested, 'episode'].iloc[0])
                            if history.early_stop_requested.any() else None,
                        best_rolling_reward=float(history.loc[history.early_stop_eligible, 'rolling_reward'].max())
                            if history.early_stop_eligible.any() else None,
                        files={p.name: stamp(p) for p in files})
                chosen_models[label] = saved[label]
                save_json(run_file, metadata)
                eval_key = signature(train_key, stamp(target), stamp(norm_file), ctx['source']['prepare'], code, native_hash)
                metric_file = output / f'{label}_metrics.parquet'
                curve_file = output / f'{label}_equity.parquet'
                try:
                    if (use_cache and saved[label].get('evaluation_key') == eval_key
                            and all(p.exists() and saved[label].get('evaluation_files', {}).get(p.name) == stamp(p)
                                    for p in [metric_file, curve_file])):
                        table, curves = pd.read_parquet(metric_file), pd.read_parquet(curve_file)
                        log(label + ': saved historical evaluation loaded')
                    else:
                        table, curves = evaluate(real, pool, env_settings, label, model, normalizer,
                                                 show_progress=verbose and progress_factory is None)
                        table.to_parquet(metric_file, index=False); curves.to_parquet(curve_file, index=False)
                        saved[label].update(evaluation_key=eval_key,
                            evaluation_files={p.name: stamp(p) for p in [metric_file, curve_file]})
                        save_json(run_file, metadata)
                    tables.append(table)
                finally:
                    normalizer.close()
        for label in benchmark_names(config) if include_benchmarks else []:
            key = signature(ctx['source']['prepare'], common_env, label, code, native_hash)
            metric_file, curve_file = output / f'{label}_metrics.parquet', output / f'{label}_equity.parquet'
            prior = old.get('benchmarks', {}).get(label, {})
            if use_cache and prior.get('key') == key and all(
                    p.exists() and prior.get('files', {}).get(p.name) == stamp(p) for p in [metric_file, curve_file]):
                table, curves = pd.read_parquet(metric_file), pd.read_parquet(curve_file)
            else:
                table, curves = evaluate_benchmark(getattr(real, 'base', real), pool, common_env, label,
                                                  show_progress=verbose and progress_factory is None)
                table.to_parquet(metric_file, index=False); curves.to_parquet(curve_file, index=False)
            metadata.setdefault('benchmarks', {})[label] = dict(key=key,
                files={p.name: stamp(p) for p in [metric_file, curve_file]})
            tables.append(table)
            save_json(run_file, metadata)
    finally:
        data.close()
    metrics = pd.concat(tables, ignore_index=True)
    metrics.to_parquet(output / 'metrics.parquet', index=False)
    metrics[['source_pool', 'strategy', 'start', 'end', 'steps', 'accumulated_return', 'terminal_capital',
             'sharpe', 'max_drawdown', 'cvar_975', 'accumulated_fees', 'opening_tau', 'resets']].sort_values(
                 ['source_pool', 'strategy']).to_csv(output / 'summary.csv', index=False)
    metadata.update(models=saved, active_models=list(chosen_models), complete=True)
    save_json(run_file, metadata)
    return output

