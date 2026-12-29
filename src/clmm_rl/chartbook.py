"""Standalone chartbook from completed caches; no training or backtest calls."""

from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs
import plotly.graph_objects as go

GROUPS = {'tau': 'τ-reset', 'fixed': 'Hold/Reset', 'adaptive': 'Adaptive τ'}
METRICS = ['terminal_capital', 'accumulated_return', 'sharpe', 'max_drawdown',
           'cvar_975', 'accumulated_fees', 'resets']
DESCRIPTIONS = {
 'from_lower':'Положение цены относительно нижней границы', 'to_upper':'Положение цены относительно верхней границы',
 'since_reset':'Время после перестановки в единицах N', 'events_left':'Остаток событийных вызовов K',
 'until_planned':'Время до планового вызова в единицах N', 'tau':'Текущий τ относительно максимального доступного',
 'capital_ratio':'Капитал / начальный капитал', 'cash_share':'Доля денежных средств в капитале',
 'liquidity_share':'Доля позиции в активной ликвидности', 'time_remaining':'Оставшаяся доля эпизода',
 'sma':'Скользящая средняя цены', 'ema':'Экспоненциальная средняя цены', 'ema_deviation':'Отклонение цены от EMA',
 'ema_slope':'Наклон EMA', 'rsi':'RSI Уайлдера', 'price_z':'Локальный Z-score цены',
 'autocorrelation':'Автокорреляция доходностей', 'directional_efficiency':'Направленность движения цены',
 'mean_deviation':'Отклонение цены от скользящей средней', 'volatility':'Реализованная волатильность',
 'variance':'Сумма квадратов доходностей', 'volatility_ratio':'Короткая волатильность / основная',
 'long_volatility_ratio':'Основная волатильность / длинная', 'close_range':'Размах наблюдаемых Close',
 'volatility_of_volatility':'Изменчивость волатильности', 'upside_volatility':'Верхняя полуволатильность',
 'downside_volatility':'Нижняя полуволатильность', 'maximum_return':'Максимальная абсолютная доходность окна',
 'volatility_z':'Z-score волатильности', 'liquidity':'Активная ликвидность', 'liquidity_z':'Z-score ликвидности',
 'liquidity_ratio':'Ликвидность / скользящая средняя', 'rolling_volume':'Объём за окно',
 'volume_z':'Z-score объёма', 'volume_ratio':'Объём / скользящая средняя', 'rolling_fees':'Комиссии за окно',
 'fees_z':'Z-score комиссий', 'fees_ratio':'Комиссии / скользящая средняя',
 'hour_sin':'Час UTC: sin', 'hour_cos':'Час UTC: cos', 'weekday_sin':'День недели: sin',
 'weekday_cos':'День недели: cos', 'weekend':'Выходной день UTC', 'position_tau_log':'Логарифмическая полуширина',
 'distance_lower':'Расстояние до нижней границы', 'distance_upper':'Расстояние до верхней границы',
 'relative_price':'Относительное положение цены в диапазоне', 'in_range':'Цена внутри диапазона',
 'steps_since_reset':'Шаги после открытия или RESET', 'steps_outside':'Последовательные шаги вне диапазона',
 'in_range_share':'Доля шагов внутри диапазона', 'return_since_reset':'Изменение цены с открытия позиции',
 'position_il':'IL относительно исходных количеств токенов', 'position_net_return':'Доходность с открытия позиции',
 'reset_frequency':'Частота RESET за окно',
}


COLORS = {5: '#342f87', 10: '#6351a1', 20: '#924e8a', 40: '#b26496', 80: '#c47d9c',
          'DQN': '#d78369', 'PPO': '#7e6553',
          'hodl': '#45414e', 'buy_and_hold': '#b47847'}
MODELS = ('DQN', 'PPO')


def label(name):
    base, _, run = name.partition('@')
    if base == 'hodl':
        text = 'HODL · 50/50'
    elif base == 'buy_and_hold':
        text = 'Buy & Hold · 100% актива'
    elif base.startswith('tau_'):
        text = 'τ-reset · ' + base.split('_')[1]
    else:
        text = base.replace('_fixed_', ' · τ=').replace('_adaptive', ' · Adaptive τ')
    return text + (' · ' + run if run else '')


def color(name, group=None):
    name, _, reference = name.partition('@')
    if name == 'buy_and_hold':
        return COLORS[name]
    algorithm = name.split('_')[0]
    if '_fixed_' in name or name.startswith('tau_'):
        return COLORS.get(int(name.rsplit('_', 1)[-1]), '#6351a1')
    if name == 'DQN_adaptive' and 'capital' in reference:
        return '#924e8a' if 'scheduled_or_exit' in reference else '#427287'
    if name == 'DQN_adaptive' and 'scheduled_or_exit' in reference:
        return '#342f87'
    return COLORS[algorithm]


def style(fig):
    fig.update_layout(template='plotly_white', height=470,
        font=dict(family='PT Sans, Trebuchet MS, sans-serif', color='#282436'),
        title_font_color='#342f87', paper_bgcolor='white', plot_bgcolor='white',
        margin=dict(l=65, r=25, t=85, b=65), hovermode='x unified',
        legend=dict(groupclick='togglegroup'))
    fig.update_xaxes(gridcolor='#eee8f0', zeroline=False)
    fig.update_yaxes(gridcolor='#eee8f0', zeroline=False)


def pool_selector(fig, groups, title):
    buttons = [dict(label=g, method='update', args=[dict(visible=[t.meta == g for t in fig.data]),
                    dict(title=title + ' · ' + g)]) for g in groups]
    fig.update_layout(title=title + ' · ' + groups[0],
        updatemenus=[dict(buttons=buttons, x=0, y=1.18, xanchor='left')])


def plot_rewards(training, reward_window=100):
    if int(reward_window) != reward_window or reward_window < 1:
        raise ValueError('reward_window must be a positive integer.')
    rewards = go.Figure()
    tables = [part for _, part in training.groupby(['group', 'strategy'], sort=False)]
    for table in tables:
        if table.empty:
            continue
        name, group = table.strategy.iloc[0], table.group.iloc[0]
        text = group + ' · ' + label(name)
        unit = '' if table.reward_type.iloc[0] == 'aggregate' else '%'
        mean = table.reward.rolling(reward_window, min_periods=reward_window).mean()
        rewards.add_trace(go.Scatter(x=table.episode, y=table.reward, mode='lines',
            name=text + ' · эпизод', legendgroup=text, showlegend=not mean.notna().any(), opacity=.25,
            line=dict(color=color(name, group), width=1.2, dash='solid'),
            hovertemplate='Эпизод %{x}<br>Награда: %{y:.3f}' + unit + '<extra>%{fullData.name}</extra>'))
        if mean.notna().any():
            rewards.add_trace(go.Scatter(x=table.episode, y=mean, mode='lines',
                name=text + f' · MA{reward_window}', legendgroup=text,
                line=dict(color=color(name, group), width=2.5, dash='solid'),
                hovertemplate=f'Эпизод %{{x}}<br>Среднее за {reward_window}: %{{y:.3f}}{unit}<extra>%{{fullData.name}}</extra>'))
    objectives = {t.reward_type.iloc[0] for t in tables if not t.empty}
    objective = {'aggregate': 'агрегированная награда', 'capital': 'доходность эпизода', 'accumulated_fees': 'накопленные комиссии эпизода'}
    title = objective.get(next(iter(objectives)), 'награда эпизода') if len(objectives) == 1 else 'награда эпизода'
    rewards.update_layout(title='Обучение · ' + title,
                          xaxis_title='Завершённый обучающий эпизод', yaxis_title='Награда, пункты' if 'aggregate' in objectives else 'Награда, % начального капитала')
    if training.empty:
        rewards.add_annotation(text='Журнал завершённых обучающих эпизодов отсутствует.', showarrow=False)
    style(rewards)
    return rewards


def plot_equity(history, title='Проверка до 2026 года'):
    equity = go.Figure()
    groups = []
    for (group, source), table in history.groupby(['group', 'source_pool'], sort=False):
        selection = group + ' · ' + source
        groups.append(selection)
        for name, part in table.groupby('strategy', sort=False):
            if part.path.nunique() != 1:
                raise ValueError('Rebuild historical backtests: expected one equity per pool.')
            part = part.sort_values('timestamp')
            x = part.timestamp.tolist()
            y = (part.net_balance / part.net_balance.iloc[0]).tolist()
            equity.add_trace(go.Scatter(x=x, y=y, mode='lines', name=label(name), legendgroup=name,
                visible=selection == groups[0], meta=selection, connectgaps=False,
                line=dict(color=color(name, group), width=2.5 if name.startswith(MODELS) else 1.5,
                          dash='dash' if name.startswith('tau_') else 'solid'),
                hovertemplate='%{x}<br>Капитал / начальный: %{y:.4f}<extra>%{fullData.name}</extra>'))
    pool_selector(equity, groups, title)
    equity.update_layout(xaxis_title='Дата', yaxis_title='Капитал / начальный капитал')
    style(equity)
    return equity


def plot_actions(history, title='Выбор действий до 2026 года'):
    if not {'tau', 'action'} <= set(history.columns):
        raise ValueError('В кэше ещё нет действий. Пересчитай историческую проверку с USE_CACHE=True; '
                         'сохранённые модели переобучаться не будут.')
    history = history.loc[~history.strategy.isin(['hodl','buy_and_hold'])].copy()
    fig, groups = go.Figure(), []
    for (group, source), table in history.groupby(['group', 'source_pool'], sort=False):
        selection = group + ' · ' + source
        groups.append(selection)
        for name, part in table.groupby('strategy', sort=False):
            part = part.sort_values('timestamp')
            # Older benchmark logs also recorded scheduled calls with no transaction.
            acted = part.action.gt(0) if name.startswith('tau_') else part.action.ge(0)
            selected = part.loc[acted | part.index.isin([part.index[-1]])]
            opening = selected.get('is_opening', pd.Series(False, index=selected.index))
            actions = np.where(opening, 'OPEN', np.where(selected.action.gt(0), 'RESET',
                               np.where(selected.action.eq(0), 'HOLD', 'Конец периода')))
            fig.add_trace(go.Scatter(x=selected.timestamp, y=selected.tau, mode='lines',
                name=label(name), legendgroup=name, meta=selection, visible=selection == groups[0],
                customdata=actions,
                line=dict(color=color(name, group), width=2.5,
                          shape='hv', dash='dash' if name.startswith('tau_') else 'solid'),
                hovertemplate='%{x}<br>τ = %{y}<br>%{customdata}<extra>%{fullData.name}</extra>'))
            if name.startswith(MODELS):
                opening = part.get('is_opening', pd.Series(False, index=part.index))
                resets = part.loc[part.action.gt(0) & ~opening]
                fig.add_trace(go.Scatter(x=resets.timestamp, y=resets.tau, mode='markers',
                    name=label(name) + ' · RESET', legendgroup=name, meta=selection,
                    visible=selection == groups[0], showlegend=False,
                    marker=dict(color=color(name, group), size=7, symbol='circle-open'),
                    hovertemplate='%{x}<br>RESET · τ = %{y}<extra>%{fullData.name}</extra>'))
                opened = part.loc[opening]
                if not opened.empty:
                    fig.add_trace(go.Scatter(x=opened.timestamp, y=opened.tau, mode='markers',
                        name=label(name) + ' · OPEN', legendgroup=name, meta=selection,
                        visible=selection == groups[0], showlegend=False,
                        marker=dict(color=color(name, group), size=8, symbol='diamond'),
                        hovertemplate='%{x}<br>OPEN · τ = %{y}<extra>%{fullData.name}</extra>'))
    pool_selector(fig, groups, title)
    fig.update_layout(xaxis_title='Дата', yaxis_title='τ действующего диапазона')
    style(fig)
    fig.update_yaxes(tickmode='array', tickvals=sorted(history.tau.unique()))
    return fig


def number(value):
    return float(value) if value is not None and pd.notna(value) and math.isfinite(float(value)) else None


def kind(name):
    if name.startswith('tau_'): return 'tau'
    if name.endswith('_adaptive'): return 'adaptive'
    if '_fixed_' in name: return 'fixed'
    if name in ('hodl', 'buy_and_hold'): return 'spot'
    raise ValueError(f'Unknown strategy: {name}')


def title(name, reference=''):
    if '_fixed_' in name:
        text = name.split('_')[0] + ' · Hold/Reset · τ=' + name.rsplit('_', 1)[-1]
    else:
        text = label(name)
    return text + (' · ' + reference if reference else '')


def feature_rows(cfg, saved):
    inputs = saved.get('training_inputs', {})
    f = inputs.get('features', cfg.get('features')) or {}
    base = inputs.get('base_observations', cfg.get('base_observations', []))
    names = [*base, *f.get('columns', []), *f.get('policy_columns', [])]
    names += ['missing:' + name for name in [*f.get('columns', []), *f.get('policy_columns', [])]]
    categories = {'price':'Цена', 'volatility':'Волатильность', 'pool':'Пул', 'time':'Время', 'missing':'Маска пропуска'}
    rows = []
    for name in names:
        key = name.split(':')[-1]
        description = DESCRIPTIONS.get(key, 'Доходность за ' + key[7:] + ' шагов' if key.startswith('return_') else key)
        if name.startswith('missing:'): description = '1 — признак отсутствует или ещё не прогрет; 0 — доступен'
        rows.append([categories.get(name.split(':')[0], 'Состояние позиции'), name, description])
    return rows, f.get('options', cfg.get('feature_options', {}))


def thin(y, limit=2400):
    """Keep first/last and local extrema for display; saved metrics remain exact."""
    if len(y) <= limit: return np.arange(len(y))
    edges = np.linspace(0, len(y), limit // 2, dtype=int)
    indices = [0, len(y)-1]
    for a,b in zip(edges[:-1], edges[1:]):
        if b>a: indices.extend([a+int(np.argmin(y[a:b])), a+int(np.argmax(y[a:b]))])
    return np.unique(indices)


def payload(results, reward_window=100):
    if int(reward_window) != reward_window or reward_window < 1:
        raise ValueError('reward_window must be a positive integer.')
    main = { (results.runs[p]['config']['asset'], results.runs[p]['config']['fee_tier']): results.runs[p] for p in results.outputs }
    pools, training, seen, dates = {}, [], set(), {}
    sources = [('', results.outputs), *results.references.items()]
    for reference, folders in sources:
        for folder in folders:
            run=results.runs[folder]; cfg=run['config']; group=(cfg['asset'],cfg['fee_tier'])
            if group not in main: continue
            if cfg.get('validation_source') == 'history':
                raise ValueError('A run selected on real history cannot be included in this chartbook.')
            expected=main[group]['config']
            fields = ['initial_balance', 'decision_every', 'costs']
            if cfg.get('decision_mode') == expected.get('decision_mode'):
                fields.append('event_limit')
            for field in fields:
                if (cfg.get(field) or {}) != (expected.get(field) or {}):
                    raise ValueError(f'{folder}: comparison differs in {field}.')
            group_label=f'{group[0]} · {group[1]/10000:g}%'
            for pool in run['pools']:
                key=group_label+' · '+pool['code']
                pools.setdefault(key,dict(id=key,code=pool['code'],group=group_label,
                    label=f"{pool['code']} · {pool.get('symbol0',group[0])}/{pool.get('symbol1','USD')} · {pool.get('chain','')} · {group[1]/10000:g}%", series=[]))
            for name in [*run.get('active_models',run['models']), *run.get('benchmarks',{})]:
                display=results.series_id(name, cfg, reference)
                identity=(group,display)
                if identity in seen: continue
                seen.add(identity)
                family=kind(name); algorithm=name.split('_')[0] if family in ('fixed', 'adaptive') else None
                variant=display.partition('@')[2] or (cfg.get('reward_type', 'capital') if algorithm else '')
                meta=dict(id=display,name=title(name,variant),kind=family,algorithm=algorithm,
                          reward_type=cfg.get('reward_type', 'capital') if algorithm else None,
                          color=color(display,group_label))
                if name in run['models']:
                    file=folder/f'{name}_training.parquet'
                    t=pd.read_parquet(file) if file.exists() else pd.DataFrame()
                    features,options=feature_rows(cfg,run['models'][name])
                    item=dict(meta,id=group_label+'|'+display,group=group_label,features=features,options=options,
                              episodes=[],reward=[],average=[])
                    if not t.empty:
                        item.update(episodes=t.episode.astype(int).tolist(),reward=[number(x) for x in t.reward],
                                    average=[number(x) for x in t.reward.rolling(int(reward_window)).mean()])
                    training.append(item)
                metrics=pd.read_parquet(folder/f'{name}_metrics.parquet')
                equity=pd.read_parquet(folder/f'{name}_equity.parquet')
                for source, part in equity.groupby('source_pool',sort=False):
                    key=group_label+' · '+source
                    if key not in pools: raise ValueError(f'Unknown source pool: {source}')
                    part=part.sort_values('timestamp')
                    if part.path.nunique()!=1: raise ValueError('Expected one historical equity per pool.')
                    x=pd.DatetimeIndex(part.timestamp)
                    if not (x < pd.Timestamp('2026-01-01',tz='UTC')).all(): raise ValueError('History after the cutoff is excluded.')
                    if key in dates and not dates[key].equals(x): raise ValueError(f'{key}: historical dates differ.')
                    dates[key]=x
                    row=metrics.loc[metrics.source_pool.eq(source)]
                    if len(row)!=1: raise ValueError(f'{key}/{name}: expected one metric row.')
                    row=row.iloc[0]; y=part.net_balance.to_numpy(dtype=float)
                    if not np.isclose(y[0],cfg['initial_balance']): raise ValueError('Initial capital differs.')
                    ms=x.as_unit('ms').asi8; indices=thin(y)
                    action=part.action.to_numpy(); tau=part.tau.to_numpy()
                    changes=np.r_[True,tau[1:]!=tau[:-1]] if family!='spot' else np.zeros(len(tau),dtype=bool)
                    changes[-1]=True
                    opened=part.get('is_opening',pd.Series(np.arange(len(part))==0,index=part.index)).to_numpy(dtype=bool)
                    resets=(action>0)&~opened
                    pools[key]['series'].append(dict(meta,x=ms[indices].tolist(),y=(y[indices]/cfg['initial_balance']).tolist(),
                        actions=dict(x=ms[changes].tolist(),y=[number(v) for v in tau[changes]],
                                     resets_x=ms[resets].tolist(),resets_y=[number(v) for v in tau[resets]]),
                        metrics={field:number(row.get(field)) for field in METRICS},
                        step_seconds=number(row.get('step_seconds')),start=x[0].isoformat(),end=x[-1].isoformat()))
    if not pools: raise ValueError('No completed results to report.')
    order={'tau':0,'fixed':1,'adaptive':2,'spot':3}
    for p in pools.values():p['series'].sort(key=lambda s:(order[s['kind']],s['name']))
    return dict(pools=list(pools.values()),training=training,reward_window=int(reward_window),groups=GROUPS)


def build_report(results, destination=None, *, references=None, reward_window=100, comparison=None):
    from .results import Results, load
    if not isinstance(results, Results): results=load(results,references=references)
    content=payload(results,reward_window)
    content['comparison'] = [] if comparison is None else comparison.to_dict('records')
    destination=Path(destination or results.outputs[0].parent/'chartbook.html')
    encoded=json.dumps(content,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    html=Path(__file__).with_name('chartbook.html').read_text()
    html=html.replace('__PLOTLY_JS__',get_plotlyjs()).replace('__DATA__',encoded)
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_suffix('.html.tmp');temporary.write_text(html);temporary.replace(destination)
    return destination
