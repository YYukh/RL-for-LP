"""The chartbook's metric definitions and filters, displayed without saving files."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import generator as gen
from .chartbook import LABELS, COLORS, _distribution


def quality_table(validation, pools, config):
    frame = validation.loc[validation.split.eq('validation') & ~validation.is_stress]
    return gen.bootstrap(frame, gen.QUALITY, pools, config)


def plot_quality(validation, pools, config, asset=None):
    frame = validation.loc[validation.split.eq('validation') & ~validation.is_stress]
    if asset:
        frame = frame.loc[frame.asset.eq(asset)]
    figure = make_subplots(rows=1, cols=4, subplot_titles=[LABELS[name] for name in gen.QUALITY])
    for i, field in enumerate(gen.QUALITY):
        for series, color in [('historical', '#447e79'), ('synthetic', COLORS[i])]:
            rows = frame.loc[frame.series.eq(series)]
            values = rows[field].to_numpy(dtype=float)
            valid = np.isfinite(values)
            if not valid.any():
                continue
            weights = gen.observation_weights(rows, pools, config['asset_weights'])
            figure.add_trace(go.Histogram(x=values[valid], y=weights[valid], histfunc='sum', histnorm='probability density',
                                          name=series, marker_color=color, opacity=.4, showlegend=i == 0), row=1, col=i + 1)
            mean = np.average(values[valid], weights=weights[valid])
            figure.add_vline(x=mean, line_color=color, line_dash='dash' if series == 'synthetic' else 'solid', row=1, col=i + 1)
    figure.update_layout(template='plotly_white', barmode='overlay', height=360, margin=dict(t=60,b=35))
    return figure


def plot_trajectory(market):
    figure = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=.04,
                           subplot_titles=['Цена', 'Активная ликвидность', 'Объём', 'Комиссии'])
    for i, name in enumerate(['price', 'liquidity', 'volume', 'fees']):
        figure.add_trace(go.Scatter(x=market.index, y=market[name], mode='lines', line=dict(color=COLORS[i], width=1)), row=i + 1, col=1)
    figure.update_layout(template='plotly_white', height=850, showlegend=False)
    return figure


def plot_fan(scenarios, selected=0, asset=None):
    paths = [frame for frame in scenarios if asset is None or frame.attrs['asset'] == asset]
    if not paths:
        raise ValueError('No paths for selected asset.')
    points = np.unique(np.linspace(0, len(paths[0]) - 1, min(361, len(paths[0]))).round().astype(int))
    figure = go.Figure()
    for i, frame in enumerate(paths[:100]):
        figure.add_trace(go.Scatter(x=points, y=frame.price.to_numpy()[points] / frame.price.iloc[0], mode='lines',
                                    line=dict(color='#342f87', width=.7), opacity=.2, showlegend=False))
    prices = np.stack([frame.price.to_numpy()[points] / frame.price.iloc[0] for frame in paths])
    figure.add_trace(go.Scatter(x=points, y=prices.mean(axis=0), mode='lines', name='Среднее', line=dict(color='black', dash='dash')))
    chosen = scenarios[selected]
    if asset is None or chosen.attrs['asset'] == asset:
        figure.add_trace(go.Scatter(x=points, y=chosen.price.to_numpy()[points] / chosen.price.iloc[0], mode='lines',
                                    name=f'Сценарий {selected}', line=dict(color='#bb895b', width=2)))
    figure.update_layout(template='plotly_white', height=420, xaxis_title='Часы', yaxis_title='Цена / начальная цена')
    return figure


def plot_backtests(metrics, pools, config, asset=None, tau=None, scope='weekly'):
    rows = metrics.loc[metrics.scope.eq(scope)]
    if asset:
        rows = rows.loc[rows.asset.eq(asset)]
    if tau is not None:
        rows = rows.loc[rows.tau.eq(tau)]
    fields = ['accumulated_return', 'sharpe', 'max_drawdown', 'cvar_975']
    figure = make_subplots(rows=1, cols=4, subplot_titles=[LABELS[name] for name in fields])
    for i, field in enumerate(fields):
        for (width, series), part in rows.groupby(['tau', 'series']):
            weights = gen.observation_weights(part, pools, config['asset_weights'])
            distribution = _distribution(part, field, weights)
            if distribution is None:
                continue
            q1, median, q3 = np.interp([.25, .5, .75], np.linspace(0, 1, len(distribution['values'])), distribution['values'])
            figure.add_trace(go.Box(q1=[q1], median=[median], q3=[q3], mean=[distribution['mean']],
                                    lowerfence=[distribution['lo']], upperfence=[distribution['hi']],
                                    name=f'{series} · τ={width}', boxmean=True,
                                    marker_color=COLORS[i], opacity=.75, legendgroup=f'{series}:{width}',
                                    showlegend=i == 0), row=1, col=i + 1)
    figure.update_layout(template='plotly_white', height=420, margin=dict(t=60,b=35))
    return figure
