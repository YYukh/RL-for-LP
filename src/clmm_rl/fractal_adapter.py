"""Fractal actions and accounting shared by training and historical evaluation."""

from fractal.core.base import Action, ActionToTake
from fractal.core.entities import UniswapV3LPConfig, UniswapV3LPEntity, UniswapV3LPGlobalState
from fractal.core.entities.models.uniswap_v3_fees import get_liquidity_delta


def available_cash(strategy):
    return strategy.get_entity('UNISWAP_V3').internal_state.cash


def reset_actions(price, tau, tick_spacing, close=True):
    actions = [ActionToTake('UNISWAP_V3', Action('close_position'))] if close else []
    actions.append(ActionToTake('UNISWAP_V3', Action('open_position', dict(
        amount_in_notional=available_cash,
        price_lower=float(price) * 1.0001**(-tau * tick_spacing),
        price_upper=float(price) * 1.0001**(tau * tick_spacing),
    ))))
    return actions


class FractalLP:
    def __init__(self, pool, balance, costs=None):
        self.config = UniswapV3LPConfig(
            token0_decimals=int(pool.decimals0), token1_decimals=int(pool.decimals1),
            notional_side='token1', pool_fee_rate=float(pool.fee_bps) / 1e6,
            fee_model='aggregate', **(costs or {}),
        )
        self.entity = UniswapV3LPEntity(self.config)
        self.bar = UniswapV3LPGlobalState()
        self.entity.action_deposit(float(balance))
        self.accumulated_fees = 0.
        # Cache public methods; no repeated action-name introspection per RESET.
        self.dispatch = dict(close_position=self.entity.action_close_position,
                             open_position=self.entity.action_open_position)

    def get_entity(self, name):
        if name != 'UNISWAP_V3':
            raise KeyError(name)
        return self.entity

    def update(self, row, tvl):
        self.bar.price, self.bar.liquidity, self.bar.volume, self.bar.fees = map(float, row)
        self.bar.tvl = float(tvl)
        state = self.entity.internal_state
        cash = float(state.cash)
        self.entity.update_state(self.bar)
        # A market update changes free cash only by the LP fees it accrues.
        # Track these separately from cash spent or reinvested during RESET.
        self.accumulated_fees += float(state.cash) - cash

    def execute(self, actions):
        for item in actions:
            if item.entity_name != 'UNISWAP_V3':
                raise ValueError('Unknown Fractal entity.')
            args = {k: v(self) if callable(v) else v for k, v in item.action.args.items()}
            self.dispatch[item.action.action](**args)

    @property
    def balance(self):
        return self.entity.balance

    @property
    def outside(self):
        state = self.entity.internal_state
        return not state.price_lower <= self.bar.price <= state.price_upper

    @property
    def liquidity_share(self):
        state = self.entity.internal_state
        if not self.entity.is_position or not state.price_lower < self.bar.price < state.price_upper:
            return 0.
        own = get_liquidity_delta(self.bar.price, state.price_lower, state.price_upper,
                                  state.token0_amount, state.token1_amount,
                                  self.config.token0_decimals, self.config.token1_decimals)
        total = self.bar.liquidity + own
        return own / total if total else 0.
