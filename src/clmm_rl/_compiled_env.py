"""Compile the unchanged reference environment, preserving Python arithmetic."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import importlib.util
import sys
from math import log
import numpy as np

from clmm_rl.features import POLICY_NAMES
from clmm_rl.lp_env import LPEnv, OBSERVATIONS


def _observation(self):
    state, price = self.account.entity.internal_state, self.account.bar.price
    width = log(state.price_upper / state.price_lower) if self.position_open else None
    result = np.empty(self.base_observation_size, dtype=np.float32)
    left = 1. if self.k is None else (self.k - self.events_used) / self.k
    result[:6] = (log(price / state.price_lower) / width if width else 0.,
                  log(state.price_upper / price) / width if width else 0.,
                  (self.t - self.last_reset) / self.n, left,
                  (self.n - self.t % self.n) / self.n,
                  self.tau / max(self.taus) if self.tau is not None else 0.)
    base_count = len(OBSERVATIONS)
    result[6:base_count] = self._account_observation()
    count = (len(result) - base_count) // 2
    if count:
        extra = result[base_count:base_count + count]
        market_count = len(self.feature_names)
        if self.market_features is not None:
            extra[:market_count] = self.market_features[self.t]
        if self.use_policy_features:
            extra[market_count:] = self._policy_observation()
        missing = ~np.isfinite(extra)
        result[base_count + count:] = missing
        extra[missing] = 0.
    return result


@lru_cache(maxsize=1)
def _load(signature):
    try:
        import pyximport
        from pyximport.pyximport import build_module
        name = 'clmm_rl_env_' + signature
        if name not in sys.modules:
            source = Path(__file__).with_name('lp_env.py')
            root = source.resolve().parents[2]
            cache = (root / '.cache' if (root / 'pyproject.toml').is_file()
                     else Path.home() / '.cache' / 'clmm_rl') / 'cython'
            sources = cache / 'sources'
            sources.mkdir(parents=True, exist_ok=True)
            compiled_source = sources / f'{name}.py'
            if not compiled_source.exists():
                compiled_source.write_bytes(source.read_bytes())
            pyximport.install(build_dir=str(cache), language_level=3)
            library = build_module(name, str(compiled_source), pyxbuild_dir=str(cache), language_level=3)
            spec = importlib.util.spec_from_file_location(name, library)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.LPEnv._observation = _observation
            sys.modules[name] = module
        return sys.modules[name].LPEnv
    except (ImportError, RuntimeError) as error:
        print(f'Cython environment unavailable; using the Python environment: {error}')
        return LPEnv


def environment():
    source = Path(__file__).with_name('lp_env.py')
    signature = sha256(source.read_bytes() + Path(__file__).read_bytes() + repr(POLICY_NAMES).encode()
                       + sys.implementation.cache_tag.encode()).hexdigest()[:16]
    return _load(signature)
