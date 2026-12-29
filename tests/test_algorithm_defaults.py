"""The actual constructors receive library defaults rather than project presets."""

from pathlib import Path
from functools import wraps
import inspect
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

import numpy as np
import pandas as pd
import pytest
from stable_baselines3 import DQN
from sb3_contrib import MaskablePPO
from agents import ALGORITHMS
from test_environment import market
import experiment


@pytest.mark.parametrize('name',['DQN','PPO'])
def test_training_constructor_uses_library_defaults_except_capital_discount(name,tmp_path,monkeypatch):
    original=ALGORITHMS[name]
    captured={}
    class Captured(Exception):pass
    class Capture(original):
        @wraps(original.__init__)
        def __init__(self,*args,**kwargs):
            captured.update(kwargs)
            kwargs['env'].close()
            raise Captured
    monkeypatch.setitem(ALGORITHMS,name,Capture)
    data,_=market(np.full(49,2000.))
    pool=pd.Series(dict(decimals0=18,decimals1=6,fee_bps=500))
    with pytest.raises(Captured):
        experiment.train(name,data,pool,dict(taus=[5,20],decision_every=6),1,42,tmp_path/'log.parquet')
    library=MaskablePPO if name=='PPO' else DQN
    execution={'self','policy','env','seed','device','verbose','_init_setup_model'}
    for key,parameter in inspect.signature(library.__init__).parameters.items():
        if key in execution or parameter.default is inspect.Parameter.empty:continue
        assert captured[key]==(1. if key=='gamma' else parameter.default),key
