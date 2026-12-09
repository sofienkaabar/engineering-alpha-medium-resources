"""I reproduce the numerical companion to my article with fixed inputs and rules."""
import io
import json
import os
import zipfile
from pathlib import Path
from urllib.parse import quote
import numpy as np
import pandas as pd
import requests
os.environ.setdefault('OMP_NUM_THREADS', '2')
FEE = 0.001
END = '2026-12-09'

def print_result(result):
    """I print my results without exporting article text, charts or data files."""
    for name, value in result.items():
        print('\n' + name)
        if isinstance(value, (pd.Series, pd.DataFrame)):
            print(value.head(20).to_string(index=isinstance(value, pd.Series)))
            if len(value) > 20:
                print('I show the first 20 rows; compute() returns the complete table.')
        else:
            print(json.dumps(value, indent=2, allow_nan=False, default=str))

SEED=731;RUNS=10000;TRADES=250;WIN_PROBABILITY=.45


def outcomes(clustered=False):
    """I compare independent outcomes with a loss-clustered chain sharing the same stationary win probability."""
    rng=np.random.default_rng(SEED);random=rng.random((RUNS,TRADES));wins=np.zeros_like(random,dtype=bool)
    wins[:,0]=random[:,0]<WIN_PROBABILITY
    for j in range(1,TRADES):
        if clustered:
            loss_after_loss=.75;loss_after_win=(1-WIN_PROBABILITY)*(1-loss_after_loss)/WIN_PROBABILITY
            probability=np.where(wins[:,j-1],1-loss_after_win,1-loss_after_loss)
        else:probability=WIN_PROBABILITY
        wins[:,j]=random[:,j]<probability
    return wins


def longest_losses(wins):
    """I measure complete consecutive-loss runs in each disclosed simulation."""
    current=np.zeros(len(wins),dtype=int);longest=current.copy()
    for j in range(wins.shape[1]):current=np.where(wins[:,j],0,current+1);longest=np.maximum(longest,current)
    return longest


def account_paths(wins,risk):
    """I size a funded notional and pay proportional entry and exit charges on each simulated trade."""
    stop_fraction=.05;notional_fraction=risk/stop_fraction;price_return=np.where(wins,.10,-.05)
    net=notional_fraction*(price_return-FEE*(2+price_return))
    return np.c_[np.ones(len(wins)),np.cumprod(1+net,axis=1)]


def compute():
    """I report conditional-model scenarios, not forecasts of a reader's next streak."""
    summaries=[];runs=[];samples=[]
    for model,clustered in [('independent',False),('clustered',True)]:
        wins=outcomes(clustered);longest=longest_losses(wins)
        runs.append(pd.DataFrame({'model':model,'simulation':np.arange(RUNS),'longest_loss_run':longest}))
        for risk in [.005,.01,.02]:
            paths=account_paths(wins,risk);drawdown=(paths/np.maximum.accumulate(paths,axis=1)-1).min(axis=1)
            summaries.append(dict(model=model,risk_pct=100*risk,median_longest=float(np.median(longest)),p95_longest=float(np.quantile(longest,.95)),
                                  probability_run10_pct=100*np.mean(longest>=10),median_end=float(np.median(paths[:,-1])),
                                  p05_end=float(np.quantile(paths[:,-1],.05)),median_max_drawdown_pct=100*np.median(drawdown)))
        first=wins[0]
        for index,win in enumerate(first):samples.append(dict(model=model,trade=index+1,win=bool(win)))
    return {'assumptions':{'seed':SEED,'simulations':RUNS,'trades_each':TRADES,'win_probability':WIN_PROBABILITY,'gross_win_risk_units':2,'gross_loss_risk_units':1,
                            'price_stop_fraction':.05,'cost_each_side':FEE,'loss_after_loss':.75,'interpretation':'I disclose invented model assumptions and run simulations; these are not historical market results or a universal normal streak length.'},
            'summary':pd.DataFrame(summaries),'run_lengths':pd.concat(runs,ignore_index=True),'example_sequences':pd.DataFrame(samples)}


if __name__=='__main__':print_result(compute())
