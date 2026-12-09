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

INITIAL=10000.;FUNDING=.06;DAYS=30


def balance(leverage,move,days=DAYS):
    """I fund the entry charge and define leverage against post-entry equity."""
    notional=leverage*INITIAL/(1+FEE*leverage);entry_fee=FEE*notional;post_entry=INITIAL-entry_fee
    debt=notional-post_entry;interest=debt*FUNDING*days/365
    proceeds=notional*(1+move)*(1-FEE);ending=proceeds-debt-interest
    return dict(leverage=leverage,market_move_pct=100*move,notional=notional,debt=debt,financing=interest,
                ending_equity=ending,net_return_pct=100*(ending/INITIAL-1))


def margin_example():
    """I illustrate one declared collateral convention, not a universal broker rule."""
    initial=balance(3,0,0);notional=initial['notional'];debt=initial['debt'];rows=[]
    for day,price in enumerate([100,102,101,99,98,97,82,85]):
        value=notional*price/100;interest=debt*FUNDING*day/365;equity=value-debt-interest
        trigger=equity/value<.25;net_liquidation=value*(1-FEE)-debt-interest
        rows.append(dict(day=day,price=price,asset_value=value,equity_before_exit=equity,collateral_ratio=equity/value,
                         liquidation=trigger,net_liquidation_equity=net_liquidation))
        if trigger:break
    return pd.DataFrame(rows)


def compute():
    """I use disclosed arithmetic scenarios, never fabricated historical profits."""
    rows=[balance(leverage,move) for leverage in [1,2,5,10] for move in [-.20,-.10,-.05,-.01,0,.01,.05,.10,.20]]
    return {'assumptions':{'initial_cash':INITIAL,'cost_each_side':FEE,'borrow_rate':FUNDING,'days':DAYS,'margin_example_leverage':3,'illustrative_maintenance_ratio':.25,
                            'interpretation':'I model a static borrowed-asset position. The examples are arithmetic scenarios, not available leverage offers, leveraged-ETF returns or broker-specific rules.'},
            'scenarios':pd.DataFrame(rows),'margin_path':margin_example()}


if __name__=='__main__':print_result(compute())
