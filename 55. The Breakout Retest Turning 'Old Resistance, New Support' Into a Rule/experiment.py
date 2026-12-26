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
END = '2026-12-12'

def load_prices(symbol, adjusted=True):
    """I use observed daily prices through my fixed cutoff, with consistent OHLC adjustment."""
    directory = os.environ.get('EA_DATA_DIR')
    path = Path(directory) / (quote(symbol, safe='') + '.json') if directory else None
    if path and path.exists():
        response = json.loads(path.read_text(encoding='utf-8'))
    else:
        result = requests.get('https://query1.finance.yahoo.com/v8/finance/chart/' + quote(symbol, safe=''), params={'period1': 1104537600, 'period2': int(pd.Timestamp(END, tz='UTC').timestamp()), 'interval': '1d', 'events': 'div,splits'}, headers={'User-Agent': 'Mozilla/5.0'}, timeout=90)
        result.raise_for_status()
        response = result.json()
    raw = response['chart']['result'][0]
    zone = raw['meta'].get('exchangeTimezoneName') or raw['meta'].get('exchangeTimezone')
    if not zone:
        raise ValueError('I need the recorded exchange timezone before assigning session dates.')
    dates = pd.to_datetime(raw['timestamp'], unit='s', utc=True).tz_convert(zone).tz_localize(None).normalize()
    prices = pd.DataFrame(raw['indicators']['quote'][0], index=dates)
    prices = prices[['open', 'high', 'low', 'close', 'volume']].astype(float)
    if adjusted:
        factor = np.array(raw['indicators']['adjclose'][0]['adjclose'], dtype=float) / prices['close'].to_numpy()
        prices.loc[:, ['open', 'high', 'low', 'close']] = prices[['open', 'high', 'low', 'close']].mul(factor, axis=0)
    prices = prices.dropna(subset=['open', 'high', 'low', 'close'])
    prices = prices.loc[(prices.index < pd.Timestamp(END)) & (prices[['open', 'high', 'low', 'close']] > 0).all(axis=1)]
    if prices.empty or prices.index.duplicated().any() or (not prices.index.is_monotonic_increasing):
        raise ValueError(f'I need a nonempty, ordered, unique price history for {symbol}.')
    if not ((prices.high >= prices[['open', 'close']].max(axis=1)) & (prices.low <= prices[['open', 'close']].min(axis=1))).all():
        raise ValueError(f'I found inconsistent OHLC observations for {symbol}.')
    return prices

def account_summary(equity, initial=1.0):
    """I include my initial cash when measuring losses from a previous account high."""
    values = np.r_[initial, np.asarray(equity, dtype=float)]
    running = np.maximum.accumulate(values)
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365.25)
    return {'net_return_pct': 100 * (values[-1] / initial - 1), 'annualized_return_pct': 100 * ((values[-1] / initial) ** (1 / years) - 1), 'max_drawdown_pct': 100 * np.min(values / running - 1)}

def print_result(result):
    """I print my results without exporting article text, charts or data files."""
    for name, value in result.items():
        print('\n' + name)
        if isinstance(value, (pd.Series, pd.DataFrame)):
            print(value.head(20).to_string(index=isinstance(value, pd.Series)))
            if len(value) > 20:
                print('I show the first20 rows; compute() returns the full table.')
        else:
            print(json.dumps(value, indent=2, allow_nan=False, default=str))

def event_account(prices,trades,start='2015-01-01'):
    """I mark a fully funded account at openings, settling exits before new entries."""
    sample=prices.loc[start:];cash,shares=1.,0.;records=[]
    for day,bar in sample.iterrows():
        leaving=trades.loc[trades.exit_day==day] if len(trades) else trades
        if len(leaving):cash=shares*float(bar.open)*(1-FEE);shares=0.
        entering=trades.loc[trades.entry_day==day] if len(trades) else trades
        if len(entering):shares=cash/(float(bar.open)*(1+FEE));cash=0.
        records.append(dict(date=day,equity=cash+shares*bar.open,invested=bool(shares>0)))
    assert shares==0
    return pd.DataFrame(records).set_index('date')


def binary_account(prices,closing_signal,start):
    """I act on yesterday's completed decision at today's observed opening."""
    desired=closing_signal.shift(1,fill_value=False);sample=prices.loc[start:];cash,shares=1.,0.;rows=[];orders=0
    for i,(day,bar) in enumerate(sample.iterrows()):
        active=bool(desired.loc[day]) if i<len(sample)-1 else False
        if active and shares==0:shares=cash/(bar.open*(1+FEE));cash=0.;orders+=1
        elif not active and shares>0:cash=shares*bar.open*(1-FEE);shares=0.;orders+=1
        rows.append(dict(date=day,equity=cash+shares*bar.open,invested=bool(shares>0)))
    return pd.DataFrame(rows).set_index('date'),orders


def hold_summary(prices,start):
    """I apply the same entry and final sale charges to the holding reference."""
    sample=prices.loc[start:];marks=sample.open/sample.open.iloc[0]/(1+FEE);marks.iloc[-1]*=(1-FEE)
    return account_summary(marks)

STOCKS=['PANW','BKNG','LEN']


def opportunities(stock):
    """I freeze resistance at the initial breakout and give every entry policy the same final clock."""
    p=load_prices(stock);previous=p.close.shift(1);tr=pd.concat([p.high-p.low,(p.high-previous).abs(),(p.low-previous).abs()],axis=1).max(axis=1)
    atr=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean().shift(1);level=p.high.rolling(20).max().shift(1)
    signal=(p.close>level)&(p.close.shift(1)<=level.shift(1));rows=[];free=0
    for i in np.flatnonzero(signal.to_numpy()):
        if p.index[i]<pd.Timestamp('2015-01-01') or i+21>=len(p) or i+1<free:continue
        resistance=float(level.iloc[i]);tolerance=.5*float(atr.iloc[i]);chosen=None;reason='no_retest'
        for j in range(i+1,i+11):
            if p.close.iloc[j]<resistance-tolerance:reason='failed_level';break
            if resistance-tolerance<=p.low.iloc[j]<=resistance+tolerance and p.close.iloc[j]>=resistance:
                chosen=j+1;reason='qualified';break
        base=dict(stock=stock,signal_day=p.index[i],resistance=resistance,tolerance=tolerance,original_entry_day=p.index[i+1],exit_day=p.index[i+21],retest_reason=reason)
        for method,index in [('immediate',i+1),('fixed_delay',i+6),('retest',chosen)]:
            row=dict(base,method=method,entry_day=p.index[index] if index is not None else pd.NaT,wait_sessions=index-(i+1) if index is not None else np.nan,
                     net_return_pct=100*(p.open.iloc[i+21]/p.open.iloc[index]*(1-FEE)/(1+FEE)-1) if index is not None else np.nan)
            rows.append(row)
        free=i+21
    return p,pd.DataFrame(rows)


def compute():
    """I preserve skipped moves and compare actual funded entry rules rather than successful hindsight retests."""
    ledgers=[];summary=[]
    for stock in STOCKS:
        p,ledger=opportunities(stock);ledgers.append(ledger)
        for method,group in ledger.groupby('method'):
            selected=group.dropna(subset=['entry_day']);account=event_account(p,selected)
            summary.append(dict(stock=stock,method=method,**account_summary(account.equity),opportunities=len(group),trades=len(selected),accepted_pct=100*len(selected)/len(group),mean_trade_net_pct=selected.net_return_pct.mean(),invested_pct=100*account.invested.mean()))
        summary.append(dict(stock=stock,method='buy_hold',**hold_summary(p,'2015-01-01'),opportunities=1,trades=1,accepted_pct=100,mean_trade_net_pct=np.nan,invested_pct=100))
    return {'assumptions':{'cost_each_side':FEE,'resistance_sessions':20,'retest_tolerance_prior_atr':.5,'wait_sessions':10,'common_exit_intervals':20,'fixed_delay':5,
                            'interpretation':'I compare the original opportunities, including failed and absent retests. Waiting changes time exposed; the delayed control helps describe that tradeoff.'},
            'summary':pd.DataFrame(summary),'events':pd.concat(ledgers,ignore_index=True)}


if __name__=='__main__':print_result(compute())
