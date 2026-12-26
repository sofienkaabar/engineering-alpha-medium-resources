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

STOCKS=['TSM','PEP','DHI']


def opportunities(stock):
    """I identify quiet states from strictly past width observations and retain every baseline breakout."""
    p=load_prices(stock);middle=p.close.rolling(20).mean();spread=2*p.close.rolling(20).std(ddof=0);width=2*spread/middle
    rank=width.rolling(253).apply(lambda x:np.mean(x[:-1]<=x[-1]),raw=True)
    quiet=rank<=.2;ready=(quiet.rolling(5).sum()==5);armed=ready.shift(1).rolling(10).max().fillna(0)>0
    resistance=p.high.rolling(20).max().shift(1);trigger=(p.close>resistance)&(p.close.shift(1)<=resistance.shift(1))
    rows=[];free=0
    for i in np.flatnonzero(trigger.to_numpy()):
        if p.index[i]<pd.Timestamp('2015-01-01') or i+11>=len(p) or i+1<free:continue
        entry_i,exit_i=i+1,i+11;net=p.open.iloc[exit_i]/p.open.iloc[entry_i]*(1-FEE)/(1+FEE)-1
        failed=bool((p.close.iloc[entry_i:entry_i+3]<resistance.iloc[i]).any())
        rows.append(dict(stock=stock,signal_day=p.index[i],entry_day=p.index[entry_i],exit_day=p.index[exit_i],accepted=bool(armed.iloc[i]),width_rank=float(rank.iloc[i]),
                         resistance=float(resistance.iloc[i]),failed_release=failed,net_return_pct=100*net))
        free=exit_i
    frame=pd.DataFrame({'close':p.close,'upper':middle+spread,'lower':middle-spread,'width_rank':rank,'quiet':quiet,'armed':armed})
    return p,pd.DataFrame(rows),frame


def compute():
    """I compare compression-filtered entries with their unchanged original opportunity set."""
    summaries=[];events=[];states=[]
    for stock in STOCKS:
        p,ledger,frame=opportunities(stock);events.append(ledger);part=frame.reset_index(names='date');part['stock']=stock;states.append(part)
        for method,selected in [('ordinary_breakout',ledger),('squeeze_filter',ledger.loc[ledger.accepted])]:
            account=event_account(p,selected);summaries.append(dict(stock=stock,method=method,**account_summary(account.equity),trades=len(selected),mean_trade_net_pct=selected.net_return_pct.mean(),failed_release_pct=100*selected.failed_release.mean(),invested_pct=100*account.invested.mean()))
        summaries.append(dict(stock=stock,method='buy_hold',**hold_summary(p,'2015-01-01'),trades=1,mean_trade_net_pct=np.nan,failed_release_pct=np.nan,invested_pct=100))
    return {'assumptions':{'cost_each_side':FEE,'bands':'20 sessions, 2 population standard deviations','quiet_percentile':.2,'past_rank_observations':252,'minimum_quiet_sessions':5,'armed_after_quiet_sessions':10,'holding_intervals':10,'interpretation':'I identify the first baseline breakouts in non-overlapping windows; rejected opportunities remain in the comparison.'},
            'summary':pd.DataFrame(summaries),'events':pd.concat(events,ignore_index=True),'states':pd.concat(states,ignore_index=True)}


if __name__=='__main__':print_result(compute())
