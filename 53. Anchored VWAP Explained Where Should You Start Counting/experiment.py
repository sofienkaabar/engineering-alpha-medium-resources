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

STOCKS=['NVDA','NFLX','CMG']


def anchored(prices,reset):
    """I average observed bar-price proxies with their actual reported volume."""
    typical=(prices.high+prices.low+prices.close)/3;group=reset.astype(int).cumsum()
    return (typical*prices.volume).groupby(group).cumsum()/prices.volume.groupby(group).cumsum()


def compute():
    """I fix calendar anchors and a completed-gap rule before comparing the resulting decisions."""
    summaries=[];curves=[];snapshots=[];accounts=[]
    for stock in STOCKS:
        full=load_prices(stock,adjusted=False);previous=full.close.shift(1)
        true_range=pd.concat([full.high-full.low,(full.high-previous).abs(),(full.low-previous).abs()],axis=1).max(axis=1)
        prior_atr=true_range.ewm(alpha=1/14,adjust=False,min_periods=14).mean().shift(1)
        prices=full.loc['2026':].copy();quarter=prices.index.to_period('Q');calendar=pd.Series(np.r_[True,quarter[1:]!=quarter[:-1]],index=prices.index)
        event=((prices.open-previous.reindex(prices.index)).abs()>=prior_atr.reindex(prices.index));event.iloc[0]=True
        lines={'quarter':anchored(prices,calendar),'quarter_and_gap':anchored(prices,calendar|event),'sma20':full.close.rolling(20).mean().reindex(prices.index)}
        for name,line in lines.items():
            history,orders=binary_account(prices,prices.close>line,'2026-02-02');summaries.append(dict(stock=stock,method=name,**account_summary(history.equity),orders=orders,invested_pct=100*history.invested.mean(),resets=int((calendar|event).sum()) if name=='quarter_and_gap' else int(calendar.sum()) if name=='quarter' else 0))
            part=history.reset_index();part['stock']=stock;part['method']=name;accounts.append(part)
        summaries.append(dict(stock=stock,method='buy_hold',**hold_summary(prices,'2026-02-02'),orders=2,invested_pct=100,resets=0))
        part=prices.reset_index(names='date');part['stock']=stock
        for name,line in lines.items():part[name]=line.to_numpy()
        curves.append(part)
        for anchor in ['2026-08-03','2026-10-01','2026-11-02']:
            segment=prices.loc[anchor:];line=anchored(segment,pd.Series(np.r_[True,np.zeros(len(segment)-1,dtype=bool)],index=segment.index))
            snapshots.extend(dict(stock=stock,date=date,anchor=anchor,estimate=float(value)) for date,value in line.items())
    return {'assumptions':{'cost_each_side':FEE,'start':'2026-02-02','end':'2026-12-11 opening','price_proxy':'(high+low+close)/3 per daily bar, not tick VWAP','anchors':'quarter starts or quarter plus observed opening gap at least prior ATR14','interpretation':'I use observed price/volume units within2026 and do not infer institutional cost basis or guaranteed support.'},
            'summary':pd.DataFrame(summaries),'curves':pd.concat(curves,ignore_index=True),'snapshots':pd.DataFrame(snapshots),'accounts':pd.concat(accounts,ignore_index=True)}


if __name__=='__main__':print_result(compute())
