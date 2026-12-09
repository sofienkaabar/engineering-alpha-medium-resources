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

def compute():
    """I build a genuine systematic ledger and leave unobserved human process fields blank."""
    prices=load_prices('DAL');ema=prices.close.ewm(span=20,adjust=False).mean();slow=prices.close.rolling(100).mean()
    signal=(prices.close>ema)&(prices.close.shift(1)<=ema.shift(1))&(prices.close>slow)
    cash=1.;ledger=[];i=prices.index.searchsorted('2019-01-01')
    while i<len(prices)-21:
        if not signal.iloc[i]:i+=1;continue
        entry_i=i+1;end_i=entry_i+20;reason='time_limit'
        for j in range(entry_i,end_i):
            if prices.close.iloc[j]<ema.iloc[j]:end_i=j+1;reason='signal_exit';break
        entry,exit_price=prices.open.iloc[entry_i],prices.open.iloc[end_i]
        net=exit_price/entry*(1-FEE)/(1+FEE)-1
        held=prices.iloc[entry_i:end_i];mfe=held.high.max()/entry*(1-FEE)/(1+FEE)-1;mae=held.low.min()/entry*(1-FEE)/(1+FEE)-1
        start_cash=cash;cash*=1+net
        ledger.append(dict(entry_day=prices.index[entry_i],exit_day=prices.index[end_i],entry=entry,exit=exit_price,held_sessions=end_i-entry_i,
                           exit_reason=reason,net_return_pct=100*net,mfe_net_pct=100*mfe,mae_net_pct=100*mae,
                           start_equity=start_cash,end_equity=cash,personal_plan_notes='',emotional_notes=''))
        i=end_i
    frame=pd.DataFrame(ledger);summary=[]
    for reason,group in frame.groupby('exit_reason'):
        summary.append(dict(exit_reason=reason,trades=len(group),mean_net_pct=group.net_return_pct.mean(),median_hold=group.held_sessions.median()))
    hold_start=prices.index.searchsorted('2019-01-01');hold=prices.open.iloc[-1]/prices.open.iloc[hold_start]*(1-FEE)/(1+FEE)-1
    return {'assumptions':{'stock':'DAL','cost_each_side':FEE,'entry':'completed close crosses above EMA20 while above SMA100; next open','exit':'next opening after close below EMA20 or maximum20 sessions','interpretation':'I record an automatic backtest, not my personal trades. Excursion values are hindsight liquidation bounds after charges, not attainable fills.'},
            'summary':pd.DataFrame(summary),'ledger':frame,
            'account':{'trades':len(frame),'net_return_pct':100*(cash-1),'buy_hold_net_pct':100*hold,'first_entry':str(frame.entry_day.iloc[0].date()),'last_exit':str(frame.exit_day.iloc[-1].date())}}


if __name__=='__main__':print_result(compute())
