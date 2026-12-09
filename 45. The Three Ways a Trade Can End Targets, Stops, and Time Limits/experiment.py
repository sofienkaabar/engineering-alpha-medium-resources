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

STOCKS=['CRM','NKE','WMT']


def load_hourly(stock):
    """I preserve observed regular-session bars and adjust them consistently with daily prices."""
    directory=os.environ.get('EA_DATA_DIR');name=stock+'_hourly.json';path=Path(directory)/name if directory else None
    if path and path.exists():payload=json.loads(path.read_text(encoding='utf-8'))
    else:
        response=requests.get('https://query1.finance.yahoo.com/v8/finance/chart/'+stock,params={'period1':int(pd.Timestamp('2024-12-12',tz='UTC').timestamp()),'period2':int(pd.Timestamp(END,tz='UTC').timestamp()),'interval':'1h','events':'div,splits','includePrePost':'false'},headers={'User-Agent':'Mozilla/5.0'},timeout=120)
        response.raise_for_status();payload=response.json()
    raw=payload['chart']['result'][0];index=pd.to_datetime(raw['timestamp'],unit='s',utc=True).tz_convert('America/New_York')
    hours=pd.DataFrame(raw['indicators']['quote'][0],index=index)[['open','high','low','close']].dropna()
    daily=load_prices(stock);unadjusted=load_prices(stock,adjusted=False);factor=daily.close/unadjusted.close
    session=hours.index.tz_localize(None).normalize();factors=factor.reindex(session).to_numpy()
    hours=hours.mul(factors,axis=0).dropna()
    hours=hours.loc[(hours.index.hour>=9)&(hours.index.hour<=15)&(hours.index.minute==30)]
    assert hours.index.is_unique and hours.index.is_monotonic_increasing
    assert ((hours.high>=hours[['open','close']].max(axis=1)-1e-8)&(hours.low<=hours[['open','close']].min(axis=1)+1e-8)).all()
    return hours


def trade_events(stock,ambiguity='stop_first'):
    """I compare the same reserved entry windows, retaining ambiguous bar outcomes."""
    daily=load_prices(stock);hours=load_hourly(stock)
    previous=daily.close.shift(1);true_range=pd.concat([daily.high-daily.low,(daily.high-previous).abs(),(daily.low-previous).abs()],axis=1).max(axis=1)
    atr=true_range.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    ema=daily.close.ewm(span=50,adjust=False).mean();signal=(daily.close>ema)&(daily.close.shift(1)<=ema.shift(1))
    dates=hours.index.tz_localize(None).normalize().unique();ledger=[];reserved_until=None
    for day in dates:
        if day<pd.Timestamp('2026-01-01') or (reserved_until is not None and day<reserved_until):continue
        daily_i=daily.index.get_indexer([day])[0]
        if daily_i<=0 or not signal.iloc[daily_i-1]:continue
        position=dates.get_loc(day)
        if position+10>=len(dates):continue
        end=dates[position+10];window=hours.loc[(hours.index.tz_localize(None).normalize()>=day)&(hours.index.tz_localize(None).normalize()<end)]
        expiry=hours.loc[hours.index.tz_localize(None).normalize()==end].iloc[0].open
        entry=float(window.iloc[0].open);distance=float(atr.iloc[daily_i-1]);target=entry+2*distance;stop=entry-distance
        exit_price=float(expiry);exit_bar=hours.loc[hours.index.tz_localize(None).normalize()==end].index[0];reason='expiry';ambiguous=False
        for timestamp,bar in window.iterrows():
            if bar.open<=stop:exit_price=float(bar.open);reason='stop_gap'
            elif bar.open>=target:exit_price=target;reason='target_gap'
            elif bar.low<=stop and bar.high>=target:
                ambiguous=True;exit_price=stop if ambiguity=='stop_first' else target;reason='ambiguous_stop' if ambiguity=='stop_first' else 'ambiguous_target'
            elif bar.low<=stop:exit_price=stop;reason='stop'
            elif bar.high>=target:exit_price=target;reason='target'
            else:continue
            exit_bar=timestamp;break
        ledger.append(dict(stock=stock,entry_day=day,entry_stamp=window.index[0],entry=entry,atr=distance,target=target,stop=stop,exit_bar=exit_bar,exit_price=exit_price,expiry_day=end,
                           reason=reason,ambiguous=ambiguous,net_return=exit_price/entry*(1-FEE)/(1+FEE)-1,time_only_net=float(expiry)/entry*(1-FEE)/(1+FEE)-1))
        reserved_until=end
    return pd.DataFrame(ledger),hours


def compute():
    """I report first-touch outcomes and a same-entry time-only control after charges."""
    ledgers=[];summaries=[];accounts=[]
    for stock in STOCKS:
        primary,hours=trade_events(stock);alternative,_=trade_events(stock,'target_first');ledgers.append(primary)
        for name,returns in [('stop_first',primary.net_return),('target_first',alternative.net_return),('time_only',primary.time_only_net)]:
            events=alternative if name=='target_first' else primary
            sample=hours.loc[hours.index.year==2026];cash,shares=1.,0.;marks=[]
            for timestamp,bar in sample.iterrows():
                if name=='time_only':leaving=events.loc[pd.to_datetime(events.expiry_day).dt.date==timestamp.date()] if timestamp.hour==9 else events.iloc[:0]
                else:leaving=events.loc[pd.to_datetime(events.exit_bar)==timestamp]
                previous=leaving.loc[pd.to_datetime(leaving.entry_stamp)<timestamp]
                if len(previous):
                    price=float(bar.open) if name=='time_only' else float(previous.iloc[0].exit_price)
                    cash=shares*price*(1-FEE);shares=0.
                entering=events.loc[pd.to_datetime(events.entry_stamp)==timestamp]
                if len(entering):shares=cash/(entering.iloc[0].entry*(1+FEE));cash=0.
                immediate=leaving.loc[pd.to_datetime(leaving.entry_stamp)==timestamp]
                if len(immediate):cash=shares*float(immediate.iloc[0].exit_price)*(1-FEE);shares=0.
                marks.append(dict(timestamp=timestamp,equity=cash+shares*bar.close))
            history=pd.DataFrame(marks).set_index('timestamp');path=np.r_[1.,history.equity.to_numpy()]
            endpoint=float(np.prod(1+returns));assert np.isclose(history.equity.iloc[-1],endpoint)
            exported=history.reset_index();exported['stock']=stock;exported['method']=name;accounts.append(exported)
            summaries.append(dict(stock=stock,method=name,trades=len(primary),net_return_pct=100*(endpoint-1),max_drawdown_pct=100*np.min(path/np.maximum.accumulate(path)-1),
                                  mean_trade_net_pct=100*returns.mean(),ambiguous=int(primary.ambiguous.sum())))
        sample=hours.loc[hours.index.year==2026]
        hold=sample.close.iloc[-1]/sample.open.iloc[0]*(1-FEE)/(1+FEE)-1
        marked=sample.close/sample.open.iloc[0]/(1+FEE);marked.iloc[-1]*=(1-FEE)
        path=np.r_[1.,marked.to_numpy()]
        summaries.append(dict(stock=stock,method='buy_hold',trades=1,net_return_pct=100*hold,max_drawdown_pct=100*np.min(path/np.maximum.accumulate(path)-1),mean_trade_net_pct=np.nan,ambiguous=0))
    return {'assumptions':{'cost_each_side':FEE,'target_atr':2,'stop_atr':1,'max_session_intervals':10,'evaluation':'2026 complete windows','drawdown_scope':'I mark the account at observed hourly closes after accounting for barrier exits, not at every possible intrabar price.','interpretation':'I reserve each maximum holding window for all variants; intrabar order remains unknown.'},
            'summary':pd.DataFrame(summaries),'trades':pd.concat(ledgers,ignore_index=True),'accounts':pd.concat(accounts,ignore_index=True)}


if __name__=='__main__':print_result(compute())
