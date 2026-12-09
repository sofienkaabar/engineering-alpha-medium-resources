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

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

STOCKS=['DIS','SBUX','UPS']
FEATURES=['rsi','return5','trend','volatility']


def events():
    """I label a fixed five-opening-interval trade after an oversold observation."""
    tables=[]
    for stock in STOCKS:
        p=load_prices(stock);delta=p.close.diff();gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
        loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
        frame=pd.DataFrame({'rsi':100-100/(1+gain/loss),'return5':p.close.pct_change(5),
                            'trend':p.close/p.close.ewm(span=50,adjust=False).mean()-1,
                            'volatility':np.log(p.close).diff().rolling(20).std()},index=p.index)
        frame['entry_i']=np.arange(len(p))+1;frame['exit_i']=np.arange(len(p))+6
        frame['net_return']=p.open.shift(-6)/p.open.shift(-1)*(1-FEE)/(1+FEE)-1
        frame['label_end']=pd.Series(p.index,index=p.index).shift(-6);frame['stock']=stock
        frame=frame.loc[(frame.rsi<35)&(frame.index>='2010-01-01')].dropna()
        tables.append(frame.reset_index(names='date'))
    return pd.concat(tables,ignore_index=True).sort_values(['date','stock']).reset_index(drop=True)


def uniqueness(training):
    """I compute overlap inside each instrument and mature training sample only."""
    values=pd.Series(index=training.index,dtype=float)
    for stock,group in training.groupby('stock'):
        difference=np.zeros(int(group.exit_i.max())+1)
        for row in group.itertuples():difference[int(row.entry_i)]+=1;difference[int(row.exit_i)]-=1
        concurrent=np.cumsum(difference);inverse=np.divide(1.,concurrent,out=np.zeros_like(concurrent),where=concurrent>0)
        for row in group.itertuples():values.loc[row.Index]=inverse[int(row.entry_i):int(row.exit_i)].mean()
    return values/values.mean()


def compute():
    """I change training influence while keeping the model and later events fixed."""
    frame=events();forecasts=[];weights_log=[];fit_log=[]
    for year in range(2021,2027):
        cutoff=pd.Timestamp(f'{year}-01-01');train=frame.loc[frame.label_end<cutoff]
        test=frame.loc[(frame.date>=cutoff)&(frame.date<pd.Timestamp(f'{year+1}-01-01'))]
        weights=uniqueness(train);fit_log.append(dict(year=year,train=len(train),test=len(test),last_label=train.label_end.max()))
        for method in ['uniform','uniqueness']:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=7))
            model.fit(train[FEATURES],train.net_return>0,logisticregression__sample_weight=np.ones(len(train)) if method=='uniform' else weights.to_numpy())
            part=test[['date','stock','net_return']].copy();part['probability']=model.predict_proba(test[FEATURES])[:,1];part['method']=method;forecasts.append(part)
        if year==2026:
            part=train[['date','stock','entry_i','exit_i']].copy();part['weight']=weights;weights_log.append(part)
    predicted=pd.concat(forecasts,ignore_index=True);summary=[]
    for (stock,method),part in predicted.groupby(['stock','method']):
        accepted=part.loc[part.probability>=.55]
        summary.append(dict(stock=stock,method=method,forecasts=len(part),brier=np.square(part.probability-(part.net_return>0)).mean(),
                            acceptance_pct=100*len(accepted)/len(part),accepted_mean_net_pct=100*accepted.net_return.mean(),
                            all_mean_net_pct=100*part.net_return.mean()))
    return {'assumptions':{'cost_each_side':FEE,'accept_probability':.55,'horizon_intervals':5,'event':'completed RSI14 below35','interpretation':'I report overlapping conditional forecasts, not independent bets or an investable account.'},
            'summary':pd.DataFrame(summary),'forecasts':predicted,'training_weights':pd.concat(weights_log,ignore_index=True),'fit_audit':pd.DataFrame(fit_log)}


if __name__=='__main__':print_result(compute())
