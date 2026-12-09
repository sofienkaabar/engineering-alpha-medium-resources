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

from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller

STOCKS=['V','HD','PG'];WIDTH=252


def fractional_weights(order,width=WIDTH):
    """I construct causal finite binomial weights from newest to oldest."""
    weights=np.ones(width)
    for k in range(1,width):weights[k]=-weights[k-1]*(order-k+1)/k
    return weights


def transform(series,order):
    """I retain a fixed trailing window, with no future values or centered filter."""
    weights=fractional_weights(order)
    return series.rolling(WIDTH).apply(lambda x:float(x[::-1]@weights),raw=True)


def compute():
    """I select transformation strength on early data and compare later matched-date forecasts."""
    forecasts=[];diagnostics=[];kernels=[]
    for stock in STOCKS:
        prices=load_prices(stock);logprice=np.log(prices.close);candidates={d:transform(logprice,d) for d in [.2,.4,.6,.8,1.]}
        chosen=1.
        for d,series in candidates.items():
            training=series.loc['2010':'2018'].dropna();pvalue=adfuller(training,maxlag=5,regression='c',autolag=None)[1]
            diagnostics.append(dict(stock=stock,order=d,adf_p=pvalue))
            if chosen==1. and pvalue<.05:chosen=d;break
        for lag,value in enumerate(fractional_weights(chosen)):kernels.append(dict(stock=stock,order=chosen,lag=lag,weight=value))
        common=pd.DataFrame({'raw_log_price':logprice,'ordinary_return':logprice.diff(),'fractional':candidates[chosen],
                             'return5':prices.close.pct_change(5),'volatility':logprice.diff().rolling(20).std(),
                             'target':prices.open.shift(-6)/prices.open.shift(-1)*(1-FEE)/(1+FEE)-1,
                             'label_end':pd.Series(prices.index,index=prices.index).shift(-6)}).dropna().loc['2010':]
        for year in range(2021,2027):
            train=common.loc[common.label_end<pd.Timestamp(f'{year}-01-01')]
            test=common.loc[(common.index>=f'{year}-01-01')&(common.index<f'{year+1}-01-01')]
            for representation in ['raw_log_price','ordinary_return','fractional','training_mean']:
                if representation=='training_mean':prediction=np.full(len(test),train.target.mean())
                else:
                    columns=[representation,'return5','volatility'];model=make_pipeline(StandardScaler(),Ridge(alpha=10.))
                    model.fit(train[columns],train.target);prediction=model.predict(test[columns])
                part=test[['target','label_end']].reset_index(names='date');part['stock']=stock;part['model']=representation;part['prediction']=prediction;part['order']=chosen;forecasts.append(part)
    predictions=pd.concat(forecasts,ignore_index=True);rows=[]
    for (stock,model),part in predictions.groupby(['stock','model']):
        rows.append(dict(stock=stock,model=model,observations=len(part),order=part.order.iloc[0],mae_pct=100*(part.prediction-part.target).abs().mean(),rmse_pct=100*np.sqrt(np.square(part.prediction-part.target).mean())))
    return {'assumptions':{'width':WIDTH,'training_diagnostic':'2010-2018','adf_fixed_lags':5,'adf_threshold':.05,'cost_each_side':FEE,'evaluation':'2021 onward','interpretation':'I test forecast errors on matched dates, not a stationarity guarantee or a funded strategy.'},
            'summary':pd.DataFrame(rows),'forecasts':predictions,'diagnostics':pd.DataFrame(diagnostics),'weights':pd.DataFrame(kernels)}


if __name__=='__main__':print_result(compute())
