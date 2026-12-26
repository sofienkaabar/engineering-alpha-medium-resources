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


from itertools import combinations

FUNDS=['IWM','IEF','IAU','UUP','USO']


def edges(values,bins):
    """I define discretization from earlier observations and retain future tail observations."""
    result=np.unique(np.quantile(values,np.linspace(0,1,bins+1)));result[0]=-np.inf;result[-1]=np.inf
    return result


def information(x,y,xe,ye):
    """I calculate mutual information and normalized variation of information from a joint histogram."""
    counts=np.histogram2d(x,y,bins=[xe,ye])[0];joint=counts/counts.sum();px=joint.sum(axis=1);py=joint.sum(axis=0)
    def entropy(p):return float(-np.sum(p[p>0]*np.log(p[p>0])))
    hx,hy,hxy=entropy(px),entropy(py),entropy(joint.ravel());mi=max(0.,hx+hy-hxy)
    return mi,float((hx+hy-2*mi)/hxy) if hxy>0 else 0.


def block_permutation(n,rng):
    blocks=[np.arange(i,min(i+20,n)) for i in range(0,n,20)]
    return np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])


def compute():
    """I distinguish a known synthetic relationship from uncertain observed market dependence."""
    rng=np.random.default_rng(51);x=rng.normal(size=2400);y=x*x+.3*rng.normal(size=2400)
    xe,ye=edges(x[:1200],10),edges(y[:1200],10);mi,vi=information(x[1200:],y[1200:],xe,ye)
    toy=pd.DataFrame({'x':x[1200:],'y':y[1200:]});toy_summary=dict(correlation=float(np.corrcoef(x[1200:],y[1200:])[0,1]),mutual_information=mi,normalized_vi=vi)
    prices=pd.concat({s:load_prices(s).close for s in FUNDS},axis=1).dropna();returns=np.log(prices).diff().dropna();rows=[];clouds=[]
    for a,b in combinations(FUNDS,2):
        train=returns.loc['2010':'2018',[a,b]]
        for bins in [8,10,12]:
            xe,ye=edges(train[a],bins),edges(train[b],bins)
            for year in range(2021,2027):
                test=returns.loc[str(year),[a,b]];values=test.to_numpy();mi,vi=information(values[:,0],values[:,1],xe,ye)
                null=[];local=np.random.default_rng(51)
                for _ in range(60):
                    shuffled=values[block_permutation(len(test),local),1];null.append(information(values[:,0],shuffled,xe,ye)[0])
                rows.append(dict(first=a,second=b,year=year,bins=bins,observations=len(test),correlation=float(test.corr().iloc[0,1]),mutual_information=mi,normalized_vi=vi,
                                 null_median=float(np.median(null)),null_p95=float(np.quantile(null,.95)),excess_mi=mi-float(np.median(null))))
        if (a,b) in [('IWM','IEF'),('IAU','UUP'),('IAU','USO')]:
            part=returns.loc['2026',[a,b]].reset_index(names='date');part.columns=['date','x','y'];part['pair']=a+'/'+b;clouds.append(part)
    return {'assumptions':{'training_bins':'2010-2018','evaluation':'2021-2026','bins':[8,10,12],'null_permutations':60,'null_block':20,'interpretation':'I report contemporaneous dependence diagnostics, not causality, future direction, corrected hypothesis-test discoveries or trading profit.'},
            'summary':pd.DataFrame(rows),'toy':toy,'toy_summary':toy_summary,'clouds':pd.concat(clouds,ignore_index=True)}


if __name__=='__main__':print_result(compute())
