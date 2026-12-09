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

def target_holdings(cash, shares, prices, weights):
    """I solve target holdings after proportional costs without borrowing money."""
    shares = np.asarray(shares, dtype=float)
    prices = np.asarray(prices, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (weights < 0).any() or weights.sum() > 1 + 1e-12:
        raise ValueError('I keep these target weights long-only and fully funded.')
    current = shares * prices
    equity = cash + current.sum()
    after = equity
    for _ in range(50):
        after = equity - FEE * np.abs(weights * after - current).sum()
    desired = weights * after
    charge = FEE * np.abs(desired - current).sum()
    remaining = equity - charge - desired.sum()
    if remaining < -1e-10:
        raise ArithmeticError('I cannot fund these orders with my available cash.')
    return (max(0.0, remaining), desired / prices, charge)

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
                print('I show the first 20 rows; compute() returns the complete table.')
        else:
            print(json.dumps(value, indent=2, allow_nan=False, default=str))

from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

FUNDS=['VTI','VEA','VWO','IEF','TIP','IAU','VNQ','DBC']


def hrp(covariance):
    """I cluster correlations, order the leaves and bisect their variance budgets."""
    sigma=np.sqrt(np.diag(covariance));correlation=covariance/np.outer(sigma,sigma)
    distance=np.sqrt(np.maximum(0,(1-np.clip(correlation,-1,1))/2));np.fill_diagonal(distance,0)
    tree=linkage(squareform(distance,checks=False),method='single')
    order=list(leaves_list(tree));weights=np.ones(len(order));groups=[order]
    def variance(indices):
        cov=covariance[np.ix_(indices,indices)];w=1/np.diag(cov);w=w/w.sum()
        return float(w@cov@w)
    while groups:
        following=[]
        for group in groups:
            if len(group)<2:continue
            cut=len(group)//2;left,right=group[:cut],group[cut:]
            a,b=variance(left),variance(right);fraction=b/(a+b)
            weights[left]*=fraction;weights[right]*=(1-fraction)
            following.extend([left,right])
        groups=following
    return weights/weights.sum(),tree


def simulate(opens,returns,method):
    """I rebalance at a new month's opening using only earlier completed returns."""
    cash,shares=1.,np.zeros(len(FUNDS));rows=[];prior_month=None;last_tree=None;last_cov=None
    for i,(day,price) in enumerate(opens.iterrows()):
        charge=0.;turnover=0.;month=(day.year,day.month)
        if i<len(opens)-1 and (i==0 or (method!='buy_hold' and month!=prior_month)):
            training=returns.loc[returns.index<day].tail(252)
            assert len(training)==252
            covariance=training.cov().to_numpy()
            if method=='hrp':weights,last_tree=hrp(covariance);last_cov=covariance
            elif method=='inverse_volatility':weights=1/np.sqrt(np.diag(covariance));weights/=weights.sum()
            else:weights=np.full(len(FUNDS),1/len(FUNDS))
            equity=cash+shares@price.to_numpy();old=shares.copy()
            cash,shares,charge=target_holdings(cash,shares,price,weights)
            turnover=float(np.abs((shares-old)*price.to_numpy()).sum()/equity)
        if i==len(opens)-1:
            charge+=FEE*float(shares@price.to_numpy());cash+=float(shares@price.to_numpy())*(1-FEE);shares[:]=0
        equity=cash+shares@price.to_numpy();row=dict(date=day,equity=equity,fees=charge,turnover=turnover)
        row.update({s:float(q*p/equity) for s,q,p in zip(FUNDS,shares,price)})
        rows.append(row);prior_month=month
    return pd.DataFrame(rows).set_index('date'),last_tree,last_cov


def compute():
    """I compare the hierarchy with simple funded allocations after transaction charges."""
    data={s:load_prices(s) for s in FUNDS}
    closes=pd.concat({s:p.close for s,p in data.items()},axis=1).dropna()
    opens=pd.concat({s:p.open for s,p in data.items()},axis=1).reindex(closes.index).loc['2012':]
    returns=np.log(closes).diff().dropna();summaries=[];allocations=[];accounts=[]
    for method in ['hrp','equal_weight','inverse_volatility','buy_hold']:
        history,tree,cov=simulate(opens,returns,method)
        summaries.append(dict(method=method,**account_summary(history.equity),
                              annual_vol_pct=100*history.equity.pct_change().std()*np.sqrt(252),
                              average_largest_weight=history[FUNDS].max(axis=1).mean(),
                              annual_traded_fraction=history.turnover.sum()/((opens.index[-1]-opens.index[0]).days/365.25)))
        part=history.reset_index();part['method']=method;accounts.append(part)
        if method=='hrp':
            final_tree=tree;final_cov=cov
    return {'assumptions':{'start':str(opens.index[0].date()),'end':str(opens.index[-1].date()),'lookback':252,'cost_each_side':FEE,'cash_interest':0,'cluster_linkage':'single'},
            'summary':pd.DataFrame(summaries),'accounts':pd.concat(accounts,ignore_index=True),
            'last_tree':pd.DataFrame(final_tree,columns=['left','right','distance','members']),
            'last_covariance':pd.DataFrame(final_cov,index=FUNDS,columns=FUNDS).reset_index(names='asset')}


if __name__=='__main__':print_result(compute())
