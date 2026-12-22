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
                print('I show the first20 rows; compute() returns the full table.')
        else:
            print(json.dumps(value, indent=2, allow_nan=False, default=str))

from scipy.optimize import minimize


def minimum_variance(covariance,cap=1.):
    """I solve a long-only, fully invested variance problem with an explicit optional cap."""
    n=len(covariance)
    if n==1:return np.ones(1)
    scale=np.trace(covariance)/n;matrix=covariance/max(scale,1e-15)
    result=minimize(lambda w:float(w@matrix@w),np.full(n,1/n),jac=lambda w:2*matrix@w,
                    bounds=[(0,cap)]*n,constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(n)},
                    method='SLSQP',options={'ftol':1e-11,'maxiter':500})
    if not result.success:raise ArithmeticError('I could not solve the declared allocation: '+result.message)
    weights=np.maximum(result.x,0);weights/=weights.sum()
    assert weights.max()<=cap+1e-7
    return weights


def portfolio_experiment(symbols,allocators,start='2015-01-01'):
    """I estimate at completed past closes, then rebalance at the next monthly opening."""
    data={s:load_prices(s) for s in symbols}
    closes=pd.concat({s:p.close for s,p in data.items()},axis=1).dropna()
    opens=pd.concat({s:p.open for s,p in data.items()},axis=1).reindex(closes.index).loc[start:]
    returns=np.log(closes).diff().dropna();summaries=[];accounts=[];budgets=[];last_training=None
    for name,allocate in allocators.items():
        cash,shares=1.,np.zeros(len(symbols));prior_month=None;rows=[]
        for i,(day,price) in enumerate(opens.iterrows()):
            month=(day.year,day.month);charge=0.;turnover=0.
            if i<len(opens)-1 and (i==0 or month!=prior_month):
                train=returns.loc[returns.index<day].tail(252);assert len(train)==252
                weights,cov,details=allocate(train.to_numpy());before=cash+shares@price.to_numpy();old=shares.copy()
                cash,shares,charge=target_holdings(cash,shares,price,weights)
                turnover=float(np.abs((shares-old)*price.to_numpy()).sum()/before)
                budget=dict(date=day,method=name,predicted_vol_pct=100*np.sqrt(weights@cov@weights*252),**details)
                future=returns.loc[returns.index>day].head(20)
                budget['later_fixed_weight_vol_pct']=100*(future.to_numpy()@weights).std(ddof=1)*np.sqrt(252) if len(future)==20 else np.nan
                budget.update({s:float(w) for s,w in zip(symbols,weights)});budgets.append(budget);last_training=train
            if i==len(opens)-1:
                value=float(shares@price.to_numpy());charge+=FEE*value;cash+=value*(1-FEE);shares[:]=0
            equity=cash+shares@price.to_numpy();rows.append(dict(date=day,equity=equity,fees=charge,turnover=turnover,largest_weight=float(np.max(shares*price.to_numpy()/equity))))
            prior_month=month
        history=pd.DataFrame(rows).set_index('date');summary=dict(method=name,**account_summary(history.equity),annual_vol_pct=100*history.equity.pct_change().std()*np.sqrt(252),
                     average_largest_weight_pct=100*history.largest_weight.mean(),annual_traded_fraction=history.turnover.sum()/((opens.index[-1]-opens.index[0]).days/365.25))
        summaries.append(summary);part=history.reset_index();part['method']=name;accounts.append(part)
    # I keep a genuinely unrebalanced reference alongside the monthly equal-weight rule.
    cash,shares,_=target_holdings(1.,np.zeros(len(symbols)),opens.iloc[0],np.full(len(symbols),1/len(symbols)))
    held=[]
    for i,(day,price) in enumerate(opens.iterrows()):
        equity=float(cash+shares@price.to_numpy());charge=FEE/(1+FEE) if i==0 else 0.
        if i==len(opens)-1:
            value=float(shares@price.to_numpy());charge+=FEE*value;cash+=value*(1-FEE);shares[:]=0;equity=cash
        held.append(dict(date=day,equity=equity,fees=charge,turnover=1/(1+FEE) if i==0 else 0.,largest_weight=float(np.max(shares*price.to_numpy()/equity))))
    history=pd.DataFrame(held).set_index('date');summaries.append(dict(method='buy_hold',**account_summary(history.equity),annual_vol_pct=100*history.equity.pct_change().std()*np.sqrt(252),average_largest_weight_pct=100*history.largest_weight.mean(),annual_traded_fraction=history.turnover.sum()/((opens.index[-1]-opens.index[0]).days/365.25)))
    part=history.reset_index();part['method']='buy_hold';accounts.append(part)
    return pd.DataFrame(summaries),pd.concat(accounts,ignore_index=True),pd.DataFrame(budgets),last_training


def block_sample(values,rng,block=21):
    """I perturb past observations in contiguous blocks, without using future returns."""
    starts=rng.integers(0,len(values)-block+1,int(np.ceil(len(values)/block)))
    positions=np.concatenate([np.arange(i,i+block) for i in starts])[:len(values)]
    return values[positions]

from scipy.optimize import minimize_scalar
from sklearn.covariance import LedoitWolf

STOCKS=['AAPL','MSFT','ORCL','JPM','BAC','GS','XOM','CVX','COP','JNJ','MRK','PFE','PG','KO','PEP','CAT','DE','HON','WMT','TGT']


def clean_covariance(values):
    """I fit a finite-sample noise model, retaining original marginal volatility scales."""
    covariance=np.cov(values,rowvar=False);sigma=np.sqrt(np.diag(covariance));correlation=covariance/np.outer(sigma,sigma)
    eigenvectors_values,eigenvectors=np.linalg.eigh(correlation);eigenvalues=eigenvectors_values
    q=len(values)/values.shape[1];bandwidth=.05
    def objective(variance):
        lower=variance*(1-np.sqrt(1/q))**2;upper=variance*(1+np.sqrt(1/q))**2
        grid=np.linspace(lower+1e-7,upper-1e-7,150)
        theory=q*np.sqrt((upper-grid)*(grid-lower))/(2*np.pi*variance*grid)
        empirical=np.exp(-.5*((grid[:,None]-eigenvalues)/bandwidth)**2).mean(axis=1)/(bandwidth*np.sqrt(2*np.pi))
        return float(np.mean((theory-empirical)**2))
    fit=minimize_scalar(objective,bounds=(.05,1.),method='bounded',options={'xatol':1e-5})
    noise_edge=fit.x*(1+np.sqrt(1/q))**2;noisy=eigenvalues<=noise_edge;replacement=eigenvalues.copy()
    if noisy.any():replacement[noisy]=eigenvalues[noisy].mean()
    cleaned=(eigenvectors*replacement)@eigenvectors.T;d=np.sqrt(np.diag(cleaned));cleaned/=np.outer(d,d)
    return cleaned*np.outer(sigma,sigma),dict(noise_edge=float(noise_edge),retained_components=int((~noisy).sum()),noise_variance=float(fit.x)),eigenvalues


def allocation(values,method):
    raw=np.cov(values,rowvar=False);details={}
    if method=='denoised':cov,details,_=clean_covariance(values)
    elif method=='ledoit_wolf':cov=LedoitWolf().fit(values).covariance_
    else:cov=raw
    weights=np.full(len(STOCKS),1/len(STOCKS)) if method=='equal_weight' else minimum_variance(cov,.25)
    return weights,cov,details


def compute():
    """I compare the cleaner with raw estimates, shrinkage and equal weights after costs."""
    methods={name:(lambda x,name=name:allocation(x,name)) for name in ['raw','denoised','ledoit_wolf','equal_weight']}
    summary,accounts,budgets,train=portfolio_experiment(STOCKS,methods)
    cleaned,info,eigenvalues=clean_covariance(train.to_numpy());spectrum=pd.DataFrame({'eigenvalue':eigenvalues,'noise_edge':info['noise_edge']})
    rng=np.random.default_rng(49);sensitivity=[]
    for repetition in range(24):
        values=block_sample(train.to_numpy(),rng)
        for method in ['raw','denoised','ledoit_wolf']:
            weights,_,_=allocation(values,method)
            sensitivity.extend(dict(repetition=repetition,method=method,stock=s,weight=float(w)) for s,w in zip(STOCKS,weights))
    return {'assumptions':{'start':'2015-01-02','end':'2026-12-11 opening','cost_each_side':FEE,'lookback':252,'max_weight':.25,'noise_model':'Marchenko-Pastur, Gaussian density bandwidth0.05','interpretation':'I use a model-based noise cutoff, not knowledge of the true covariance. Risk forecasts concern a fixed-weight return basket, not trading profit.'},
            'summary':summary,'accounts':accounts,'budgets':budgets,'spectrum':spectrum,'sensitivity':pd.DataFrame(sensitivity)}


if __name__=='__main__':print_result(compute())
