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


from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from sklearn.ensemble import HistGradientBoostingClassifier

STOCKS=['ADBE','TXN','AMGN','LMT']


def examples(stock):
    """I form completed-close inputs and a later-opening net-direction label."""
    p=load_prices(stock);frame=pd.DataFrame(index=p.index)
    for k in [5,10,20,60]:frame['return_'+str(k)]=p.close.pct_change(k)
    for k in [20,50,100]:frame['distance_'+str(k)]=p.close/p.close.rolling(k).mean()-1
    for k in [10,20,60]:frame['volatility_'+str(k)]=np.log(p.close).diff().rolling(k).std()
    change=p.close.diff();gain=change.clip(lower=0).ewm(alpha=1/14,adjust=False).mean();loss=(-change.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    frame['rsi14']=100-100/(1+gain/loss);frame['net_return']=p.open.shift(-6)/p.open.shift(-1)*(1-FEE)/(1+FEE)-1
    frame['label_end']=pd.Series(p.index,index=p.index).shift(-6)
    return frame.dropna().loc['2010':]


def permutation(index,rng):
    """I shuffle contiguous twenty-observation blocks separately within evaluation years."""
    positions=np.arange(len(index));result=positions.copy()
    for year in sorted(set(index.year)):
        chosen=positions[index.year==year];blocks=[chosen[i:i+20] for i in range(0,len(chosen),20)]
        result[chosen]=np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
    return result


def compute():
    """I inspect one frozen model and report its skill before interpreting its importance."""
    metrics=[];importance=[];groups=[];examples_out=[]
    for stock in STOCKS:
        frame=examples(stock);features=[c for c in frame.columns if c not in ['net_return','label_end']]
        train=frame.loc[frame.label_end<'2021-01-01'];test=frame.loc[frame.index>='2021-01-01'];x=train[features];y=(train.net_return>0).astype(int)
        corr=x.corr().to_numpy();distance=np.sqrt(np.maximum(0,1-np.abs(corr)));np.fill_diagonal(distance,0)
        clusters=fcluster(linkage(squareform(distance,checks=False),method='average'),t=.45,criterion='distance')
        families={str(i):[features[j] for j in np.flatnonzero(clusters==i)] for i in sorted(set(clusters))}
        for group,members in families.items():groups.extend(dict(stock=stock,group=group,feature=f) for f in members)
        model=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=7,min_samples_leaf=40,learning_rate=.05,early_stopping=False,random_state=50)
        model.fit(x,y);truth=(test.net_return>0).to_numpy();base=model.predict_proba(test[features])[:,1];base_score=float(np.square(base-truth).mean())
        baseline=float(np.square(y.mean()-truth).mean());metrics.append(dict(stock=stock,forecasts=len(test),model_brier=base_score,constant_brier=baseline,training_positive_pct=100*y.mean()))
        experiments=[('individual',f,[f]) for f in features]+[('group','group_'+g,members) for g,members in families.items()]
        for kind,name,members in experiments:
            rng=np.random.default_rng(50)
            for repetition in range(10):
                perm=permutation(test.index,rng);perturbed=test[features].copy();perturbed.loc[:,members]=test.iloc[perm][members].to_numpy()
                changed=model.predict_proba(perturbed)[:,1];increase=float(np.square(changed-truth).mean()-base_score)
                importance.append(dict(stock=stock,kind=kind,name=name,repetition=repetition,columns=len(members),brier_increase=increase))
                if kind=='group' and members==max(families.values(),key=len) and repetition==0:
                    examples_out.extend(dict(stock=stock,date=day,original=float(a),perturbed=float(b)) for day,a,b in zip(test.index[:20],base[:20],changed[:20]))
    return {'assumptions':{'cost_each_side':FEE,'training_labels_before':'2021-01-01','evaluation':'2021 through last mature label','permutation_block':20,'permutations':10,'group_distance_cut':.45,'interpretation':'I measure reliance of a fitted model, not intrinsic indicator value, causality or a tradable profit.'},
            'summary':pd.DataFrame(metrics),'importance':pd.DataFrame(importance),'groups':pd.DataFrame(groups),'examples':pd.DataFrame(examples_out)}


if __name__=='__main__':print_result(compute())
