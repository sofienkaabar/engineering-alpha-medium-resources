"""I run my original article experiments with explicit funding and fixed market inputs."""
import json,os
from pathlib import Path
from urllib.parse import quote
import numpy as np,pandas as pd,requests
FEE=.001
END='2026-12-22'

def load_prices(symbol):
    """I retain a fixed completed-session cutoff and consistently adjusted OHLC units."""
    directory=os.environ.get('EA_DATA_DIR');path=Path(directory)/(quote(symbol,safe='')+'.json') if directory else None
    if path and path.exists():data=json.loads(path.read_text(encoding='utf-8'))
    else:
        response=requests.get('https://query1.finance.yahoo.com/v8/finance/chart/'+quote(symbol,safe=''),params={'period1':946684800,'period2':int(pd.Timestamp(END,tz='UTC').timestamp()),'interval':'1d','events':'div,splits'},headers={'User-Agent':'Mozilla/5.0'},timeout=100);response.raise_for_status();data=response.json()
    raw=data['chart']['result'][0];zone=raw['meta'].get('exchangeTimezoneName') or raw['meta'].get('exchangeTimezone');assert zone
    index=pd.to_datetime(raw['timestamp'],unit='s',utc=True).tz_convert(zone).tz_localize(None).normalize();p=pd.DataFrame(raw['indicators']['quote'][0],index=index)[['open','high','low','close','volume']].astype(float);p['dollar_volume']=p.close*p.volume
    factor=np.asarray(raw['indicators']['adjclose'][0]['adjclose'],dtype=float)/p.close.to_numpy();p.loc[:,['open','high','low','close']]=p[['open','high','low','close']].mul(factor,axis=0);p=p.dropna(subset=['open','high','low','close']);p=p.loc[(p.index<pd.Timestamp(END))&(p[['open','high','low','close']]>0).all(axis=1)]
    assert len(p) and p.index.is_monotonic_increasing and not p.index.duplicated().any();assert ((p.high>=p[['open','close']].max(axis=1))&(p.low<=p[['open','close']].min(axis=1))).all();return p

def panel(symbols):
    """I align every instrument to common observed sessions."""
    data={s:load_prices(s) for s in symbols};index=data[symbols[0]].index
    for p in data.values():index=index.intersection(p.index)
    return {s:p.reindex(index) for s,p in data.items()}

def account_summary(equity):
    """I include initial capital and entry costs in every account result and drawdown."""
    values=np.r_[1.,np.asarray(equity)];years=max((equity.index[-1]-equity.index[0]).days/365.25,1/365.25)
    return dict(net_return_pct=100*(values[-1]-1),annualized_return_pct=100*(values[-1]**(1/years)-1),max_drawdown_pct=100*np.min(values/np.maximum.accumulate(values)-1))

def sleeves(opens,targets,start,end=None,settle=None):
    """I fund equal initial sleeves separately, acting only on targets known at an opening."""
    opens=opens.loc[start:end];targets=targets.reindex(index=opens.index,columns=opens.columns);n=len(opens.columns);cash=np.full(n,1/n);shares=np.zeros(n);records=[];parts=[];previous=np.full(n,1/n);entry={};trades=[]
    if settle is not None:settle=settle.reindex(index=opens.index,columns=opens.columns,fill_value=False)
    for i,(day,row) in enumerate(opens.iterrows()):
        price=row.to_numpy();old=shares*price;exit_fee=np.zeros(n)
        if settle is not None:
            closing=settle.loc[day].to_numpy(dtype=bool)&(old>0)
            exit_fee[closing]=FEE*old[closing]
            for j in np.flatnonzero(closing):
                symbol=opens.columns[j];first,initial,capital=entry.pop(symbol);trades.append(dict(stock=symbol,entry_day=first,exit_day=day,entry_price=initial,exit_price=float(price[j]),entry_equity=capital,net_return_pct=100*(price[j]/initial*(1-FEE)/(1+FEE)-1)))
            cash+=np.where(closing,old-exit_fee,0);shares[closing]=0;old[closing]=0
        before=cash+old;desired=targets.loc[day].to_numpy().copy()
        if i==len(opens)-1:desired[:]=0
        active=np.isfinite(desired);weight=np.nan_to_num(desired);assert ((weight>=0)&(weight<=1)).all()
        buying=weight*before>=old;after=np.where(buying,(before+FEE*old)/(1+FEE*weight),(before-FEE*old)/(1-FEE*weight));new=np.where(active,weight*after,old);fee=FEE*np.abs(new-old)
        for j,symbol in enumerate(opens.columns):
            if old[j]<=1e-14 and new[j]>1e-14:entry[symbol]=(day,float(price[j]),float(before[j]))
            if old[j]>1e-14 and new[j]<=1e-14:
                first,initial,capital=entry.pop(symbol);trades.append(dict(stock=symbol,entry_day=first,exit_day=day,entry_price=initial,exit_price=float(price[j]),entry_equity=capital,net_return_pct=100*(price[j]/initial*(1-FEE)/(1+FEE)-1)))
        cash=before-fee-new;shares=new/price;assert cash.min()>-1e-10;equity=cash+new;pnl=equity-previous;total_fee=fee+exit_fee
        records.append(dict(date=day,equity=float(equity.sum()),fees=float(total_fee.sum()),invested_fraction=float(new.sum()/equity.sum())))
        parts.extend(dict(date=day,stock=s,equity=float(e),pnl=float(v),fees=float(f),weight=float(vp/equity.sum())) for s,e,v,f,vp in zip(opens.columns,equity,pnl,total_fee,new));previous=equity
    assert not entry
    return pd.DataFrame(records).set_index('date'),pd.DataFrame(parts),pd.DataFrame(trades)

def hold(opens,start,end=None):
    """I apply entry and final liquidation charges to the unrebalanced reference."""
    targets=pd.DataFrame(np.nan,index=opens.index,columns=opens.columns);first=opens.loc[start:end].index[0];targets.loc[first]=1
    return sleeves(opens,targets,start,end)

def event_targets(index,columns,events,size_column='size'):
    """I settle a scheduled exit before opening the next non-overlapping opportunity."""
    target=pd.DataFrame(np.nan,index=index,columns=columns)
    for row in events.itertuples():target.loc[row.exit_day,row.stock]=0;target.loc[row.entry_day,row.stock]=getattr(row,size_column)
    return target

def print_result(result):
    """I print my calculations; I export no article or figure files."""
    for name,value in result.items():
        print('\n'+name)
        if isinstance(value,pd.DataFrame):print(value.head(18).to_string(index=False));print('I retain',len(value),'rows in compute().')
        else:print(json.dumps(value,indent=2,allow_nan=False,default=str))


STOCKS=['ADP','LOW','COST','DHR','ABT','IBM']
def signals(p):
    """I scale unlike inputs with strictly prior observations, preserving their direction."""
    location=(2*p.close-p.high-p.low)/(p.high-p.low).replace(0,np.nan)
    raw=pd.DataFrame({'trend':np.log(p.close/p.close.shift(40)),'reversal':-np.log(p.close/p.close.shift(5)),'pressure':(location*p.dollar_volume).rolling(5).sum()/p.dollar_volume.rolling(5).sum()})
    scale=raw.rolling(252,min_periods=252).std().shift(1);return np.tanh(raw/scale).replace([np.inf,-np.inf],np.nan).fillna(0)
def compute():
    """I compare blending with confirmation without picking a later winning component."""
    data=panel(STOCKS);opens=pd.concat({s:p.open for s,p in data.items()},axis=1);features={s:signals(p) for s,p in data.items()};policies={name:pd.DataFrame({s:f[name].clip(lower=0) for s,f in features.items()}) for name in ['trend','reversal','pressure']}
    policies['blend']=sum(policies.values())/3;policies['confirmation']=pd.DataFrame({s:(f>0).all(axis=1).astype(float) for s,f in features.items()})
    development=[]
    for name in ['trend','reversal','pressure']:
        a,_,_=sleeves(opens,policies[name].shift(1),'2010','2018-12-31');development.append(dict(method=name,**account_summary(a.equity)))
    winner=max(development,key=lambda row:row['net_return_pct'])['method'];policies['selected_earlier']=policies[winner];summaries=[];accounts=[];contributions=[]
    for name,target in policies.items():
        a,part,_=sleeves(opens,target.shift(1),'2019');summaries.append(dict(method=name,**account_summary(a.equity),mean_invested_pct=100*a.invested_fraction.mean()));a=a.reset_index();a['method']=name;accounts.append(a);part['method']=name;contributions.append(part)
    a,part,_=hold(opens,'2019');summaries.append(dict(method='buy_hold',**account_summary(a.equity),mean_invested_pct=100*a.invested_fraction.mean()));a=a.reset_index();a['method']='buy_hold';accounts.append(a)
    f=pd.concat([v.assign(stock=s).reset_index(names='date') for s,v in features.items()],ignore_index=True)
    return dict(assumptions=dict(cost_each_side=FEE,start='2019',end='2026-12-21 opening',scale_prior_sessions=252,sleeves=6,development_winner=winner,interpretation='I blend positive exposure fractions and compare the same maximum funded capital. Realized exposure differs; this is not evidence that correlation alone created profit.'),summary=pd.DataFrame(summaries),development=pd.DataFrame(development),signals=f,accounts=pd.concat(accounts,ignore_index=True),contributions=pd.concat(contributions,ignore_index=True))
if __name__=='__main__':print_result(compute())
