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


FUNDS=['DIA','IWM','EFA']
def seasonal_events(p):
    """I retain only complete seven-session holiday opportunities and their following exit opening."""
    rows=[];controls=[];strip=[]
    for year in range(2003,2026):
        dec=p.index[(p.index.year==year)&(p.index.month==12)];jan=p.index[(p.index.year==year+1)&(p.index.month==1)];days=dec[-5:].append(jan[:2]);assert len(days)==7;entry=days[0];i=p.index.get_loc(entry);exitday=p.index[i+7];net=p.open.loc[exitday]/p.open.loc[entry]*(1-FEE)/(1+FEE)-1
        rows.append(dict(season=year,entry_day=entry,exit_day=exitday,net_return_pct=100*net))
        for k,day in enumerate(days):strip.append(dict(season=year,session=k+1,date=day,next_open_day=p.index[i+k+1],open_to_next_open_pct=100*(p.open.iloc[i+k+1]/p.open.iloc[i+k]-1)))
        earlier=p.index[(p.index.year==year)&(p.index<=entry)];positions=[p.index.get_loc(d) for d in earlier]
        for j in range(0,len(positions)-7,7):
            a,b=positions[j],positions[j+7]
            if p.index[b]>entry:continue
            controls.append(dict(season=year,entry_day=p.index[a],exit_day=p.index[b],net_return_pct=100*(p.open.iloc[b]/p.open.iloc[a]*(1-FEE)/(1+FEE)-1)))
    return pd.DataFrame(rows),pd.DataFrame(controls),pd.DataFrame(strip)
def compute():
    """I compare seasons with same-year ordinary windows while keeping the unfinished season out."""
    data=panel(FUNDS);events=[];controls=[];strips=[];summary=[];accounts=[];bootstrap=[]
    for stock,p in data.items():
        e,c,strip=seasonal_events(p);ordinary=c.groupby('season').net_return_pct.mean();e['ordinary_mean_pct']=e.season.map(ordinary);e['excess_pct']=e.net_return_pct-e.ordinary_mean_pct
        for part in [e,c,strip]:part['stock']=stock
        events.append(e);controls.append(c);strips.append(strip);targets=pd.DataFrame(np.nan,index=p.index,columns=[stock])
        for r in e.itertuples():targets.loc[r.entry_day,stock]=1;targets.loc[r.exit_day,stock]=0
        opens=pd.DataFrame({stock:p.open});a,_,_=sleeves(opens,targets,e.entry_day.iloc[0],e.exit_day.iloc[-1]);b,_,_=hold(opens,e.entry_day.iloc[0],e.exit_day.iloc[-1]);summary.append(dict(stock=stock,method='seasonal',**account_summary(a.equity),seasons=len(e),mean_trade_net_pct=e.net_return_pct.mean(),positive_seasons_pct=100*(e.net_return_pct>0).mean(),ordinary_mean_net_pct=e.ordinary_mean_pct.mean(),mean_excess_pct=e.excess_pct.mean()));summary.append(dict(stock=stock,method='buy_hold',**account_summary(b.equity),seasons=len(e),mean_trade_net_pct=np.nan,positive_seasons_pct=np.nan,ordinary_mean_net_pct=np.nan,mean_excess_pct=np.nan));a=a.reset_index();a['stock']=stock;accounts.append(a)
        rng=np.random.default_rng(60);means=e.excess_pct.to_numpy()[rng.integers(0,len(e),size=(2000,len(e)))].mean(axis=1);bootstrap.extend(dict(stock=stock,repetition=i,mean_excess_pct=float(v)) for i,v in enumerate(means))
    return dict(assumptions=dict(cost_each_side=FEE,seasons='2003/04 through2025/26',entry='First opening among last5 December sessions',exit='Opening immediately after first2 January sessions',interpretation='I test an executable opening-based version, which differs from the conventional close-to-close statistic. Same-year controls and whole-season resampling are descriptive, not a causal or multiplicity-corrected discovery.'),summary=pd.DataFrame(summary),events=pd.concat(events,ignore_index=True),controls=pd.concat(controls,ignore_index=True),strip=pd.concat(strips,ignore_index=True),bootstrap=pd.DataFrame(bootstrap),accounts=pd.concat(accounts,ignore_index=True))
if __name__=='__main__':print_result(compute())
