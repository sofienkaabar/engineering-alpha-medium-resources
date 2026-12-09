"""I reproduce the numerical experiment for my article."""
import io,json,zipfile
import numpy as np
import pandas as pd
import requests
FEE = 0.001
SEED = 20261126
STOCKS = ['XOM', 'CVX', 'EOG']

def load_daily(symbol):
    """I fetch adjusted OHLC for my fixed study period."""
    r = requests.get(f'https://query1.finance.yahoo.com/v8/finance/chart/{symbol}', params={'period1': 1104537600, 'period2': 1795651200, 'interval': '1d', 'events': 'div,splits'}, headers={'User-Agent': 'Mozilla/5.0'}, timeout=90)
    r.raise_for_status()
    raw = r.json()['chart']['result'][0]
    dates = pd.to_datetime(raw['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    frame = pd.DataFrame(raw['indicators']['quote'][0], index=dates)
    ratio = pd.Series(raw['indicators']['adjclose'][0]['adjclose'], index=dates) / frame.close
    for c in ['open', 'high', 'low', 'close']:
        frame[c] *= ratio
    frame = frame.loc[:'2026-11-25'].dropna(subset=['open', 'high', 'low', 'close', 'volume'])
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    assert (frame[['open', 'high', 'low', 'close']] > 0).all().all()
    assert (frame.high >= frame[['open', 'close', 'low']].max(axis=1) - 1e-06).all()
    assert (frame.low <= frame[['open', 'close', 'high']].min(axis=1) + 1e-06).all()
    return frame

def account_stats(curve, start=1.0):
    """I report losses from opening valuations after the scheduled transaction charges."""
    values = curve.wealth.to_numpy()
    peaks = np.maximum.accumulate(np.r_[start, values])[1:]
    dd = values / peaks - 1
    years = (pd.Timestamp(curve.date.iloc[-1]) - pd.Timestamp(curve.date.iloc[0])).days / 365.25
    return {'net_return_pct': float((values[-1] / start - 1) * 100), 'cagr_pct': float(((values[-1] / start) ** (1 / years) - 1) * 100), 'max_drawdown_pct': float(dd.min() * 100)}

def features(d):
    """I keep both channel boundaries strictly in the past."""
    upper = d.close.rolling(20).max().shift()
    lower = d.close.rolling(10).min().shift()
    return pd.DataFrame({'upper': upper, 'lower': lower, 'buy': (d.close > upper) & (d.close.shift() <= upper.shift()), 'sell': d.close < lower})

def simulate(d, stock, fast):
    """I permit only one fast attempt in an episode, after a realized losing exit."""
    f = features(d)
    start = int(np.flatnonzero(d.index >= pd.Timestamp('2019-01-01'))[0])
    end = len(d) - 1
    cash = 1.0
    quantity = 0.0
    pending = None
    used = False
    window = None
    entry = None
    trades = []
    windows = []
    curve = []
    exposed = 0

    def finish(i, boundary=None):
        nonlocal cash, quantity, entry, window
        cash = quantity * d.open.iloc[i] * (1 - FEE)
        net = cash / entry['capital'] - 1
        row = {**entry, 'stock': stock, 'method': 'Fast re-entry' if fast else 'Plain breakout', 'exit_position': i, 'exit_date': str(d.index[i].date()), 'net': float(net), 'pnl_initial_pct': float((cash - entry['capital']) * 100)}
        trades.append(row)
        quantity = 0.0
        if fast and net < 0 and (not used) and (boundary is not None):
            window = {'stock': stock, 'exit_position': i, 'exit_date': str(d.index[i].date()), 'boundary': float(boundary), 'deadline_position': i + 4, 'status': 'Expired'}
            windows.append(window)
        else:
            window = None
        entry = None
    for i in range(start, end + 1):
        if pending:
            action, signal, kind, boundary = pending
            pending = None
            if action == 'sell' and quantity > 0:
                finish(i, boundary)
            elif action == 'buy' and quantity == 0 and (i < end):
                capital = cash
                quantity = cash / ((1 + FEE) * d.open.iloc[i])
                cash = 0.0
                entry = {'entry_position': i, 'entry_date': str(d.index[i].date()), 'signal_date': str(d.index[signal].date()), 'kind': kind, 'capital': capital}
                if kind == 'Fast':
                    used = True
                else:
                    used = False
                if window is not None:
                    window['status'] = 'Re-entered' if kind == 'Fast' else 'Normal breakout'
                    window['entry_date'] = entry['entry_date']
                window = None
        if i == end and quantity > 0:
            finish(i)
        curve.append({'stock': stock, 'method': 'Fast re-entry' if fast else 'Plain breakout', 'date': str(d.index[i].date()), 'wealth': float(cash + quantity * d.open.iloc[i])})
        if quantity > 0:
            exposed += 1
        if i >= end - 1:
            continue
        if quantity > 0:
            if bool(f.sell.iloc[i]):
                pending = ('sell', i, None, float(f.lower.iloc[i]))
        else:
            if window is not None and i > window['deadline_position']:
                window = None
            if bool(f.buy.iloc[i]):
                pending = ('buy', i, 'Normal', None)
            elif fast and window is not None and (d.close.iloc[i] > window['boundary']) and (d.close.iloc[i - 1] <= window['boundary']):
                pending = ('buy', i, 'Fast', None)
    c = pd.DataFrame(curve)
    t = pd.DataFrame(trades)
    stats = account_stats(c)
    stats.update(stock=stock, method='Fast re-entry' if fast else 'Plain breakout', trades=len(t), exposure_pct=exposed / (end - start) * 100, mean_trade_pct=float(t.net.mean() * 100))
    return (stats, t, c, pd.DataFrame(windows))

def compute():
    """I compare the whole funded account, rather than cherry-picking rescued trades."""
    rows = []
    trades = []
    curves = []
    windows = []
    frames = {}
    for stock in STOCKS:
        d = load_daily(stock)
        frames[stock] = d
        for fast in [False, True]:
            row, t, c, w = simulate(d, stock, fast)
            rows.append(row)
            trades.append(t)
            curves.append(c)
            if fast:
                windows.append(w)
        dates = curves[-1].date
        start = d.index.get_loc(dates.iloc[0])
        values = d.open.iloc[start:].to_numpy() / d.open.iloc[start] / (1 + FEE)
        values[-1] *= 1 - FEE
        c = pd.DataFrame({'stock': stock, 'method': 'Buy and hold', 'date': dates, 'wealth': values})
        row = account_stats(c)
        row.update(stock=stock, method='Buy and hold', trades=1, exposure_pct=100.0, mean_trade_pct=(values[-1] - 1) * 100)
        rows.append(row)
        curves.append(c)
    all_trades = pd.concat(trades, ignore_index=True)
    all_curves = pd.concat(curves, ignore_index=True)
    summary = pd.DataFrame(rows)
    annual = []
    for (stock, method), g in all_curves.groupby(['stock', 'method'], sort=False):
        delta = g.wealth.diff()
        delta.iloc[0] = g.wealth.iloc[0] - 1
        for year, values in delta.groupby(g.date.str[:4]):
            annual.append({'stock': stock, 'method': method, 'year': year, 'contribution_initial_pct': float(values.sum() * 100)})
    selected = all_trades.loc[all_trades.kind.eq('Fast')]
    case = selected.sort_values(['signal_date', 'stock']).iloc[0]
    keys = {'fast_trades': len(selected), 'fast_losing_trades': int(selected.net.lt(0).sum()), 'fast_mean_pct': float(selected.net.mean() * 100), 'fast_win_pct': float(selected.net.gt(0).mean() * 100), 'case_stock': case.stock, 'case_signal': case.signal_date, 'case_entry': case.entry_date, 'case_exit': case.exit_date, 'case_net_pct': float(case.net * 100), 'fee_per_side': FEE}
    return {'tables': {'summary': summary, 'trades': all_trades, 'portfolio': all_curves, 'windows': pd.concat(windows, ignore_index=True), 'annual': pd.DataFrame(annual)}, 'keys': keys, 'frames': frames}

if __name__=='__main__':
    result=compute()
    print(result['tables']['summary'].to_string(index=False))
    print(json.dumps(result['keys'],indent=2,allow_nan=False))
