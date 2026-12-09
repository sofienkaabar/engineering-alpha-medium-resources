"""I reproduce the numerical experiment for my article."""
import io,json,zipfile
import numpy as np
import pandas as pd
import requests
FEE = 0.001
SEED = 20261126
FUNDS = ['FXE', 'FXB', 'FXY']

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

def atr(d, length=14):
    """I measure the full session range relative to the preceding close."""
    span = pd.concat([d.high - d.low, (d.high - d.close.shift()).abs(), (d.low - d.close.shift()).abs()], axis=1).max(axis=1)
    return span.rolling(length).mean()

def account_stats(curve, start=1.0):
    """I report losses from opening valuations after the scheduled transaction charges."""
    values = curve.wealth.to_numpy()
    peaks = np.maximum.accumulate(np.r_[start, values])[1:]
    dd = values / peaks - 1
    years = (pd.Timestamp(curve.date.iloc[-1]) - pd.Timestamp(curve.date.iloc[0])).days / 365.25
    return {'net_return_pct': float((values[-1] / start - 1) * 100), 'cagr_pct': float(((values[-1] / start) ** (1 / years) - 1) * 100), 'max_drawdown_pct': float(dd.min() * 100)}

def averages(d):
    """I update only the innovation outside yesterday's noise band."""
    close = d.close.to_numpy()
    band = (0.5 * atr(d).shift()).to_numpy()
    line = np.empty(len(d))
    line[0] = close[0]
    for i in range(1, len(d)):
        innovation = close[i] - line[i - 1]
        threshold = band[i] if np.isfinite(band[i]) else 0.0
        excess = np.sign(innovation) * max(abs(innovation) - threshold, 0)
        line[i] = line[i - 1] + 2 / 51 * excess
    return pd.DataFrame({'Dead zone': line, 'EMA50': d.close.ewm(span=50, adjust=False).mean(), 'EMA100': d.close.ewm(span=100, adjust=False).mean(), 'band': band}, index=d.index)

def simulate(d, lines, method, stock):
    """I act on yesterday's completed signal and pay only when ownership changes."""
    desired = d.close.gt(lines[method])
    start = int(np.flatnonzero(d.index >= pd.Timestamp('2018-01-01'))[0])
    cash = 1.0
    quantity = 0.0
    entry = None
    curve = []
    trades = []
    switches = 0
    exposure = 0
    for i in range(start, len(d)):
        target = bool(desired.iloc[i - 1]) if i < len(d) - 1 else False
        if quantity > 0 and (not target):
            cash = quantity * d.open.iloc[i] * (1 - FEE)
            quantity = 0.0
            trades.append({**entry, 'stock': stock, 'method': method, 'exit_date': str(d.index[i].date()), 'exit_position': i, 'hold': i - entry['entry_position'], 'net': float(cash / entry['capital'] - 1)})
            entry = None
            switches += 1
        if quantity == 0 and target:
            entry = {'entry_date': str(d.index[i].date()), 'entry_position': i, 'capital': cash}
            quantity = cash / (1 + FEE) / d.open.iloc[i]
            cash = 0.0
            switches += 1
        curve.append({'stock': stock, 'method': method, 'date': str(d.index[i].date()), 'wealth': float(cash + quantity * d.open.iloc[i])})
        exposure += int(quantity > 0)
    c = pd.DataFrame(curve)
    t = pd.DataFrame(trades)
    stats = account_stats(c)
    stats.update(stock=stock, method=method, trades=len(t), switches=switches, exposure_pct=exposure / (len(d) - 1 - start) * 100, mean_trade_pct=float(t.net.mean() * 100), rapid_losing_trades=int(((t.hold <= 5) & (t.net < 0)).sum()))
    return (stats, t, c)

def compute():
    """I require the custom line to compete with ordinary slower smoothing."""
    rows = []
    trades = []
    curves = []
    latency = []
    frames = {}
    lines_by = {}
    for stock in FUNDS:
        d = load_daily(stock)
        lines = averages(d)
        frames[stock] = d
        lines_by[stock] = lines
        for method in ['Dead zone', 'EMA50', 'EMA100']:
            row, t, c = simulate(d, lines, method, stock)
            rows.append(row)
            trades.append(t)
            curves.append(c)
            trough = d.close.eq(d.close.rolling(21, center=True).min())
            for i in np.flatnonzero(trough.to_numpy()):
                if d.index[i] < pd.Timestamp('2018-01-01') or i + 20 >= len(d):
                    continue
                bullish = d.close.iloc[i:i + 21].to_numpy() > lines[method].iloc[i:i + 21].to_numpy()
                where = np.flatnonzero(bullish)
                latency.append({'stock': stock, 'method': method, 'trough_date': str(d.index[i].date()), 'delay': int(where[0]) if len(where) else 21, 'censored': not len(where) > 0})
        start = d.index.get_loc(curves[-1].date.iloc[0])
        values = d.open.iloc[start:].to_numpy() / d.open.iloc[start] / (1 + FEE)
        values[-1] *= 1 - FEE
        c = pd.DataFrame({'stock': stock, 'method': 'Buy and hold', 'date': d.index[start:].astype(str), 'wealth': values})
        row = account_stats(c)
        row.update(stock=stock, method='Buy and hold', trades=1, switches=2, exposure_pct=100.0, mean_trade_pct=(values[-1] - 1) * 100, rapid_losing_trades=0)
        rows.append(row)
        curves.append(c)
    summary = pd.DataFrame(rows)
    lag = pd.DataFrame(latency)
    for i, row in summary.iterrows():
        g = lag.loc[lag.stock.eq(row.stock) & lag.method.eq(row.method)]
        summary.loc[i, 'median_delay'] = g.delay.median() if len(g) else np.nan
    case_lines = lines_by['FXY']
    score = case_lines['Dead zone'].diff().abs().lt(1e-12).rolling(30).sum().loc['2018-01-01':]
    end = score.idxmax()
    i = frames['FXY'].index.get_loc(end)
    keys = {'fee_per_side': FEE, 'case_stock': 'FXY', 'case_start': str(frames['FXY'].index[i - 29].date()), 'case_end': str(end.date()), 'case_unchanged_updates': int(score.max())}
    return {'tables': {'summary': summary, 'trades': pd.concat(trades, ignore_index=True), 'portfolio': pd.concat(curves, ignore_index=True), 'latency': lag}, 'keys': keys, 'frames': frames, 'lines': lines_by}

if __name__=='__main__':
    result=compute()
    print(result['tables']['summary'].to_string(index=False))
    print(json.dumps(result['keys'],indent=2,allow_nan=False))
