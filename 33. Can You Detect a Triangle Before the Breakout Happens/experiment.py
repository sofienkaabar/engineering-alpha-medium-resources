"""I reproduce the numerical experiment for my article."""
import io,json,zipfile
import numpy as np
import pandas as pd
import requests
FEE = 0.001
SEED = 20261126
STOCKS = ['ABNB', 'UBER', 'SHOP']

def net_long(entry, exit):
    """I pay the purchase and sale charges before calling a return profitable."""
    return exit / entry * (1 - FEE) / (1 + FEE) - 1

def atr(d, length=14):
    """I measure the full session range relative to the preceding close."""
    span = pd.concat([d.high - d.low, (d.high - d.close.shift()).abs(), (d.low - d.close.shift()).abs()], axis=1).max(axis=1)
    return span.rolling(length).mean()

def load_hourly(stock):
    """I fetch the observed regular-session hourly bars for my fixed period."""
    r = requests.get(f'https://query1.finance.yahoo.com/v8/finance/chart/{stock}', params={'period1': 1732665600, 'period2': 1795651200, 'interval': '1h', 'events': 'div,splits', 'includePrePost': 'false'}, headers={'User-Agent': 'Mozilla/5.0'}, timeout=90)
    r.raise_for_status()
    raw = r.json()['chart']['result'][0]
    index = pd.to_datetime(raw['timestamp'], unit='s', utc=True).tz_convert('America/New_York')
    d = pd.DataFrame(raw['indicators']['quote'][0], index=index)
    d = d.loc[d.index.date <= pd.Timestamp('2026-11-25').date()].between_time('09:30', '15:30').dropna(subset=['open', 'high', 'low', 'close'])
    assert d.index.is_unique and d.index.is_monotonic_increasing
    assert (d[['open', 'high', 'low', 'close']] > 0).all().all()
    return d

def new_geometry(d, pivots, i, vol):
    """I accept the available contracting pivots, then freeze the two lines."""
    if len(pivots) < 4 or not np.isfinite(vol) or vol <= 0:
        return None
    p = pivots[-4:]
    positions = [v['position'] for v in p]
    if len({v['kind'] for v in p}) != 2 or any((p[j]['kind'] == p[j - 1]['kind'] for j in range(1, 4))):
        return None
    if i - min(positions) > 40 or max(positions) - min(positions) < 6 or min(np.diff(positions)) < 2:
        return None
    highs = [v for v in p if v['kind'] == 'H']
    lows = [v for v in p if v['kind'] == 'L']
    if highs[0]['price'] - highs[1]['price'] < 0.15 * vol or lows[1]['price'] - lows[0]['price'] < 0.15 * vol:
        return None
    su = (highs[1]['price'] - highs[0]['price']) / (highs[1]['position'] - highs[0]['position'])
    sl = (lows[1]['price'] - lows[0]['price']) / (lows[1]['position'] - lows[0]['position'])
    bu = highs[0]['price'] - su * highs[0]['position']
    bl = lows[0]['price'] - sl * lows[0]['position']
    apex = (bl - bu) / (su - sl)
    upper = bu + su * i
    lower = bl + sl * i
    if not (2 <= apex - i <= 40 and upper - lower >= 0.2 * vol and (lower <= d.close.iloc[i] <= upper)):
        return None
    out = {'upper_slope': float(su), 'lower_slope': float(sl), 'upper_intercept': float(bu), 'lower_intercept': float(bl), 'apex': float(apex), 'width_atr': float((upper - lower) / vol), 'atr_pct': float(vol / d.close.iloc[i] * 100), 'expiry_position': int(min(i + 12, np.floor(apex) - 1))}
    for j, v in enumerate(p):
        out[f'pivot_{j}_position'] = v['position']
        out[f'pivot_{j}_kind'] = v['kind']
        out[f'pivot_{j}_price'] = v['price']
        out[f'pivot_{j}_known_position'] = v['position'] + 2
    return out

def detect(d, stock):
    """I delay each pivot's availability and never revise an active formation."""
    volatility = atr(d)
    pivots = []
    used = set()
    active = None
    rows = []
    for i in range(4, len(d)):
        j = i - 2
        span = d.iloc[j - 2:j + 3]
        is_high = d.high.iloc[j] == span.high.max() and (span.high == span.high.max()).sum() == 1
        is_low = d.low.iloc[j] == span.low.min() and (span.low == span.low.min()).sum() == 1
        if is_high != is_low:
            pivot = {'position': j, 'kind': 'H' if is_high else 'L', 'price': float(d.high.iloc[j] if is_high else d.low.iloc[j])}
            if pivots and pivots[-1]['kind'] == pivot['kind']:
                old = pivots[-1]
                if pivot['kind'] == 'H' and pivot['price'] > old['price'] or (pivot['kind'] == 'L' and pivot['price'] < old['price']):
                    pivots[-1] = pivot
            else:
                pivots.append(pivot)
        if active is not None:
            upper = active['upper_intercept'] + active['upper_slope'] * i
            lower = active['lower_intercept'] + active['lower_slope'] * i
            status = None
            if d.close.iloc[i] > upper:
                status = 'Upward break'
            elif d.close.iloc[i] < lower:
                status = 'Downward break'
            elif i >= active['expiry_position']:
                status = 'Expired'
            if status:
                row = {**active, 'status': status, 'resolution_position': i, 'resolution_date': d.index[i].isoformat(), 'net': np.nan}
                if status == 'Upward break' and i + 7 < len(d):
                    row.update(entry_position=i + 1, exit_position=i + 7, entry_date=d.index[i + 1].isoformat(), exit_date=d.index[i + 7].isoformat(), net=float(net_long(d.open.iloc[i + 1], d.open.iloc[i + 7])))
                elif status == 'Upward break':
                    row['status'] = 'Unmatured'
                rows.append(row)
                active = None
        if active is None:
            geometry = new_geometry(d, pivots, i, float(volatility.iloc[i]))
            identity = tuple(((p['kind'], p['position']) for p in pivots[-4:]))
            if geometry is not None and identity not in used:
                used.add(identity)
                active = {**geometry, 'stock': stock, 'setup_position': i, 'setup_date': d.index[i].isoformat()}
    if active is not None:
        rows.append({**active, 'status': 'Unmatured', 'resolution_position': len(d) - 1, 'resolution_date': d.index[-1].isoformat(), 'net': np.nan})
    return pd.DataFrame(rows)

def box_events(d, stock):
    """I freeze a simple earlier range for a conditional breakout control."""
    volatility = atr(d)
    rows = []
    for i in range(40, len(d) - 20, 12):
        if d.index[i] < pd.Timestamp('2026-01-01', tz='America/New_York'):
            continue
        upper = d.high.iloc[i - 19:i + 1].max()
        lower = d.low.iloc[i - 19:i + 1].min()
        vol = volatility.iloc[i]
        for j in range(i + 1, i + 13):
            if d.close.iloc[j] < lower:
                break
            if d.close.iloc[j] > upper:
                rows.append({'stock': stock, 'setup_position': i, 'setup_date': d.index[i].isoformat(), 'break_position': j, 'width_atr': float((upper - lower) / vol), 'atr_pct': float(vol / d.close.iloc[i] * 100), 'net': float(net_long(d.open.iloc[j + 1], d.open.iloc[j + 7]))})
                break
    return pd.DataFrame(rows)

def compute():
    """I retain failed and expired patterns before comparing completed upward breaks."""
    frames = {s: load_hourly(s) for s in STOCKS}
    setups = pd.concat([detect(d, s) for s, d in frames.items()], ignore_index=True)
    boxes = pd.concat([box_events(d, s) for s, d in frames.items()], ignore_index=True)
    test = setups.loc[setups.setup_date.ge('2026-01-01')].copy()
    rows = []
    matched = []
    used = set()
    for stock in STOCKS + ['Pooled']:
        g = test if stock == 'Pooled' else test.loc[test.stock.eq(stock)]
        complete = g.loc[~g.status.eq('Unmatured')]
        up = complete.loc[complete.status.eq('Upward break')]
        rows.append({'stock': stock, 'setups': len(g), 'complete': len(complete), 'upward': int(complete.status.eq('Upward break').sum()), 'downward': int(complete.status.eq('Downward break').sum()), 'expired': int(complete.status.eq('Expired').sum()), 'unmatured': int(g.status.eq('Unmatured').sum()), 'mean_net_pct': float(up.net.mean() * 100) if len(up) else 0.0, 'median_net_pct': float(up.net.median() * 100) if len(up) else 0.0, 'win_pct': float(up.net.gt(0).mean() * 100) if len(up) else 0.0})
    for row in test.loc[test.status.eq('Upward break')].sort_values(['stock', 'setup_date']).itertuples():
        g = boxes.loc[boxes.stock.eq(row.stock) & ~boxes.index.isin(used)].copy()
        g = g.loc[(g.width_atr / row.width_atr).between(0.5, 2) & (g.atr_pct / row.atr_pct).between(0.5, 2) & g.setup_position.sub(row.setup_position).abs().ge(24)]
        if g.empty:
            continue
        distance = np.log(g.width_atr / row.width_atr) ** 2 + np.log(g.atr_pct / row.atr_pct) ** 2
        index = distance.idxmin()
        b = g.loc[index]
        used.add(index)
        matched.append({'stock': row.stock, 'triangle_date': row.setup_date, 'box_date': b.setup_date, 'triangle_position': row.setup_position, 'box_position': int(b.setup_position), 'triangle_width': row.width_atr, 'box_width': b.width_atr, 'triangle_vol': row.atr_pct, 'box_vol': b.atr_pct, 'triangle_net': row.net, 'box_net': float(b.net), 'difference_pp': float((row.net - b.net) * 100)})
    pairs = pd.DataFrame(matched)
    up = test.loc[test.status.eq('Upward break')].sort_values(['setup_date', 'stock'])
    case = up.iloc[0] if len(up) else test.iloc[0]
    keys = {'test_setups': len(test), 'upward_breaks': len(up), 'matched_pairs': len(pairs), 'matched_difference_pp': float(pairs.difference_pp.mean()) if len(pairs) else 0.0, 'case_stock': case.stock, 'case_setup': case.setup_date, 'first_input': min((d.index.min().isoformat() for d in frames.values())), 'last_input': max((d.index.max().isoformat() for d in frames.values())), 'fee_per_side': FEE}
    return {'tables': {'summary': pd.DataFrame(rows), 'setups': setups, 'box_events': boxes, 'matched': pairs}, 'keys': keys, 'frames': frames}

if __name__=='__main__':
    result=compute()
    print(result['tables']['summary'].to_string(index=False))
    print(json.dumps(result['keys'],indent=2,allow_nan=False))
