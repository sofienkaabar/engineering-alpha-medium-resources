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
END = '2026-12-02'

def print_result(result):
    """I print my results without exporting article text, charts or data files."""
    for name, value in result.items():
        print('\n' + name)
        if isinstance(value, (pd.Series, pd.DataFrame)):
            print(value.to_string(index=isinstance(value, pd.Series)))
        else:
            print(json.dumps(value, indent=2, allow_nan=False, default=str))

from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COINS = ['ETHUSDT', 'ADAUSDT', 'LINKUSDT']
DAYS = ['2026-11-02', '2026-11-09', '2026-11-16', '2026-11-23', '2026-11-26', '2026-11-30']
FEATURES = ['return', 'realized_vol', 'absolute_returns', 'range', 'log_records',
            'log_notional', 'elapsed_minutes', 'staleness_minutes']


def load_trades(coin, day):
    """I read actual aggregate trade records without treating them as order-book snapshots."""
    name = f'{coin}-aggTrades-{day}.zip'
    directory = os.environ.get('EA_DATA_DIR')
    path = Path(directory) / name if directory else None
    if path and path.exists():
        payload = path.read_bytes()
    else:
        response = requests.get(f'https://data.binance.vision/data/spot/daily/aggTrades/{coin}/{name}', timeout=180)
        response.raise_for_status()
        payload = response.content
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        with archive.open(archive.namelist()[0]) as handle:
            frame = pd.read_csv(handle, header=None, usecols=[1, 2, 5], names=['price', 'quantity', 'timestamp'],
                                dtype={'price': float, 'quantity': float, 'timestamp': 'int64'})
    unit = 'us' if frame.timestamp.iloc[0] > 100_000_000_000_000 else 'ms'
    frame.index = pd.to_datetime(frame.pop('timestamp'), unit=unit, utc=True)
    if not frame.index.is_monotonic_increasing or (frame[['price', 'quantity']] <= 0).any().any():
        raise ValueError('I need ordered positive trade records.')
    start = pd.Timestamp(day, tz='UTC')
    if not ((frame.index >= start) & (frame.index < start + pd.Timedelta(days=1))).all():
        raise ValueError('I found a record outside my declared UTC day.')
    frame['notional'] = frame.price * frame.quantity
    return frame


def dollar_bars(trades, threshold):
    """I close a bar on the actual threshold-crossing trade and retain its overshoot."""
    prices = trades.price.to_numpy()
    prefix = np.r_[0.0, trades.notional.to_numpy().cumsum()]
    times = trades.index
    start, records = 0, []
    while start < len(trades):
        end_plus_one = int(np.searchsorted(prefix, prefix[start] + threshold, side='left'))
        if end_plus_one > len(trades):
            break
        end = end_plus_one - 1
        section = prices[start:end_plus_one]
        records.append(dict(start=times[start], end=times[end], open=section[0], close=section[-1],
                            high=section.max(), low=section.min(), notional=prefix[end_plus_one] - prefix[start],
                            records=end_plus_one - start))
        start = end_plus_one
    return pd.DataFrame(records).set_index('end')


def time_bars(trades):
    """I make minute bars available only at their completed right-hand boundary."""
    group = trades.resample('1min', label='right', closed='left')
    bars = group.price.ohlc()
    bars['notional'] = group.notional.sum()
    bars['records'] = group.price.count()
    bars['start'] = bars.index - pd.Timedelta(minutes=1)
    return bars.dropna()


def representations(bars, origins, fixed_bars=False):
    """I compare ten completed bars and a separate common twenty-minute window."""
    ends = bars.index.asi8
    starts = pd.DatetimeIndex(bars.start).asi8
    opens, closes = bars.open.to_numpy(), bars.close.to_numpy()
    highs, lows = bars.high.to_numpy(), bars.low.to_numpy()
    notionals, counts = bars.notional.to_numpy(), bars.records.to_numpy()
    rows = []
    for origin in origins:
        right = int(np.searchsorted(ends, origin.value, side='right'))
        left = max(0, right - 10) if fixed_bars else int(np.searchsorted(starts, origin.value - pd.Timedelta(minutes=20).value, side='left'))
        if right <= left or (fixed_bars and right - left < 10):
            rows.append([np.nan] * len(FEATURES))
            continue
        returns = np.diff(np.log(np.r_[opens[left], closes[left:right]]))
        rows.append([returns.sum(), np.sqrt(np.square(returns).sum()), np.abs(returns).sum(),
                     np.log(highs[left:right].max() / lows[left:right].min()), np.log1p(counts[left:right].sum()),
                     np.log1p(notionals[left:right].sum()), (ends[right - 1] - starts[left]) / 60e9,
                     (origin.value - ends[right - 1]) / 60e9])
    return pd.DataFrame(rows, index=origins, columns=FEATURES)


def day_examples(trades, day, threshold):
    """I forecast the next five wall-clock minutes on a shared minute decision grid."""
    start = pd.Timestamp(day, tz='UTC')
    seconds = pd.date_range(start, periods=86400, freq='s')
    last = trades.price.resample('1s').last().reindex(seconds).ffill()
    second_returns = np.log(last).diff()
    minute_rv = second_returns.pow(2).resample('1min', label='right', closed='left').sum(min_count=1)
    target = np.sqrt(sum(minute_rv.shift(-j) for j in range(1, 6)))
    baseline = np.sqrt(minute_rv.rolling(20).sum() * 5 / 20)
    origins = pd.date_range(start + pd.Timedelta(minutes=20), start + pd.Timedelta(hours=23, minutes=55), freq='min')
    dollar = dollar_bars(trades, threshold)
    minute = time_bars(trades)
    parts = {}
    for name, bars, fixed in [('time_10_bars', minute, True), ('dollar_10_bars', dollar, True),
                              ('time_20_minutes', minute, False), ('dollar_20_minutes', dollar, False)]:
        parts[name] = representations(bars, origins, fixed_bars=fixed).add_prefix(name + '__')
    data = pd.concat(parts.values(), axis=1)
    data['target'], data['baseline'], data['day'] = target.reindex(origins), baseline.reindex(origins), day
    diagnostics = dict(day=day, threshold=threshold, bars=len(dollar),
                       median_duration_seconds=float(np.median((dollar.index - pd.DatetimeIndex(dollar.start)).total_seconds())),
                       median_overshoot_pct=float(100 * (dollar.notional / threshold - 1).median()),
                       raw_records=len(trades))
    return data.dropna(), diagnostics


def compute():
    """I freeze thresholds on the first day, fit on three earlier days and test two later days."""
    scores, diagnostics = [], []
    for coin in COINS:
        first = load_trades(coin, DAYS[0])
        threshold = float(first.notional.sum() / 1440)
        del first
        days = []
        for day in DAYS[1:]:
            trades = load_trades(coin, day)
            frame, info = day_examples(trades, day, threshold)
            info['market'] = coin
            diagnostics.append(info)
            days.append(frame)
            del trades
        data = pd.concat(days)
        train = data.loc[data.day.isin(DAYS[1:4])]
        test = data.loc[data.day.isin(DAYS[4:])]
        target = np.log(np.maximum(train.target, 1e-10))
        predictions = {'recent_realized_volatility': test.baseline.to_numpy()}
        for representation in ['time_10_bars', 'dollar_10_bars', 'time_20_minutes', 'dollar_20_minutes']:
            columns = [representation + '__' + f for f in FEATURES]
            model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            model.fit(train[columns], target)
            predictions[representation] = np.exp(model.predict(test[columns]))
        for name, prediction in predictions.items():
            for day in DAYS[4:]:
                mask = test.day.to_numpy() == day
                errors = prediction[mask] - test.target.to_numpy()[mask]
                scores.append(dict(market=coin, day=day, representation=name, forecasts=int(mask.sum()),
                                   mae_basis_points=10000 * np.abs(errors).mean(),
                                   rmse_basis_points=10000 * np.sqrt(np.square(errors).mean())))
    return {'assumptions': {'threshold_day': DAYS[0], 'training_days': DAYS[1:4], 'test_days': DAYS[4:],
                            'notional_units': 'USDT quote units; I do not convert the stablecoin price to fiat dollars.',
                            'forecast_minutes': 5, 'decision_grid': 'one minute',
                            'window_control': 'I include only complete bars starting inside the common trailing 20 minutes; elapsed coverage and staleness remain model inputs.',
                            'boundary': 'I reset bars each UTC day and discard an unfinished last dollar bar.',
                            'interpretation': 'I compare forecast errors. I claim no trading profit, order-book reconstruction or executable fill.'},
            'summary': pd.DataFrame(scores), 'bar_diagnostics': pd.DataFrame(diagnostics)}


if __name__ == '__main__':
    print_result(compute())
