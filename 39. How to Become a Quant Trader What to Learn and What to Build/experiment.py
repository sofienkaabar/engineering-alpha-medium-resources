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
            print(value.to_string(index=isinstance(value, pd.Series)))
        else:
            print(json.dumps(value, indent=2, allow_nan=False, default=str))

def starter_account(prices, invest):
    """I turn yesterday's eligible decision into today's funded opening order."""
    cash, shares = 1.0, 0.0
    records = []
    for i, (day, bar) in enumerate(prices.iterrows()):
        fee = 0.0
        if i < len(prices) - 1:
            cash, holdings, fee = target_holdings(cash, [shares], [bar.open], [float(invest.loc[day])])
            shares = holdings[0]
        else:
            fee = FEE * shares * bar.open
            cash += shares * bar.open - fee
            shares = 0.0
        records.append(dict(date=day, equity=cash + shares * bar.open, fees=fee,
                            invested=float(shares > 0)))
    return pd.DataFrame(records).set_index('date')


def compute():
    """I demonstrate a small finished research project alongside my learning guide."""
    full = load_prices('CSCO')
    mean = full.close.rolling(100).mean()
    invest = (full.close > mean).astype(float).shift(1)
    sample = full.loc['2019':]
    histories = {'price_above_100': starter_account(sample, invest.loc[sample.index]),
                 'buy_hold': starter_account(sample, pd.Series(1.0, index=sample.index))}
    rows = [dict(rule=name, **account_summary(x.equity), total_fees=x.fees.sum(),
                 invested_fraction=x.invested.mean()) for name, x in histories.items()]
    return {'project': {'market': 'CSCO', 'first_open': str(sample.index[0].date()),
                         'last_open': str(sample.index[-1].date()), 'cost_each_side': FEE,
                         'valuation': 'opening marks, including initial cash and final liquidation costs',
                         'purpose': 'I practice data inspection, a causal rule, cash accounting and comparison. I make no career or earnings promise.'},
            'data_inspection': pd.DataFrame([{'observations': len(full), 'duplicate_dates': int(full.index.duplicated().sum()),
                                              'missing_ohlc': int(full[['open', 'high', 'low', 'close']].isna().sum().sum())}]),
            'summary': pd.DataFrame(rows)}


if __name__ == '__main__':
    print_result(compute())
