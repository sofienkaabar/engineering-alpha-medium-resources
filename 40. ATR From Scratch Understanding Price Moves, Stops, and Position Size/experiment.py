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

def print_result(result):
    """I print my results without exporting article text, charts or data files."""
    for name, value in result.items():
        print('\n' + name)
        if isinstance(value, (pd.Series, pd.DataFrame)):
            print(value.to_string(index=isinstance(value, pd.Series)))
        else:
            print(json.dumps(value, indent=2, allow_nan=False, default=str))

def true_range_atr(prices, length=14):
    """I seed Wilder's ATR with a simple mean, then update it recursively."""
    previous_close = prices.close.shift(1)
    true_range = pd.concat([prices.high - prices.low, (prices.high - previous_close).abs(),
                            (prices.low - previous_close).abs()], axis=1).max(axis=1)
    values = np.full(len(prices), np.nan)
    if len(values) >= length:
        values[length - 1] = true_range.iloc[:length].mean()
        for i in range(length, len(values)):
            values[i] = (values[i - 1] * (length - 1) + true_range.iloc[i]) / length
    return pd.DataFrame({'true_range': true_range, 'atr': values}, index=prices.index)


def stop_replay(prices, signal_date, risk_cash=100.0, account_cash=10000.0):
    """I size one long stock trade with entry costs and an adverse stop-fill assumption."""
    atr = true_range_atr(prices).atr
    signal_i = prices.index.get_indexer([pd.Timestamp(signal_date)])[0]
    entry_i = signal_i + 1
    if signal_i < 0 or entry_i + 20 >= len(prices):
        raise ValueError('I need the signal and its complete following holding window.')
    entry = float(prices.open.iloc[entry_i])
    distance = 2 * float(atr.iloc[signal_i])
    stop = entry - distance
    if stop <= 0:
        raise ValueError('I need a positive stop price for this long-stock illustration.')
    # I budget for both commissions and 0.05% adverse stop slippage; a future gap can exceed the budget.
    slipped_stop = stop * (1 - 0.0005)
    planned_loss_per_share = entry * (1 + FEE) - slipped_stop * (1 - FEE)
    units = int(min(risk_cash // planned_loss_per_share, account_cash // (entry * (1 + FEE))))
    exit_i, exit_price, reason = entry_i + 20, float(prices.open.iloc[entry_i + 20]), 'fixed_horizon_open'
    for i in range(entry_i, entry_i + 20):
        bar = prices.iloc[i]
        if bar.open <= stop:
            exit_i, exit_price, reason = i, float(bar.open) * (1 - 0.0005), 'gap_below_stop'
            break
        if bar.low <= stop:
            exit_i, exit_price, reason = i, slipped_stop, 'stop_with_adverse_slippage'
            break
    pnl = units * (exit_price * (1 - FEE) - entry * (1 + FEE))
    return dict(signal_date=prices.index[signal_i], entry_date=prices.index[entry_i], entry=entry,
                atr_known_before_entry=float(atr.iloc[signal_i]), initial_stop=stop, shares=units,
                budgeted_loss=risk_cash, planned_loss=units * planned_loss_per_share,
                exit_date=prices.index[exit_i], exit_price=exit_price, exit_reason=reason, net_pnl=pnl)


def compute():
    """I connect true range, relative volatility and one explicit risk-budget example."""
    rows, last_candles = [], []
    for symbol in ['F', 'COST', '7203.T']:
        # I use raw quote units here; I avoid interpreting back-adjusted dollar prices as historical order prices.
        prices = load_prices(symbol, adjusted=False).loc['2024':]
        values = true_range_atr(prices)
        sample = prices.loc['2026-11-02':].join(values)
        rows.append(dict(market=symbol, last_date=sample.index[-1], last_close=sample.close.iloc[-1],
                         last_atr=sample.atr.iloc[-1], last_atr_pct=100 * sample.atr.iloc[-1] / sample.close.iloc[-1],
                         median_atr_pct=100 * (sample.atr / sample.close).median()))
        candles = sample.tail(3).reset_index(names='date')
        candles['market'] = symbol
        last_candles.append(candles)
    stock = load_prices('F', adjusted=False).loc['2024':]
    signal_date = stock.loc['2026-01-02':].index[0]
    trade = stop_replay(stock, signal_date)
    return {'assumptions': {'atr_length': 14, 'stop_multiple': 2, 'cost_each_side': FEE,
                            'stop_slippage_fraction': 0.0005, 'cash_budget': 10000, 'planned_risk': 100,
                            'quote_units': 'I compare US dollar and Japanese yen stock quotes through ATR divided by price; I replay only the US stock trade.',
                            'trade_use': 'I show one date-selected illustration, not evidence of a profitable stop rule.'},
            'relative_volatility': pd.DataFrame(rows), 'true_range_examples': pd.concat(last_candles, ignore_index=True),
            'risk_example': pd.DataFrame([trade])}


if __name__ == '__main__':
    print_result(compute())
