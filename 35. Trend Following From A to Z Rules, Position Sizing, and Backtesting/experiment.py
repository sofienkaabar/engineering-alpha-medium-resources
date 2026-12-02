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

STOCKS = ['KO', 'CAT', 'JPM', 'NEM']


def portfolio(opens, signals, weekly=True):
    """I trade only at observed openings using signals completed earlier."""
    cash, shares = 1.0, np.zeros(len(opens.columns))
    records = []
    prior_week = None
    for i, (day, prices) in enumerate(opens.iterrows()):
        this_week = (day.isocalendar().year, day.isocalendar().week)
        charge = 0.0
        before = cash + float(shares @ prices.to_numpy())
        if i < len(opens) - 1 and (i == 0 or (weekly and this_week != prior_week)):
            cash, shares, charge = target_holdings(cash, shares, prices, signals.loc[day])
        if i == len(opens) - 1:
            liquidation = FEE * float(shares @ prices.to_numpy())
            cash += float(shares @ prices.to_numpy()) - liquidation
            charge += liquidation
            shares[:] = 0
        after = cash + float(shares @ prices.to_numpy())
        row = dict(date=day, equity=after, equity_before=before, charge=charge, cash=cash)
        row.update({s: float(h * p) for s, h, p in zip(opens.columns, shares, prices)})
        records.append(row)
        prior_week = this_week
    return pd.DataFrame(records).set_index('date')


def compute():
    """I connect a fixed trend rule to a weekly, fully funded four-stock account."""
    data = {s: load_prices(s) for s in STOCKS}
    closes = pd.concat({s: x.close for s, x in data.items()}, axis=1).dropna()
    opens = pd.concat({s: x.open for s, x in data.items()}, axis=1).reindex(closes.index)
    fast = closes.rolling(50).mean()
    slow = closes.rolling(200).mean()
    valid = slow.notna().all(axis=1)
    crossover = ((fast > slow) & slow.notna()).astype(float).shift(1) / len(STOCKS)
    price_rule = ((closes > slow) & slow.notna()).astype(float).shift(1) / len(STOCKS)
    selected = valid & (closes.index >= '2019-01-01')
    opens = opens.loc[selected]
    histories = {'crossover_50_200': portfolio(opens, crossover.loc[selected]),
                 'price_above_200': portfolio(opens, price_rule.loc[selected]),
                 'equal_weight_buy_hold': portfolio(opens, pd.DataFrame(0.25, index=opens.index, columns=STOCKS), weekly=False)}
    summary = []
    for name, history in histories.items():
        row = dict(rule=name, **account_summary(history.equity))
        row.update(total_fees_on_initial_cash=history.charge.sum(), average_cash_fraction=(history.cash / history.equity).mean())
        summary.append(row)
    return {'sample': {'first_open': str(opens.index[0].date()), 'last_open': str(opens.index[-1].date()), 'markets': STOCKS,
                       'cost_each_side': FEE, 'cash_interest': 0, 'valuation': 'observed opening prices; drawdown is measured at those marks',
                       'rebalance': 'first available opening each ISO week'},
            'summary': pd.DataFrame(summary),
            'latest_allocation': histories['crossover_50_200'].tail(8).reset_index()}


if __name__ == '__main__':
    print_result(compute())
