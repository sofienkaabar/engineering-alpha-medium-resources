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

FUNDS = ['TLT', 'GLD', 'XLE', 'HYG']


def risk_account(prices, weights, weekly=False):
    """I let my existing position absorb the opening gap before I resize it."""
    cash, shares, previous_close = 1.0, 0.0, None
    prior_week = None
    rows = []
    for i, (day, bar) in enumerate(prices.iterrows()):
        start = cash + shares * (previous_close if previous_close is not None else bar.open)
        overnight = shares * (bar.open - previous_close) if previous_close is not None else 0.0
        opening_equity = cash + shares * bar.open
        existing_open_weight = shares * bar.open / opening_equity
        week = (day.isocalendar().year, day.isocalendar().week)
        charge = 0.0
        if i == 0 or not weekly or week != prior_week:
            cash, holdings, charge = target_holdings(cash, [shares], [bar.open], [float(weights.loc[day])])
            shares = holdings[0]
        daytime = shares * (bar.close - bar.open)
        exposure = shares * bar.open / (cash + shares * bar.open)
        if i == len(prices) - 1:
            liquidation = FEE * shares * bar.close
            cash += shares * bar.close - liquidation
            shares = 0.0
            charge += liquidation
        equity = cash + shares * bar.close
        assert abs(equity - (start + overnight + daytime - charge)) < 1e-9
        rows.append(dict(date=day, equity=equity, start_equity=start, overnight_pnl=overnight,
                         daytime_pnl=daytime, fee=charge, overnight_weight=existing_open_weight,
                         daytime_weight=exposure, target=float(weights.loc[day])))
        previous_close, prior_week = bar.close, week
    return pd.DataFrame(rows).set_index('date')


def compute():
    """I compare executable volatility targets with fixed exposure and full investment."""
    rows, episodes = [], []
    for symbol in FUNDS:
        full = load_prices(symbol).loc['2008':]
        volatility = np.log(full.close).diff().rolling(20).std(ddof=1) * np.sqrt(252)
        raw_target = (0.10 / volatility).clip(upper=1).shift(1)
        development = raw_target.loc[:'2018-12-31'].dropna()
        constant = float(development.mean())
        sample = full.loc['2019':].copy()
        targets = {'daily_target': raw_target.reindex(sample.index), 'weekly_target': raw_target.reindex(sample.index),
                   'fixed_development_exposure': pd.Series(constant, index=sample.index),
                   'buy_hold': pd.Series(1.0, index=sample.index)}
        for rule, weights in targets.items():
            history = risk_account(sample, weights, weekly=rule in ['weekly_target', 'buy_hold'])
            if rule == 'buy_hold':
                # I preserve a fully invested account; re-targeting weight one creates no new order.
                assert (history.daytime_weight > 1 - 1e-12).all()
            net_daily = history.equity / history.start_equity - 1
            rows.append(dict(market=symbol, rule=rule, **account_summary(history.equity),
                             realized_annual_vol_pct=100 * net_daily.std(ddof=1) * np.sqrt(252),
                             overnight_pnl=history.overnight_pnl.sum(), daytime_pnl=history.daytime_pnl.sum(),
                             fees=history.fee.sum(), average_overnight_weight=history.overnight_weight.mean(),
                             development_fixed_weight=constant,
                             days_losing_over_one_pct=int((net_daily < -0.01).sum())))
            if rule in ['daily_target', 'weekly_target']:
                worst = history.nsmallest(3, 'overnight_pnl').reset_index()
                worst['market'], worst['rule'] = symbol, rule
                episodes.append(worst)
    return {'assumptions': {'volatility_window': 20, 'annual_target': 0.10, 'max_weight': 1,
                            'cost_each_side': FEE, 'cash_interest': 0, 'evaluation': '2019 through 2026-12-01'},
            'summary': pd.DataFrame(rows), 'overnight_episodes': pd.concat(episodes, ignore_index=True)}


if __name__ == '__main__':
    print_result(compute())
