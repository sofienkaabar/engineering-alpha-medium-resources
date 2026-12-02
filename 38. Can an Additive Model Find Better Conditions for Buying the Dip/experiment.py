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

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

STOCKS = ['UNH', 'ABBV', 'MRK', 'PFE']
FEATURES = ['decline_20', 'volatility_20', 'trend_distance']


def examples():
    """I retain only predefined selloffs with an observed five-interval net-return label."""
    tables = []
    for stock in STOCKS:
        prices = load_prices(stock)
        frame = pd.DataFrame(index=prices.index)
        frame['decline_20'] = prices.close.pct_change(20)
        frame['volatility_20'] = np.log(prices.close).diff().rolling(20).std(ddof=1) * np.sqrt(252)
        frame['trend_distance'] = prices.close / prices.close.rolling(200).mean() - 1
        frame['target'] = prices.open.shift(-6) / prices.open.shift(-1) * (1 - FEE) / (1 + FEE) - 1
        frame['label_end'] = pd.Series(prices.index, index=prices.index).shift(-6)
        frame['stock'] = stock
        frame = frame.loc[(frame.decline_20 <= -0.05) & (frame.index >= '2013-01-01')].dropna()
        tables.append(frame.reset_index(names='date'))
    return pd.concat(tables, ignore_index=True).sort_values(['date', 'stock']).reset_index(drop=True)


def models():
    """I fix model complexity before looking at my later evaluation years."""
    return {'additive_spline': make_pipeline(SplineTransformer(n_knots=4, degree=2, include_bias=False),
                                             StandardScaler(), Ridge(alpha=10.0)),
            'linear': make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            'shallow_boosting': HistGradientBoostingRegressor(max_iter=50, max_leaf_nodes=7,
                                                             learning_rate=0.05, min_samples_leaf=30,
                                                             early_stopping=False, random_state=7)}


def compute():
    """I refit annually on mature labels and evaluate later selloffs without choosing their outcomes."""
    frame = examples()
    records, support, effects, fit_log = [], [], [], []
    for year in range(2019, 2027):
        cutoff = pd.Timestamp(f'{year}-01-01')
        train = frame.loc[frame.label_end < cutoff]
        test = frame.loc[(frame.date >= cutoff) & (frame.date < pd.Timestamp(f'{year + 1}-01-01'))]
        if train.empty or test.empty:
            continue
        fit_log.append(dict(year=year, training_rows=len(train), max_training_label_end=train.label_end.max(),
                            first_forecast_date=test.date.min(), forecasts=len(test)))
        current_models = models()
        baseline = float(train.target.mean())
        for name, model in current_models.items():
            model.fit(train[FEATURES], train.target)
            part = test[['date', 'stock', 'target', 'label_end']].copy()
            part['prediction'], part['model'], part['year'] = model.predict(test[FEATURES]), name, year
            records.append(part)
        part = test[['date', 'stock', 'target', 'label_end']].copy()
        part['prediction'], part['model'], part['year'] = baseline, 'training_mean', year
        records.append(part)
        if year == 2026:
            # I hold the other inputs at training medians when I display an additive feature curve.
            median = train[FEATURES].median()
            for feature in FEATURES:
                grid = np.linspace(train[feature].quantile(0.01), train[feature].quantile(0.99), 31)
                query = pd.DataFrame([median] * len(grid))
                query[feature] = grid
                curve = pd.DataFrame({'feature': feature, 'value': grid,
                                      'predicted_net_return': current_models['additive_spline'].predict(query)})
                effects.append(curve)
                support.append(dict(feature=feature, training_min=train[feature].min(),
                                    q01=train[feature].quantile(.01), median=median[feature],
                                    q99=train[feature].quantile(.99), training_max=train[feature].max()))
    forecasts = pd.concat(records, ignore_index=True)
    evaluation = forecasts.loc[forecasts.year >= 2021]
    rows = []
    for (model, stock), group in evaluation.groupby(['model', 'stock']):
        accepted = group.loc[group.prediction > 0]
        rows.append(dict(model=model, stock=stock, forecasts=len(group),
                         mae_pct=100 * (group.prediction - group.target).abs().mean(),
                         rmse_pct=100 * np.sqrt(((group.prediction - group.target) ** 2).mean()),
                         accepted=int(len(accepted)), acceptance_pct=100 * len(accepted) / len(group),
                         accepted_mean_net_pct=100 * accepted.target.mean() if len(accepted) else None,
                         all_event_mean_net_pct=100 * group.target.mean()))
    return {'assumptions': {'eligible_decline_20': -0.05, 'horizon_open_intervals': 5,
                            'cost_each_side': FEE, 'primary_evaluation': '2021 through last mature label',
                            'interpretation': 'I report overlapping conditional forecasts, not an investable account or causal feature effects.'},
            'summary': pd.DataFrame(rows), 'annual_fit_audit': pd.DataFrame(fit_log),
            'feature_support': pd.DataFrame(support), 'additive_curves': pd.concat(effects, ignore_index=True),
            'first_evaluation_examples': evaluation.head(12).reset_index(drop=True)}


if __name__ == '__main__':
    print_result(compute())
