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

from xgboost import XGBRegressor


def forecast_examples(prices):
    """I build each feature at the close and attach only the following session's range."""
    prior = prices.close.shift(1)
    daily_range = (prices.high - prices.low) / prior
    frame = pd.DataFrame({'range_now': daily_range,
                          'range_mean_5': daily_range.rolling(5).mean(),
                          'range_mean_20': daily_range.rolling(20).mean(),
                          'abs_return': np.log(prices.close / prior).abs(),
                          'volatility_20': np.log(prices.close).diff().rolling(20).std(ddof=1),
                          'return_5': prices.close.pct_change(5)}, index=prices.index)
    frame['target'] = (prices.high.shift(-1) - prices.low.shift(-1)) / prices.close
    frame['label_end'] = pd.Series(prices.index, index=prices.index).shift(-1)
    return frame.dropna()


def make_model(trees, early_stopping=False):
    """I keep my tree size and regularization fixed while validation chooses the tree count."""
    settings = dict(n_estimators=trees, max_depth=2, learning_rate=.05, min_child_weight=20,
                    reg_lambda=10, objective='reg:squarederror', eval_metric='mae',
                    tree_method='hist', n_jobs=2, random_state=7)
    if early_stopping:
        settings['early_stopping_rounds'] = 20
    return XGBRegressor(**settings)


def compute():
    """I show how an actual boosted-tree prediction is assembled, then score later forecasts."""
    examples = forecast_examples(load_prices('IBM'))
    features = [c for c in examples.columns if c not in ['target', 'label_end']]
    train = examples.loc[examples.label_end < '2019-01-01']
    valid = examples.loc[(examples.index >= '2019-01-01') & (examples.label_end < '2021-01-01')]
    test = examples.loc[examples.index >= '2021-01-01']
    selection = make_model(200, early_stopping=True)
    selection.fit(train[features], train.target, eval_set=[(train[features], train.target),
                                                        (valid[features], valid.target)], verbose=False)
    count = int(selection.best_iteration + 1)
    mature = examples.loc[examples.label_end < '2021-01-01']
    model = make_model(count)
    model.fit(mature[features], mature.target, verbose=False)
    predictions = {'xgboost': np.maximum(0, model.predict(test[features])),
                   'recent_20_range': test.range_mean_20.to_numpy(),
                   'previous_range': test.range_now.to_numpy()}
    rows = []
    for name, prediction in predictions.items():
        errors = prediction - test.target.to_numpy()
        rows.append(dict(model=name, forecasts=len(test), mae_basis_points=10000 * np.abs(errors).mean(),
                         rmse_basis_points=10000 * np.sqrt(np.square(errors).mean())))
    first = test[features].iloc[[0]]
    config = json.loads(model.get_booster().save_config())
    base = float(config['learner']['learner_model_param']['base_score'])
    stages = [{'trees': 0, 'prediction': base}]
    for k in sorted({min(x, count) for x in [1, 2, 5, 10, count]}):
        stages.append({'trees': k, 'prediction': float(model.predict(first, iteration_range=(0, k))[0])})
    curve = pd.DataFrame({'iteration': np.arange(1, len(selection.evals_result()['validation_0']['mae']) + 1),
                          'training_mae': selection.evals_result()['validation_0']['mae'],
                          'validation_mae': selection.evals_result()['validation_1']['mae']})
    return {'sample': {'market': 'IBM', 'validation': '2019-2020', 'evaluation_first': str(test.index[0].date()),
                       'evaluation_last': str(test.index[-1].date()), 'selected_tree_count': count,
                       'max_training_label_date': str(mature.label_end.max().date()),
                       'interpretation': 'I forecast a price range, not a directional trade or an earnings promise.'},
            'summary': pd.DataFrame(rows), 'first_forecast_tree_contributions': pd.DataFrame(stages),
            'first_tree': model.get_booster().get_dump(dump_format='json')[0],
            'learning_curve': curve, 'first_forecast_observation': test.head(1).reset_index(names='date')}


if __name__ == '__main__':
    print_result(compute())
