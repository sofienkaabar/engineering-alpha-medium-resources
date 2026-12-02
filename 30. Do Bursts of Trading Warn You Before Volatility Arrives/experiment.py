"""I reproduce the numerical experiment for my article."""
import io,json,zipfile
import numpy as np
import pandas as pd
import requests
from scipy.signal import lfilter
from scipy.optimize import minimize
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
FEE = 0.001
SEED = 20261126
COINS = ['BTCUSDT', 'BNBUSDT', 'AVAXUSDT']
DAYS = ['2026-11-02', '2026-11-05', '2026-11-09', '2026-11-12', '2026-11-16', '2026-11-23']

def second_data(coin, day):
    """I fetch the completed one-second bars and keep them in memory."""
    name = f'{coin}-1s-{day}.zip'
    r = requests.get(f'https://data.binance.vision/data/spot/daily/klines/{coin}/1s/{name}', timeout=120)
    r.raise_for_status()
    payload = r.content
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        raw = pd.read_csv(z.open(z.namelist()[0]), header=None)
    d = raw.iloc[:, [0, 1, 2, 3, 4, 5, 8]].apply(pd.to_numeric, errors='coerce').dropna()
    d.columns = ['time', 'open', 'high', 'low', 'close', 'volume', 'count']
    unit = 'us' if d.time.median() > 100000000000000.0 else 'ms'
    d.index = pd.to_datetime(d.pop('time'), unit=unit, utc=True)
    assert d.index.is_unique and (d.index.to_series().diff().dropna() == pd.Timedelta(seconds=1)).all()
    assert (d[['open', 'high', 'low', 'close']] > 0).all().all() and (d['count'] >= 0).all()
    return d

def memory(count):
    """I shift the exponential memory so the current second cannot predict itself."""
    decay = np.exp(-1 / 30)
    return lfilter([0, 1 - decay], [1, -decay], np.asarray(count, dtype=float))

def fit_intensity(days):
    """I fit a stable nonnegative excitation model using training days only."""
    histories = np.concatenate([memory(d['count'].to_numpy())[600:] for d in days])
    targets = np.concatenate([d['count'].to_numpy()[600:] for d in days])
    mean = targets.mean()

    def objective(par):
        mu, alpha = par
        rate = np.maximum(mu + alpha * histories, 1e-12)
        return np.mean(rate - targets * np.log(rate))
    fitted = minimize(objective, [mean * 0.2, 0.8], bounds=[(1e-08, None), (0, 0.98)], method='L-BFGS-B', options={'maxiter': 200, 'ftol': 1e-12})
    assert fitted.success, fitted.message
    return (float(fitted.x[0]), float(fitted.x[1]), float(mean))

def forward_count(h, mu, alpha):
    """I evolve expected future memory, without inserting future observed counts."""
    total = 0.0
    decay = np.exp(-1 / 30)
    for _ in range(60):
        rate = mu + alpha * h
        total += rate
        h = decay * h + (1 - decay) * rate
    return total

def minute_origins(d, coin, day, mu, alpha, mean):
    """I separate completed past inputs from the next complete minute."""
    count = d['count'].to_numpy()
    h = memory(count)
    returns = np.r_[0, np.diff(np.log(d.close.to_numpy()))]
    rows = []
    for k in range(600, len(d) - 59, 60):
        past_count = count[k - 60:k].sum()
        past_vol = np.sqrt((returns[k - 60:k] ** 2).sum())
        future_count = count[k:k + 60].sum()
        future_vol = np.sqrt((returns[k:k + 60] ** 2).sum())
        rows.append({'coin': coin, 'day': day, 'position': k, 'time': d.index[k].isoformat(), 'recent_count': float(past_count), 'intensity_count': float(forward_count(h[k], mu, alpha)), 'constant_count': mean * 60, 'future_count': float(future_count), 'recent_vol': float(past_vol), 'future_vol': float(future_vol), 'period': 'Fit' if day in DAYS[:3] else 'Diagnostic' if day == DAYS[3] else 'Test'})
    return pd.DataFrame(rows)

def poisson_deviance(y, forecast):
    """I score count forecasts, without calling a count prediction a trading profit."""
    y = np.asarray(y)
    f = np.maximum(np.asarray(forecast), 1e-08)
    ratio = np.divide(y, f, out=np.ones_like(f, dtype=float), where=y > 0)
    return float(np.mean(2 * (np.where(y > 0, y * np.log(ratio), 0) - (y - f))))

def compute():
    """I ask separately whether activity is predictable and whether it helps price forecasts."""
    predictions = []
    parameters = []
    summary = []
    daily = []
    for coin in COINS:
        days = {day: second_data(coin, day) for day in DAYS}
        mu, alpha, mean = fit_intensity([days[day] for day in DAYS[:3]])
        parameters.append({'coin': coin, 'mu': mu, 'alpha': alpha, 'training_mean_per_second': mean})
        p = pd.concat([minute_origins(days[day], coin, day, mu, alpha, mean) for day in DAYS], ignore_index=True)
        train = p.loc[p.period.eq('Fit')]
        base = np.column_stack([np.log1p(p.recent_count), np.log(np.maximum(p.recent_vol, 1e-10))])
        extra = np.column_stack([base, np.log1p(p.intensity_count)])
        y = np.log(np.maximum(train.future_vol, 1e-10))
        ix = train.index.to_numpy()
        simple = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        augmented = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        simple.fit(base[ix], y)
        augmented.fit(extra[ix], y)
        p['baseline_vol'] = np.exp(simple.predict(base))
        p['augmented_vol'] = np.exp(augmented.predict(extra))
        for period in ['Diagnostic', 'Test']:
            g = p.loc[p.period.eq(period)]
            for label, col in [('Constant', 'constant_count'), ('Recent count', 'recent_count'), ('Excitation', 'intensity_count')]:
                summary.append({'coin': coin, 'period': period, 'task': 'Count', 'model': label, 'count': len(g), 'score': poisson_deviance(g.future_count, g[col]), 'unit': 'Poisson deviance'})
            for label, col in [('Recent volatility', 'recent_vol'), ('Count and volatility', 'baseline_vol'), ('Plus intensity', 'augmented_vol')]:
                summary.append({'coin': coin, 'period': period, 'task': 'Price', 'model': label, 'count': len(g), 'score': float((g[col] - g.future_vol).abs().mean() * 10000), 'unit': 'MAE, basis points of realized volatility'})
        for day, g in p.loc[p.period.eq('Test')].groupby('day'):
            daily.append({'coin': coin, 'day': day, 'recent_deviance': poisson_deviance(g.future_count, g.recent_count), 'intensity_deviance': poisson_deviance(g.future_count, g.intensity_count), 'baseline_vol_mae_bp': float((g.baseline_vol - g.future_vol).abs().mean() * 10000), 'augmented_vol_mae_bp': float((g.augmented_vol - g.future_vol).abs().mean() * 10000)})
        predictions.append(p)
    p = pd.concat(predictions, ignore_index=True)
    test = p.loc[p.period.eq('Test')]
    keys = {'test_minutes': len(test), 'test_days': 2, 'test_coins': 3, 'baseline_vol_mae_bp': float((test.baseline_vol - test.future_vol).abs().mean() * 10000), 'augmented_vol_mae_bp': float((test.augmented_vol - test.future_vol).abs().mean() * 10000), 'case_coin': 'BTCUSDT', 'case_day': '2026-11-16', 'case_start_second': 7200}
    return {'tables': {'summary': pd.DataFrame(summary), 'predictions': p, 'parameters': pd.DataFrame(parameters), 'daily': pd.DataFrame(daily)}, 'keys': keys}

if __name__=='__main__':
    result=compute()
    print(result['tables']['summary'].to_string(index=False))
    print(json.dumps(result['keys'],indent=2,allow_nan=False))
