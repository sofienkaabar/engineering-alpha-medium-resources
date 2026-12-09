"""I reproduce the numerical experiment for my article."""
import io,json,zipfile
import numpy as np
import pandas as pd
import requests
from itertools import combinations
from scipy.integrate import quad
from scipy.stats import norm
FEE = 0.001
SEED = 20261126
FUNDS = ['EWJ', 'EWZ', 'EWG', 'EWA', 'EWC', 'EWT']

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

def net_long(entry, exit):
    """I pay the purchase and sale charges before calling a return profitable."""
    return exit / entry * (1 - FEE) / (1 + FEE) - 1

def joint_normal_tail(rho):
    """I integrate the conditional normal probability deterministically."""
    rho = float(np.clip(rho, -0.999, 0.999))
    z = norm.ppf(0.1)
    return quad(lambda x: norm.pdf(x) * norm.cdf((z - rho * x) / np.sqrt(1 - rho * rho)), -np.inf, z, epsabs=1e-10)[0]

def compute():
    """I compare later joint losses with probabilities estimated from the same past window."""
    frames = {s: load_daily(s) for s in FUNDS}
    opens = pd.DataFrame({s: d.open for s, d in frames.items()}).dropna()
    returns = opens / opens.shift() * (1 - FEE) / (1 + FEE) - 1
    start = int(np.flatnonzero(opens.index >= pd.Timestamp('2021-01-01'))[0])
    rows = []
    for i in range(start, len(opens) - 2, 5):
        history = returns.iloc[i - 755:i + 1]
        threshold = history.quantile(0.1)
        scale = history.std()
        for a, b in combinations(FUNDS, 2):
            rho = history[a].corr(history[b])
            hit = (history[a] < threshold[a]) & (history[b] < threshold[b])
            empirical = (int(hit.sum()) + 20 * 0.01) / (756 + 20)
            ra = float(net_long(opens[a].iloc[i + 1], opens[a].iloc[i + 2]))
            rb = float(net_long(opens[b].iloc[i + 1], opens[b].iloc[i + 2]))
            rows.append({'pair': a + '/' + b, 'a': a, 'b': b, 'date': str(opens.index[i].date()), 'entry_date': str(opens.index[i + 1].date()), 'exit_date': str(opens.index[i + 2].date()), 'correlation': float(rho), 'gaussian': float(joint_normal_tail(rho)), 'empirical': float(empirical), 'joint_loss': int(ra < threshold[a] and rb < threshold[b]), 'net_a': ra, 'net_b': rb, 'threshold_a': float(threshold[a]), 'threshold_b': float(threshold[b]), 'z_a': float((ra - threshold[a]) / scale[a]), 'z_b': float((rb - threshold[b]) / scale[b]), 'pair_net': (ra + rb) / 2})
    predictions = pd.DataFrame(rows)
    summary = []
    for pair in list(predictions.pair.unique()) + ['Pooled']:
        g = predictions if pair == 'Pooled' else predictions.loc[predictions.pair.eq(pair)]
        for model in ['gaussian', 'empirical']:
            summary.append({'pair': pair, 'model': model, 'count': len(g), 'joint_events': int(g.joint_loss.sum()), 'event_pct': float(g.joint_loss.mean() * 100), 'forecast_pct': float(g[model].mean() * 100), 'brier': float(((g[model] - g.joint_loss) ** 2).mean()), 'mean_correlation': float(g.correlation.mean()), 'mean_pair_net_pct': float(g.pair_net.mean() * 100), 'worst_pair_net_pct': float(g.pair_net.min() * 100)})
    calibration = []
    for model in ['gaussian', 'empirical']:
        p = predictions.copy()
        p['bin'] = pd.qcut(p[model], 5, labels=False, duplicates='drop')
        for group, g in p.groupby('bin'):
            calibration.append({'model': model, 'bin': int(group), 'count': len(g), 'forecast_pct': float(g[model].mean() * 100), 'actual_pct': float(g.joint_loss.mean() * 100), 'joint_events': int(g.joint_loss.sum())})
    selection = []
    for date, g in predictions.groupby('date'):
        for label, column in [('Lowest correlation', 'correlation'), ('Lowest empirical tail', 'empirical')]:
            row = g.sort_values([column, 'pair']).iloc[0]
            selection.append({'date': date, 'selector': label, 'pair': row.pair, 'joint_loss': int(row.joint_loss), 'pair_net': float(row.pair_net)})
    choices = pd.DataFrame(selection)
    first = predictions.loc[predictions.date.eq(predictions.date.min())].sort_values('correlation')
    cases = [first.iloc[j].pair for j in [0, len(first) // 2, -1]]
    keys = {'forecasts': len(predictions), 'distinct_decisions': int(predictions.date.nunique()), 'pairs': 15, 'joint_events': int(predictions.joint_loss.sum()), 'first_signal': predictions.date.min(), 'last_signal': predictions.date.max(), 'gaussian_brier': float(((predictions.gaussian - predictions.joint_loss) ** 2).mean()), 'empirical_brier': float(((predictions.empirical - predictions.joint_loss) ** 2).mean()), 'actual_joint_pct': float(predictions.joint_loss.mean() * 100), 'gaussian_forecast_pct': float(predictions.gaussian.mean() * 100), 'empirical_forecast_pct': float(predictions.empirical.mean() * 100), 'lowest_correlation_joint_pct': float(choices.loc[choices.selector.eq('Lowest correlation'), 'joint_loss'].mean() * 100), 'lowest_tail_joint_pct': float(choices.loc[choices.selector.eq('Lowest empirical tail'), 'joint_loss'].mean() * 100), 'lowest_correlation_events': int(choices.loc[choices.selector.eq('Lowest correlation'), 'joint_loss'].sum()), 'lowest_tail_events': int(choices.loc[choices.selector.eq('Lowest empirical tail'), 'joint_loss'].sum()), 'independence_brier': float(((0.01 - predictions.joint_loss) ** 2).mean()), 'case_pairs': cases, 'fee_per_side': FEE}
    return {'tables': {'summary': pd.DataFrame(summary), 'predictions': predictions, 'calibration': pd.DataFrame(calibration), 'choices': choices}, 'keys': keys}

if __name__=='__main__':
    result=compute()
    print(result['tables']['summary'].to_string(index=False))
    print(json.dumps(result['keys'],indent=2,allow_nan=False))
