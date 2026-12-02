"""I reproduce the numerical experiment for my article."""
import io,json,zipfile
import numpy as np
import pandas as pd
import requests
import os
from pathlib import Path
os.environ['USE_TF']='0'
os.environ['HF_HOME']=str(Path(__file__).resolve().parent/'.model_cache')
import torch
from chronos import BaseChronosPipeline
FEE = 0.001
SEED = 20261126
STOCKS = ['AMD', 'MU', 'TSM', 'ASML']
MODEL_REV = 'f6ff2d2ba9168d498c015bc8dd07e3b395b31b3f'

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

def pipeline():
    """I use the fixed historical checkpoint, cached locally by the model library."""
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    return BaseChronosPipeline.from_pretrained('amazon/chronos-bolt-tiny', revision=MODEL_REV, device_map='cpu', torch_dtype=torch.float32)

def pinball(y, q, level):
    """I score the cost of under- and over-predicting a specified quantile."""
    error = np.asarray(y) - np.asarray(q)
    return float(np.mean(np.maximum(level * error, (level - 1) * error)))

def compute():
    """I forecast tomorrow's range from completed past ranges only."""
    pipe = pipeline()
    rows = []
    crossings = 0
    negative = 0
    for stock in STOCKS:
        d = load_daily(stock).loc['2015-01-01':]
        y = ((d.high - d.low) / d.close.shift() * 100).dropna()
        origins = [i for i in range(511, len(y) - 1) if y.index[i + 1] >= pd.Timestamp('2025-01-01')]
        for start in range(0, len(origins), 32):
            indices = origins[start:start + 32]
            batch = torch.tensor(np.array([y.iloc[i - 511:i + 1].to_numpy() for i in indices]), dtype=torch.float32)
            with torch.inference_mode():
                quantiles, _ = pipe.predict_quantiles(batch, prediction_length=1, quantile_levels=[0.1, 0.5, 0.9])
            raw = quantiles[:, 0, :].numpy()
            crossings += int((np.diff(raw, axis=1) < 0).any(axis=1).sum())
            negative += int((raw < 0).sum())
            values = np.maximum.accumulate(np.maximum(raw, 0), axis=1)
            for i, q in zip(indices, values):
                hist = y.iloc[i - 251:i + 1]
                historic = np.quantile(hist, [0.1, 0.5, 0.9])
                mean20 = y.iloc[i - 19:i + 1].mean()
                rows.append({'stock': stock, 'date': str(y.index[i].date()), 'target_date': str(y.index[i + 1].date()), 'actual': float(y.iloc[i + 1]), 'previous': float(y.iloc[i]), 'mean20': float(mean20), 'q10': float(q[0]), 'chronos': float(q[1]), 'q90': float(q[2]), 'hist10': float(historic[0]), 'hist50': float(historic[1]), 'hist90': float(historic[2]), 'regime': 'Wider recent range' if mean20 > hist.median() else 'Narrower recent range'})
    p = pd.DataFrame(rows)
    summary = []
    for stock in STOCKS + ['Pooled']:
        for regime in ['All', 'Wider recent range', 'Narrower recent range']:
            g = p if stock == 'Pooled' else p.loc[p.stock.eq(stock)]
            if regime != 'All':
                g = g.loc[g.regime.eq(regime)]
            for label, col in [('Chronos', 'chronos'), ('Previous range', 'previous'), ('20-session mean', 'mean20'), ('Historical median', 'hist50')]:
                summary.append({'stock': stock, 'regime': regime, 'model': label, 'count': len(g), 'mae_pp': float((g[col] - g.actual).abs().mean()), 'bias_pp': float((g[col] - g.actual).mean())})
    coverage = []
    for stock in STOCKS + ['Pooled']:
        g = p if stock == 'Pooled' else p.loc[p.stock.eq(stock)]
        for model, columns in [('Chronos', ['q10', 'chronos', 'q90']), ('Historical', ['hist10', 'hist50', 'hist90'])]:
            for level, col in zip([0.1, 0.5, 0.9], columns):
                coverage.append({'stock': stock, 'model': model, 'level': level, 'coverage_pct': float(g.actual.le(g[col]).mean() * 100), 'pinball_pp': pinball(g.actual, g[col], level), 'count': len(g)})
    keys = {'forecasts': len(p), 'first_target': p.target_date.min(), 'last_target': p.target_date.max(), 'context': 512, 'checkpoint_revision': MODEL_REV, 'checkpoint_date': '2024-11-28', 'parameters': int(sum((t.numel() for t in pipe.model.parameters()))), 'chronos_mae_pp': float((p.chronos - p.actual).abs().mean()), 'mean20_mae_pp': float((p.mean20 - p.actual).abs().mean()), 'previous_mae_pp': float((p.previous - p.actual).abs().mean()), 'chronos_80_coverage_pct': float((p.actual.ge(p.q10) & p.actual.le(p.q90)).mean() * 100), 'historical_80_coverage_pct': float((p.actual.ge(p.hist10) & p.actual.le(p.hist90)).mean() * 100), 'crossed_outputs': crossings, 'negative_outputs': negative}
    return {'tables': {'summary': pd.DataFrame(summary), 'predictions': p, 'coverage': pd.DataFrame(coverage)}, 'keys': keys}

if __name__=='__main__':
    result=compute()
    print(result['tables']['summary'].to_string(index=False))
    print(json.dumps(result['keys'],indent=2,allow_nan=False))
