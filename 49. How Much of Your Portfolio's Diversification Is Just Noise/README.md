# How Much of Your Portfolio's Diversification Is Just Noise?

I run my companion with Python3.11:

```powershell
python -m pip install numpy==1.26.4 pandas==2.3.3 requests==2.34.2 scipy==1.17.0 scikit-learn==1.7.2
python experiment.py
```

I fit a model-based Marchenko-Pastur noise threshold and preserve the original marginal volatilities. I compare long-only capped portfolios with raw estimates, denoising, Ledoit-Wolf shrinkage and equal weights. I charge 0.1% of traded value on orders and final liquidation. I treat the eigenvalue cutoff as an assumption, not true noise labels.

I print calculations in the terminal. I keep fixed dates and assumptions in the script and export no article, chart or result files. Historical input revisions may change the result.

I published this article on [Engineering Alpha](https://abouttrading.substack.com/p/how-much-of-your-portfolios-diversification).
