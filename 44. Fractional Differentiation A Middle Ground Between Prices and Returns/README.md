# Fractional Differentiation: A Middle Ground Between Prices and Returns

I run my companion with Python 3.11:

```powershell
python -m pip install numpy==1.26.4 pandas==2.3.3 requests==2.34.2 scikit-learn==1.7.2 statsmodels==0.14.5
python experiment.py
```

I select a fixed fractional order using an early training diagnostic, retain 252 past observations and compare representations on matched later dates. I use a penalty-fixed linear model and include 0.1% entry and exit costs in its economic target. A stationarity-test result is not a forecast guarantee.

I print calculations in the terminal. I keep fixed dates and assumptions in my script, and I export no article text, charts or data files.

I published this article on [Engineering Alpha](https://abouttrading.substack.com/p/fractional-differentiation-a-middle).
