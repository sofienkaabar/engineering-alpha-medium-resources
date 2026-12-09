# Trend Following From A to Z: Rules, Position Sizing, and Backtesting

I run my companion code with Python 3.11:

```powershell
python -m pip install numpy==1.26.4 pandas==2.3.3 requests==2.34.2
python experiment.py
```

I need an internet connection for the fixed historical inputs. I print my calculations in the terminal and do not export article text, charts or data files. I keep the parameters and cutoff in my script.

I use four stocks, fixed 50/200-session averages and weekly opening orders. I keep inactive sleeves in cash at zero interest, cap every stock at a quarter of the account and charge 0.1% on every purchase and sale. I compare with the simpler price-above-average rule and equal-weight buy and hold.

I may see slightly different results if historical data is revised.

[My article](https://abouttrading.substack.com/p/trend-following-from-a-to-z-rules)
