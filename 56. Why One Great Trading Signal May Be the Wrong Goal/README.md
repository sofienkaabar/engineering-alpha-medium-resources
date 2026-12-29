# Why One Great Trading Signal May Be the Wrong Goal

I run my companion with Python 3.11:

```powershell
python -m pip install numpy==1.26.4 pandas==2.3.3 requests==2.34.2
python experiment.py
```

I keep my dates, rules and assumptions fixed in the script. I pay 0.1% per purchase or sale on actual traded value, including final liquidation. I give simulations and hypothetical borrowing their explicit assumptions. I print my calculations in the terminal and retain the complete tables in compute(). I export no article, chart, dataset or report.

I use EA_DATA_DIR only if I want to reuse my frozen local price responses. Otherwise I request the fixed historical window. Revised historical inputs can change a later rerun.

I published this article on [Engineering Alpha](https://abouttrading.substack.com/p/why-one-great-trading-signal-may).
