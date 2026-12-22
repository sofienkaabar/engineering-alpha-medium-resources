# The Three Ways a Trade Can End: Targets, Stops, and Time Limits

I run my companion with Python 3.11:

```powershell
python -m pip install numpy==1.26.4 pandas==2.3.3 requests==2.34.2
python experiment.py
```

I build an original ATR-based adaptation of triple-barrier outcomes. I use observed hourly paths, reserve the same maximum holding windows across variants and retain ambiguous intrabar ordering. I charge 0.1% on purchases and sales. Intraday archive availability is limited; I can use frozen inputs through EA_DATA_DIR. I measure drawdown at hourly account marks after barrier exits.

I print calculations in the terminal. I keep fixed dates and assumptions in my script, and I export no article text, charts or data files.

I published this article on [Engineering Alpha](https://abouttrading.substack.com/p/the-three-ways-a-trade-can-end-targets).
