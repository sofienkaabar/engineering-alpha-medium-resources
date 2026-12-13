# Do Dollar Bars Improve a Forecast Built From the Same Trades?

I run my companion code with Python 3.11:

```powershell
python -m pip install numpy==1.26.4 pandas==2.3.3 requests==2.34.2 scikit-learn==1.7.2
python experiment.py
```

I need an internet connection for the fixed historical inputs. I print my calculations in the terminal and do not export article text, charts or data files. I keep the parameters and cutoff in my script.

I use real aggregate trade records for ETH, ADA and LINK on six fixed dates. I determine dollar thresholds on the first date, fit on three earlier dates and evaluate two later dates. I compare identical next-five-minute volatility targets, including a common elapsed-window control and recent-volatility baseline. I reset bar construction each UTC day. I measure forecast error, not trading profit; I need enough memory for one daily trade archive at a time.

I may see slightly different results if historical data is revised.

[My article](https://abouttrading.substack.com/p/do-dollar-bars-improve-a-forecast)
