# Can a Volatility Target Protect You From the Next Overnight Gap?

I run my companion code with Python 3.11:

```powershell
python -m pip install numpy==1.26.4 pandas==2.3.3 requests==2.34.2
python experiment.py
```

I need an internet connection for the fixed historical inputs. I print my calculations in the terminal and do not export article text, charts or data files. I keep the parameters and cutoff in my script.

I apply a 10% annual volatility target with no borrowing and charge 0.1% on traded purchases and sales. I resize only at observed openings, after my existing position has absorbed the overnight move. I attribute losses to overnight and daytime holdings, use zero-interest cash and compare with fixed exposure selected before evaluation.

I may see slightly different results if historical data is revised.

[My article](https://abouttrading.substack.com/p/can-a-volatility-target-protect-you)
