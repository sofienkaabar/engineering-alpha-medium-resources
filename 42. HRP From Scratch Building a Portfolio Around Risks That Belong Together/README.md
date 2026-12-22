# HRP From Scratch: Building a Portfolio Around Risks That Belong Together

I run my companion with Python 3.11:

```powershell
python -m pip install numpy==1.26.4 pandas==2.3.3 requests==2.34.2 scipy==1.17.0
python experiment.py
```

I implement the allocation independently from the published HRP idea. I use trailing returns, monthly opening rebalancing and 0.1% costs on purchases and sales. I compare equal weights, inverse volatility and holding. I use no expected-return forecast or borrowing.

I print calculations in the terminal. I keep fixed dates and assumptions in my script, and I export no article text, charts or data files.

I published this article on [Engineering Alpha](https://abouttrading.substack.com/p/hrp-from-scratch-building-a-portfolio).
