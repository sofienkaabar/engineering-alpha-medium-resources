# The Bollinger Squeeze: Finding Compression Without Guessing the Breakout

I run my companion with Python 3.11:

```powershell
python -m pip install numpy==1.26.4 pandas==2.3.3 requests==2.34.2
python experiment.py
```

I rank band width against 252 prior observations, require five quiet sessions and retain ten-session breakout opportunities. I compare the same non-overlapping baseline entries with a squeeze filter, charge 0.1% per purchase/sale and keep rejected opportunities visible.

I print calculations in the terminal. I keep fixed dates and assumptions in the script and export no article, chart or result files. Historical input revisions may change the result.

I published this article on [Medium](https://kaabar-sofien.medium.com/the-bollinger-squeeze-finding-compression-without-guessing-the-breakout-dff3cda823dc).
