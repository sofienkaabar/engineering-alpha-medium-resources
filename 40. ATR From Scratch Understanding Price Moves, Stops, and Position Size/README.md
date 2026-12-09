# ATR From Scratch: Understanding Price Moves, Stops, and Position Size

I run my companion code with Python 3.11:

```powershell
python -m pip install numpy==1.26.4 pandas==2.3.3 requests==2.34.2
python experiment.py
```

I need an internet connection for the fixed historical inputs. I print my calculations in the terminal and do not export article text, charts or data files. I keep the parameters and cutoff in my script.

I calculate Wilder ATR from its initial mean and compare US dollar and Japanese yen stock quotes through ATR divided by price. I size one date-selected US stock example with commissions and assumed adverse stop slippage. I allow an opening gap to exceed the planned stop loss. I make no currency-conversion profit claim.

I may see slightly different results if historical data is revised.

[My article](https://kaabar-sofien.medium.com/atr-from-scratch-understanding-price-moves-stops-and-position-size-408dcad06d39)
