# NCO From Scratch: Can Smaller Optimizers Build a More Stable Portfolio?

I run my companion with Python3.11:

```powershell
python -m pip install numpy==1.26.4 pandas==2.3.3 requests==2.34.2 scipy==1.17.0 scikit-learn==1.7.2
python experiment.py
```

I implement an original long-only minimum-variance adaptation of NCO. I optimize within learned groups and then across their portfolios, using the same shrinkage covariance as the flat optimizer. I pay 0.1% on orders and liquidation and test past-sample sensitivity separately from future outcomes.

I print calculations in the terminal. I keep fixed dates and assumptions in the script and export no article, chart or result files. Historical input revisions may change the result.

I published this article on [Engineering Alpha](https://abouttrading.substack.com/p/nco-from-scratch-can-smaller-optimizers).
