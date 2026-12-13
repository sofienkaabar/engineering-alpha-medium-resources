# XGBoost From Scratch: How Trees Learn From Their Mistakes

I run my companion code with Python 3.11:

```powershell
python -m pip install numpy==1.26.4 pandas==2.3.3 requests==2.34.2 xgboost==2.1.1
python experiment.py
```

I need an internet connection for the fixed historical inputs. I print my calculations in the terminal and do not export article text, charts or data files. I keep the parameters and cutoff in my script.

I start with a small tree model and show how successive contributions build its prediction. I select tree count on 2019-2020 validation data and evaluate a later IBM range forecast against simple baselines. I explain boosting from first principles; I use the XGBoost library rather than claiming that a short teaching script recreates its entire implementation. I report forecast errors, not trading profit.

I may see slightly different results if historical data is revised.

[My article](https://kaabar-sofien.medium.com/xgboost-from-scratch-how-trees-learn-from-their-mistakes-0195656f3d75)
