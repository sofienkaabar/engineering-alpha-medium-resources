# Can a Pretrained Model Beat a Simple Trading-Range Forecast?

I run my standalone numerical study with Python 3.11:

```powershell
python -m pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 pandas==2.3.3 requests==2.34.2 scipy==1.17.0 transformers==4.48.3 chronos-forecasting==1.5.3 accelerate==1.3.0 huggingface_hub==0.36.2
python experiment.py
```

I need an internet connection. I keep market data in memory and print my results in the terminal. I create no article, chart or result-export files.

I use a November 2024 checkpoint to forecast later normalized ranges. I do not fine-tune it on these stocks or interpret range accuracy as a trading return. I need the model download on my first run; the library caches it under .model_cache.

I keep the fixed periods and settings in my script. Historical data revisions may change my results.

[My article](https://abouttrading.substack.com/p/can-a-pretrained-model-beat-a-simple)
