# PPO vs SAC for RLHF Fine-Tuning of LLMs

## Reproduce Results

Requires Google Colab with a GPU runtime (or any machine with a CUDA GPU and ~20 GB+ VRAM).

**1. Install dependencies**
```
pip install transformers==4.44.0 accelerate peft datasets==2.14.7 matplotlib seaborn pandas scipy
```

**2. Run notebooks in order**
```
01_PPO_Training.ipynb   →  generates results/baseline_results.json and results/ppo_metrics.json
02_SAC_Training.ipynb   →  generates results/sac_metrics.json (loads baseline from step 1)
03_Analysis.ipynb       →  generates figures/ and results/experiment_results.json
```

Each notebook handles its own model loading, training, evaluation, and saving. The `results/` folder already contains pre-computed outputs so `03_Analysis.ipynb` can be run standalone.
