# MERCI under source bias and hidden target modes

## Results from five runs

On California Housing (Far Bay → Near Bay), adaptation increased RMSE for all five seeds in this independent implementation. The table shows five-seed means in source-standardized response units. R² is dimensionless.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| source | 0.507 | 0.672 | 0.620 |
| MERCI | 0.582 | 0.767 | 0.502 |
| MERCI-R | 0.577 | 0.765 | 0.506 |

[Per-seed benchmark scores](results/benchmark.csv) · [Standard deviations and 95% intervals](results/benchmark_summary.csv)

Across 27 synthetic conditions, MERCI retained the full injected additive offset to numerical precision at all four tested bias levels. In the balanced mixture with separation 2 and noise SD 0.12, it recovered both peaks in 0 of 1,920 held-out inputs.

[Offset by seed](results/injected_offset.csv) · [Synthetic results](results/summary.csv) · [Paired method comparisons](results/paired.csv) · [Raw run files](results/)

## Reproduce the runs

Run the following commands in this directory with Python 3.12.14. The completed experiment used a local arm64 Mac, CPU PyTorch, one Torch thread and one OpenBLAS thread. The package versions appear in requirements.txt.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python benchmark.py
python synthetic.py
python analyze.py
```

The analysis script generates an optional offline report in your working directory. Browse the [committed figures](figures/) on GitHub. Read [the research report](REPORT.md) for definitions, uncertainty and conclusions. The [LinkedIn paragraph](LinkedIn.md) can be used separately.

The included data file is sufficient for all runs. To restore it, download [housing.csv](https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv). Its SHA-256 is `8a3727f4cf54ac1a327f69b1d5b4db54c5834ea81c6e4efc0d163300022a685e`. Benchmark provenance also uses the [SSA split and configuration](https://github.com/kzkadc/regression-tta/tree/c1c72f19b1018ad76d2e63897d53ea652228ac43). The official MERCI checkout in upstream is unmodified. To restore that directory, clone [the official repository](https://github.com/xugezheng/MERCI_SFDAR) and check out commit a99fcc8270a79207b4c14bd18f3ee361654acc27.

| File | Purpose |
|---|---|
| config.json | Seeds, sample sizes, training durations, parameter sweeps and main MERCI settings |
| method.py | Model, source training, dropout, histograms, adaptation and ablations |
| benchmark.py | California Housing, Far Bay to Near Bay |
| synthetic.py | Generator, bias interventions, unlabeled adaptation and supervised oracle |
| evaluate.py | Distribution scores, bin probabilities, calibration and peak matching |
| analyze.py | Seed summaries, paired differences, plots and offline HTML |
| results/benchmark.csv | One benchmark result per seed and method |
| results/scores_*.csv | Final evaluation, one row per condition, method and seed |
| results/stages_*.csv | MERCI trajectories, including epoch zero |
| results/examples_11.csv | Conditional bin masses and selections for three fixed input positions |
| results/summary.csv | Synthetic metric means, sample SDs and 95% intervals |
| results/paired.csv | Seed-paired differences from source and MERCI |
| results/injected_offset.csv | Signed excess over the zero-bias run, before and after adaptation |
| figures/ | Vector PDF and SVG for each figure |

The analysis reads five fixed seeds. Rerunning the scripts replaces their output files. A blank metric denotes an undefined or inapplicable quantity. An infinite raw NLL denotes a zero-density observation.
