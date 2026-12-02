# MERCI under systematic source bias and multimodal target distributions

MERCI is a method for source-free domain adaptation in regression. It uses stochastic predictions from a pretrained regressor to estimate a histogram for each target input. The histogram then supplies a pseudo-label for adaptation. This study asks whether that process can correct a systematic error in the source predictions and whether the histogram can recover two plausible outcomes for the same input.

The experiments use an independent implementation of the published algorithms. The authors’ repository contained only a README at the revision examined. [Original paper](https://proceedings.mlr.press/v306/xu26i.html) · [Official repository at the inspected revision](https://github.com/xugezheng/MERCI_SFDAR/tree/a99fcc8270a79207b4c14bd18f3ee361654acc27)

## California Housing benchmark

We trained on Far Bay districts and adapted to Near Bay districts using unlabeled target features. The source baseline was close to the published result. In this implementation, MERCI increased RMSE in all five seeds. The mean paired increase was 0.096, with a 95% confidence interval of [0.024, 0.167]. The published study reported a decrease.

| Model | Published RMSE | Study RMSE | Study MAE | Study R² |
|---|---:|---:|---:|---:|
| Unadapted source | 0.684 | 0.672 | 0.507 | 0.620 |
| MERCI | 0.635 | 0.767 | 0.582 | 0.502 |
| MERCI-R | 0.634 | 0.765 | 0.577 | 0.506 |

Study values are means across five seeds. MAE and RMSE use source-standardized house values. Published values come from Table 2 of the paper. [Per-seed scores](results/benchmark.csv) · [Standard deviations and confidence intervals](results/benchmark_summary.csv)

## Controlled experiments

The synthetic study covers 27 conditions across five seeds. Each seed has 512 source examples, 256 target adaptation examples and 384 held-out target examples. Only the supervised oracle uses target labels for training.

**Systematic source bias.** We applied additive, multiplicative and input-dependent errors to source predictions. We also trained separate source models on biased responses. For additive offsets of −1, −0.5, +0.5 and +1 target standard deviations, we compared each adapted model with the zero-offset model from the same seed. Adaptation retained the full imposed offset in all 20 comparisons, even when total prediction error fell. [Paired offset measurements](results/injected_offset.csv)

**Multimodal target responses.** We varied the separation, weights and variance of two Gaussian components, as well as the shift in the input distribution. With equally weighted modes separated by 2 response units and a within-mode standard deviation of 0.12, MERCI recovered both peaks for 0 of 1,920 held-out inputs at a sensor shift of 0.4. Its mean test RMSE changed by −0.004 relative to the source model, with a paired 95% confidence interval of [−0.036, 0.027]. In this condition, the conditional mean lies halfway between the peaks. [Synthetic results](results/summary.csv) · [Paired method comparisons](results/paired.csv)

The [research report](REPORT.md) documents the reconstruction choices, metric definitions, ablations and limits of the five-seed study. [Figures](figures/) · [Raw results](results/)

## Reproduction

The experiments ran on an Arm64 Mac with Python 3.12.14 and CPU PyTorch. Run these commands from the repository root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python benchmark.py
python synthetic.py
python analyze.py
```

The benchmark uses the included California Housing data and follows the geographic split in the SSA implementation. The synthetic script generates its data from the configured seeds. [Housing data](data/housing.csv) · [SSA benchmark protocol](https://github.com/kzkadc/regression-tta/tree/c1c72f19b1018ad76d2e63897d53ea652228ac43) · [Experiment configuration](config.json) · [Dependency versions](requirements.txt)
