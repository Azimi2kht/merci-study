# Can MERCI remove source bias or recover hidden target modes?

## Findings

A constant offset provides the clearest result. The adapted regressor reduced the **total** positive error in several settings. Yet it retained the **injected** offset to within 0.00000022 response units in all 20 matched comparisons. Subtracting the zero-bias run exposes an effect that a before-and-after MAE or RMSE comparison can hide.

A second test held the observed inputs fixed and changed the unobserved target law. In the balanced two-mode reference condition, the MERCI histogram recovered both modes in 0% of held-out inputs across five seeds. The mean test RMSE difference from the source was −0.0041, with a paired 95% interval of [−0.0355, 0.0273]. A point prediction between the modes can minimize squared error in this setting.

The official repository contained a README and no implementation at the inspected revision. We reproduced the California Housing task with an independent implementation. The source error was close to the paper’s value. The published adaptation gain did not replicate. All findings below refer to this implementation and these data. [Published paper](https://proceedings.mlr.press/v306/xu26i.html) · [Inspected official revision](https://github.com/xugezheng/MERCI_SFDAR/tree/a99fcc8270a79207b4c14bd18f3ee361654acc27)

## Benchmark reproduction

We ran the Far Bay → Near Bay task first. Following the cited SSA data pipeline, we removed incomplete records, assigned NEAR BAY to the target and used all other categories as the source. We standardized the eight numeric features and the response with source-domain statistics. We trained on a seeded 90% source split and evaluated the full target domain after transductive adaptation on its unlabeled features. These scores use standardized response units. [SSA data loader](https://github.com/kzkadc/regression-tta/blob/c1c72f19b1018ad76d2e63897d53ea652228ac43/dataset/california_housing.py)

| Method | Published MAE | Local MAE, mean ± SD | Published RMSE | Local RMSE, mean ± SD | Local R² |
|---|---:|---:|---:|---:|---:|
| Source | 0.5160 | 0.5072 ± 0.0199 | 0.6840 | 0.6716 ± 0.0063 | 0.620 |
| MERCI | 0.4674 | 0.5824 ± 0.0395 | 0.6347 | 0.7672 ± 0.0552 | 0.502 |
| MERCI-R | 0.4661 | 0.5770 ± 0.0353 | 0.6340 | 0.7648 ± 0.0428 | 0.506 |

MERCI increased RMSE in five of five paired runs. The mean increase was 0.0956 [0.0238, 0.1673]. The five source seeds and final epochs were fixed in advance. No target label selected a checkpoint. The benchmark gives a quantitative check on transfer from the paper to this implementation. It cannot identify which implementation difference caused the reversal. [Paper, Table 2](https://proceedings.mlr.press/v306/xu26i.html) · [Seed-level benchmark results](results/benchmark.csv)

### Implementation audit

The checkout had one remote branch, no tags and two commits. We could inspect the equations and algorithms, but there was no author code to map to files. The following map refers to the independent implementation in [method.py](method.py). [Paper, Sections 4.1–4.3, Appendices C and E](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xu26i/xu26i.pdf)

| Component | Implementation and interpretation |
|---|---|
| Stochastic predictions | `sample` enables feature dropout only. Each example receives 30 independent forward predictions. The drop probability is 0.8. |
| Adaptive bins | `partition` approximates pooled Gaussian KDE on a 512-cell grid with Scott bandwidth. The 10-percentile interval about the KDE peak sets K. Bin representatives follow Eq. C2 with tolerance 0.02. |
| Partial labels | `bounds` expands both extrema of occupied bins by floor(0.05 K). The partial-label loss averages −log p over this contiguous interval. The printed upper limit repeats the lower index. We followed the prose and used the upper index there. |
| Gaussian and KL | `gaussian_prior` centers the Gaussian on the previous histogram’s peak bin. The maximum distance to a relaxed endpoint sets its SD in bins, divided by 3. A one-bin distance floor handles degenerate sets. The loss is KL(prior ∥ prediction), following the summand in C5. |
| Pseudo-label | `truncate` selects bins in descending mass order until total mass reaches 0.68. It returns their normalized expectation over the C2 representatives. |
| Histogram update | `adapt` starts with each input’s dropout frequencies. After each epoch it gives equal weight to the old distribution and the current head output. Reported final histograms use this moving average. Held-out inputs receive the same recursive inference rule. |
| Objectives | `adapt` combines partial-label, KL and MSE losses. MERCI-R substitutes batch RMSE and adds 0.0005 times the Euclidean norm of the linear head parameters in its regression loss. Optional feature-norm alignment is off. |

We used Adam. Housing used five width-100 feature layers, ReLU, one batch normalization layer, a linear regressor, a width-512 histogram head, 100 source epochs and 30 adaptation epochs. Source learning rate was 0.001, with 0.0005 weight decay. Adaptation used 0.0005 for features and 0.005 for heads and loss weights, with batches of 64. Loss weights start at one each epoch, use exponential parameterization, and include a log-variance penalty as described in Appendix E. Adam moments persist at epoch boundaries. The code clips the exponential parameter to the stated range. All retained runs produced finite point metrics.

Three warm-up epochs, exact layer widths and placement, frozen running normalization statistics during adaptation, KDE grid, tie handling, RMSE norm coefficient, and evaluating the updated head at epoch end are reconstruction choices. The paper describes one batch normalization layer for Housing. The cited SSA implementation puts one in each feature block. The published Table E.8 lists Housing weights of 1.00, while the general procedure learns them. We followed the general procedure. These choices, source checkpoints and seed differences limit numerical equivalence. The paper reports three seeds. This study used five. [SSA model](https://github.com/kzkadc/regression-tta/blob/c1c72f19b1018ad76d2e63897d53ea652228ac43/model.py) · [Paper](https://proceedings.mlr.press/v306/xu26i.html)

## Controlled experiments

The latent input U is uniform on [−1, 1]. Its signal is f(u) = 1 + 0.8u + 0.35 sin(πu). Source inputs are X = U and source responses are f(U) plus Gaussian noise with SD 0.12. The target sensor returns X = U + s. Given this X, the target response comes from a two-component Gaussian mixture centered on f(X−s) − d/2 and f(X−s) + d/2. Their probabilities are w and 1−w. Both have SD σ. Thus E[Y|X] = f(X−s) + (0.5−w)d. The control d = 0 gives one Gaussian. At d = 2 and σ = 0.12, an individual input has two separated peaks even though its sensor reading is exact.

Each seed supplied 512 source, 256 adaptation and 384 independent evaluation inputs. Each scalar input passed through two width-32 tanh layers. Source and oracle training lasted 60 epochs. Adaptation lasted 12 epochs, including three histogram warm-up epochs, with a width-64 histogram head. All methods shared splits and initial source parameters within an intervention. Point-only self-training used fixed deterministic or MC-mean targets and the same nine regression epochs. The deterministic baseline has almost no training signal because its teacher and student start equal. The frozen-feature ablation updates both heads with a fixed feature extractor. The supervised oracle uses the 256 labeled target training examples and independent test inputs. It receives no analytic conditional mean.

**Experiment A.** The unit of bias was the known population SD of the unimodal target, 0.68355. Its value came from the generator variance. For severity q ∈ {−1, −0.5, 0, 0.5, 1}, let b = q × 0.68355. Interventions added b, multiplied the output by 1 + b/RMS(f(U)), or added √3 b U. The last two calibrations set an interpretable perturbation scale. Actual multiplier effects depend on the trained model output. At test time U = X−s in the artificial input-dependent wrapper. All wrappers applied to both deterministic and dropout predictions and remained in the adaptable predictor. At ±1 SD we also retrained separate source models on transformed source responses without a target wrapper. In the shifted domain a learned input slope can produce a different error pattern from the artificial intervention. The zero level is shared.

**Experiment B.** One-factor sweeps used d ∈ {0, 0.5, 1, 2}, w ∈ {0.2, 0.5, 0.8}, σ ∈ {0.12, 0.30} and s ∈ {0, 0.4, 0.8}. The reference was (2, 0.5, 0.12, 0.4). The mixture weights were constant within each condition. The latent mixture assignment was independently sampled per observation. Identical unlabeled inputs and source models gave identical adapted predictions when only the hidden law changed. We reused these fits and changed only evaluation and supervised-oracle labels. This design directly tests what happens when target modes have no observable training signal.

**Mixture prior.** We fitted two Gaussian components by 12 EM iterations to each input’s 30 stochastic source predictions. Quartiles initialized the means. A half-bin SD floor limited collapse. We evaluated their weighted density at bin representatives, normalized it, and held it fixed during adaptation. This prior gets no target outcomes, true mixture parameters or oracle predictions. The prior family and update rule both change in this ablation. The comparison cannot isolate family alone.

## Error and uncertainty measures

MAE, RMSE, R² and signed error use the sampled target responses. Conditional-mean RMSE uses the exact mean. Relative improvement is 1 − RMSE(method)/RMSE(source). Negative transfer is the fraction of seeds with larger RMSE than the paired source, with numerical tolerance 1e−8. Stage trajectories use error against the analytic mean to remove outcome noise. The initial histogram expectation can differ from the raw MC mean because bin representatives replace continuous draws.

The reference probability for each bin is the difference of the Gaussian mixture CDF at its edges. Jensen–Shannon divergence uses natural logs and includes a left and right overflow category. For continuous scores the estimated distribution has uniform density within each bin. Wasserstein-1 integrates the absolute CDF difference. CRPS integrates squared CDF error against the observed response step function. Both use a 1,025-point grid spanning model support, observed targets and both components to at least nine noise SDs. Raw NLL is infinite if any observed response receives zero density. The additional finite NLL score uses a declared contamination model with 0.1% Cauchy mass, centered on the bin range with scale equal to its span. It is a different score. The source distribution is its empirical dropout histogram. Point-only methods have no distribution scores.

Coverage counts observations in the bins actually selected for the pseudo-label. The full-mean ablation selects all bins. Calibration uses a common selection rule for every histogram. At thresholds 25%, 50%, 68%, 80% and 95%, we compare average **achieved** mass with observed coverage, then average the absolute gaps. This accounts for overshoot from the final bin. Mode accuracy requires the correct number of peaks and a match of each peak within the larger of one bin width and one within-component SD. Peaks must have at least 5% relative prominence. True peaks use a dense continuous mixture grid. The weaker-mode metric checks inclusion of its location in the selected bins. Equal weights use the left peak by convention.

The experimental unit for inference is a seed. Means and sample SDs use five seeds. Pointwise 95% intervals use Student’s t with four degrees of freedom. Method contrasts subtract paired seed values first. Negative transfer frequencies have Wilson score intervals. An infinite average raw NLL has no finite SD or interval. The many comparisons are exploratory, without multiplicity adjustment. The reused splits do not supply independent evidence across conditions. [All metric estimates](results/summary.csv) · [Paired contrasts](results/paired.csv)

## Source bias results

| Intervention | Change in test RMSE, MERCI minus source | Paired 95% interval | Harmed seeds |
|---|---:|---:|---:|
| Zero imposed bias | −0.008 | [−0.092, 0.077] | 2/5 |
| Additive −0.5 SD | +0.114 | [0.037, 0.190] | 5/5 |
| Additive −1 SD | +0.148 | [0.022, 0.275] | 5/5 |
| Additive +1 SD | −0.076 | [−0.205, 0.053] | 1/5 |
| Multiplicative −0.5 SD | +0.120 | [0.045, 0.196] | 5/5 |
| Multiplicative +1 SD | −0.190 | [−0.415, 0.035] | 1/5 |
| Input-dependent −1 SD | −0.050 | [−0.087, −0.014] | 0/5 |
| Source retrained with negative multiplier, −1 SD | +0.151 | [0.098, 0.203] | 5/5 |

The shifted sensor already produced positive error at zero imposed bias. In the −1 SD additive case, the raw MC mean began 0.301 below the conditional mean. At epoch 12 the histogram expectation was 0.329 below it, the refined pseudo-label was 0.411 below it, and the final regressor was 0.412 below it. For +1 SD the same stages had signed errors +1.066, +1.038, +0.956 and +0.955. The downward adjustment improved one direction and worsened the other.

The matched zero-bias comparison resolves the mechanism. In all four artificial additive settings, the final regression retained 100% of the imposed shift to numerical precision. Translating every draw translates the bin edges and representatives. Bin membership, distances in bin units, and the histogram targets remain the same. The translated regressor and translated pseudo-label then have the same residual during training. This accounts for the observed preservation in this model. Source retraining can change features and dropout spread, so this translation argument does not apply to the separately trained source models. [Per-seed offset retention](results/injected_offset.csv)

There was no single failure threshold. Harm was already visible at the smallest tested negative additive and multiplicative severity, 0.5 SD. At −1 SD, input-dependent bias gave an improvement in all five seeds, from 0.892 to 0.842 mean test RMSE. The opposite signs of these paired effects demonstrate why a threshold based on magnitude alone would be misleading. Smaller nonzero magnitudes were not measured.

## Multimodality and mechanism

The table uses d = 2, w = 0.5, σ = 0.12 and s = 0.4. Columns give five-seed means. The last column uses each method’s actual pseudo-label selection rule.

| Method | Test RMSE | Conditional-mean RMSE | Wasserstein-1 | JS | CRPS | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Source / initial MC histogram | 1.098 | 0.431 | 0.591 | 0.422 | 0.712 | 0.293 |
| Deterministic self-training | 1.098 | 0.432 | — | — | — | — |
| MC-mean self-training | 1.095 | 0.423 | — | — | — | — |
| MERCI | 1.094 | 0.423 | 0.596 | 0.356 | 0.678 | 0.525 |
| MERCI-R | 1.096 | 0.432 | 0.593 | 0.355 | 0.676 | 0.526 |
| Without Gaussian prior | 1.092 | 0.409 | 0.603 | 0.350 | 0.673 | 0.679 |
| Without partial labels | 1.085 | 0.405 | 0.594 | 0.375 | 0.702 | 0.356 |
| Full expectation | 1.090 | 0.411 | 0.592 | 0.355 | 0.675 | 1.000 |
| Two-component prior | 1.089 | 0.405 | 0.597 | 0.361 | 0.683 | 0.517 |
| Frozen features | 1.090 | 0.411 | 0.591 | 0.355 | 0.675 | 0.522 |
| Supervised target oracle | 1.032 | 0.182 | — | — | — | — |

**Mode recovery and calibration.** MERCI recovered both peaks in 0% of held-out inputs in the reference condition. Removing the prior raised this to 0.7%. The matched rule selected 71.1% predicted mass for MERCI but covered 52.5% of outcomes. Removing the prior raised coverage to 67.9%. This supports a contribution from the prior to concentration in this case. It does not establish that the Gaussian alone caused the missing modes. Dropout already failed the exact two-mode criterion, and the partial-label loss spreads supervision across the interval connecting its extreme bins. Against the initial histogram, MERCI improved JS and CRPS despite poor peak recovery. On the unimodal control, mode accuracy rose from 0.1% for the empirical dropout histogram to 29.6% for MERCI. Smoothing helped on that criterion.

**Truncation.** With weights 0.2 and 0.8, the less probable peak fell in the selected bins for 21.4% and 84.0% of inputs, respectively. The direction matters because the source regressor already has a signed error. In the balanced reference, the left peak was retained in 21.4% of cases. The full-mean ablation retained it in 100%. Bin removal changes the scalar pseudo-label. A valid mode can also be absent as a local peak before truncation. Some 70.5% of reference pseudo-labels fell in the central half of the inter-mode gap. For equal weights, the Bayes-optimal MSE prediction is at the center of that gap.

**Mixture and representation.** Changing the prior to a two-component fit changed Wasserstein distance by +0.0018 [−0.0607, 0.0644] relative to MERCI. It recovered both peaks in 0% of reference inputs. Fitting extra components to dropout gave no reliable evidence about an independent hidden branch. The mean RMSE against the conditional mean was 0.411 with frozen features and 0.423 with trainable features. The paired difference, frozen minus trainable, was −0.0124 [−0.0419, 0.0171]. Using the full expectation changed that error by −0.0120 [−0.0348, 0.0108]. MC-mean training matched MERCI to three decimals on conditional-mean RMSE. These contrasts do not establish an independent regression gain from refinement or representation learning. They leave open interactions between the two heads.

**Shift and identification.** Raising sensor shift from 0 to 0.4 to 0.8 at fixed balanced separation raised MERCI Wasserstein distance from 0.468 to 0.596 to 0.829. Increasing within-mode SD from 0.12 to 0.30 at shift 0.4 reduced that distance to 0.527. Altering separation alone changes the correct density while leaving all inputs to adaptation identical. A procedure that receives only these inputs and the same source model must return the same estimate in those worlds. Independent branch evidence would be necessary to distinguish them. This is a limitation of the available information as well as a test of MERCI’s modeling assumptions.

**Scope of the theory.** Proposition 4.1 characterizes robustness of a histogram objective to a class of loss perturbations. Lemma 4.2 connects a transport ambiguity set for feature and pseudo-label pairs to regularized regression. Neither result identifies an unknown target offset or guarantees recovery of hidden conditional modes. Appendix E.8 motivates unimodality partly from dropout histograms on a few Biwi-Kinect examples. Dropout variation and repeated draws from the true label law answer different questions. Our controlled experiment measures the latter directly. The observed effects limit an empirical extrapolation of the theory. They do not contradict its optimization statements. [Paper, Sections 4 and E.8](https://proceedings.mlr.press/v306/xu26i.html)

## Limits and artifacts

The benchmark result is an unsuccessful numerical replication of the reported adaptation gain. Source-code equivalence remains unverified. The synthetic study covers one small network, a fixed source noise law, equal component variances within each condition, constant mixture weights and one-factor sweeps. These runs cannot estimate all interactions or distinguish every mechanism. The five-seed intervals describe variability under these choices. KDE resolution, bin width and peak prominence affect mode scores. The source histogram with only 30 draws often gives infinite raw NLL. A finite smoothed log score should always be read alongside the zero-density rate.

The HTML report contains the bias and epoch plots, calibration curves, ablations and paired success and failure examples. Its input selector compares exact bin mass, raw dropout histograms and final histograms at three locations per condition using common axes. All plots export as vector PDF and SVG. [Interactive figures](index.html) · [Execution instructions and file map](README.md) · [Raw results](results/) · [LinkedIn paragraph](LinkedIn.md)
