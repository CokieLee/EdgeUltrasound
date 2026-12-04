# Skip-8 post-training quantization: methods, results and observations

These notes cover the analysis produced by `QuantizationAnalysis.py`, generated 2026-11-27.
All numbers below come from that run. The run is deterministic (seed 0, CPU), so rerunning reproduces them.

```
C:/Users/cokie/miniconda3/envs/UltrasoundProject/python.exe Quantization/QuantizationAnalysis.py
```
This takes about 1 minute on CPU. The system Python has no torch, so use the `UltrasoundProject` conda env (torch 2.11).

---

## 1. Setup

| Item | Value |
|---|---|
| **Models** | `final_skip8_train_val/snn_skip8` (LIF SNN) and `final_skip8_train_val/analog_skip8` (leaky ReLU RNN). Both are 64-8-8-1 plus a biasless 64-1 skip, 665 parameters. The model folders are read-only and never modified. |
| **Data** | `D:/Stanford_Murine_Processed_RFData_SNNV2/skip8_V2.1_1127/tokens/float32/ratXX_frameYY.npy`: 20 rats x 10 frames, each [16,64]. |
| **Token scaling** | The token files are **already** divided by gain (81.0234) and clipped to [0,5]. The prediction is computed as `target_mean + 10*model(x)` directly. `model.py`'s `predict_tokens()` is **not** used, because it would divide by the gain a second time. |
| **Labels** | The token manifest has `targets: None`. Ground-truth fat % comes from `RF_experiment_CSVs/heldout_rat_predictions.csv`: the `actual_pp` column, one value per rat, rounded to 3 decimals. |
| **Rat split** | Taken from each model's `config.json`. Validation rats are 6, 10, 15 and 18. The 16 training rats are 1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 14, 16, 17, 19 and 20. |
| **Metric** | Per-rat RMSE in percentage points (pp) of liver fat. A rat's prediction is the mean of its 10 frame predictions, which matches `validation_summary.csv`. MAE and signed bias are also recorded. |
| **What is quantized** | Weights and biases only, as fake quantization: values are snapped to the integer grid times the scale. Activations, membrane voltages and inputs stay float32. |
| **Calibration data** | The 160 frames of the training rats, used by bias correction, AdaRound and spike-guided rounding. Validation rats are never used for calibration. No labels are used: calibration only matches the FP32 model's internal signals and outputs. |
| **Grid** | Symmetric, with integer codes in [-qmax, qmax] and qmax = 2^(b-1)-1. INT16 gives ±32767, INT8 ±127, INT4 ±7, and INT2 gives {-1, 0, +1}, i.e. ternary. |

### Built-in checks (the script stops with an error if any fails)
- **Functional forward:** the script's own forward pass (needed for gradients) must match the original `model.py` forward within 1e-5.
- **FP32 baseline:** must reproduce `validation_summary.csv` validation RMSE within 0.01 pp. It does: SNN 5.5430 vs 5.5428, analog 6.2299 vs 6.2296.
- **Reload:** every saved quantized model is reloaded with the **original** `model.py` `load_model()` and must reproduce the in-script outputs.
- **Integer codes:** the codes and scales in `quant_params.npz` must reconstruct the stored weights exactly.

---

## 2. Strategies

### Plot 1: naive (`figures/naive_per_tensor.png`)
Every tensor, weights and biases alike, gets one symmetric min-max scale `s = max|w| / qmax` at the given bit-width (INT16, INT8 or INT4). INT2 is also computed but is only shown in grey on plot 2. Rounding is round-to-nearest.

### Plot 2: tailored per bit-width (`figures/strategy_per_bitwidth.png`)
In every tailored scheme, biases are INT16 per-tensor power-of-two. Biases live in the accumulator, which is wide in hardware anyway.

| Bits | Weights | Extra steps |
|---|---|---|
| **INT16** | Per-tensor **power-of-two** scale, `s = 2^ceil(log2(max\|w\|/qmax))`, i.e. Q-format, so rescaling is a bit shift. | None. Biases also use INT16 Po2. |
| **INT8** | **Per-channel** (one scale per output neuron) min-max. | **Bias correction** (below). |
| **INT4** | Per-channel scales with **MSE clipping**: each row searches α ∈ [0.2, 1.0]·max\|w\| on 81 points and keeps the α that minimizes ‖w − Q(w)‖². | **Learned rounding** on fc1, fc2, out and skip: **AdaRound** for analog, **spike-guided rounding** for the SNN. Then bias correction. |
| **INT2** | **Ternary** per-channel with MSE clipping on fc1 and fc2. **Mixed precision:** `out` and `skip` stay at **INT8** per-channel with MSE clipping. | Learned rounding on fc1 and fc2 (spike-guided for the SNN, AdaRound for analog). Then bias correction. |

**Bias correction.** Applied in order fc1, then fc2, then the readout.
- For each layer, measure the mean over calibration frames and all 16 timesteps of `q_layer(input seen by the quantized net) − fp_layer(input seen by the FP32 net)`, and subtract it from that layer's bias.
- Because the upstream input differs between the two nets, this also absorbs drift from earlier layers.
- The final shift in the model score (out + skip) goes into `out.bias`.
- The corrected biases are then snapped back to INT16 Po2.

**AdaRound** (analog model; Nagel et al. 2020).
- **Parameterization:** `w_q = s·clamp(floor(w/s) + h(V), −qmax, qmax)` with the rectified sigmoid `h(V) = clamp(σ(V)·1.2 − 0.1, 0, 1)`. V is initialized so that h equals the fractional part of w/s.
- **Order:** layer by layer, fc1 → fc2 → out → skip. Each layer sees inputs from the already-quantized upstream network.
- **Loss:** `mean((x_q Ŵᵀ − x_fp Wᵀ)²) / mean((x_fp Wᵀ)²) + 0.01·mean(1 − |2h−1|^β)`.
- **Schedule:** β is cosine-annealed from 20 to 2 after a 20% warmup with no regularizer. Adam, lr 0.01, 2000 iterations per layer.
- **Final step:** h is hard-thresholded at 0.5.

**Spike-guided rounding** (SNN model).
- **Parameterization:** the same soft-rounding variables as AdaRound.
- **Optimization:** all rounded layers are optimized **jointly, end to end through the LIF dynamics**. The forward pass uses the exact Heaviside spike; the backward pass uses the derivative of the surrogate `σ(10·(v − 0.5))`.
- **Loss:** the terms push the quantized network to reproduce FP32 **spike patterns** rather than raw current error:
  - MSE(s1, s1_fp) + MSE(s2, s2_fp) on the full spike trains;
  - MSE of the per-neuron spike-count rate in each layer;
  - MSE(score, score_fp)/var(score_fp);
  - the same rounding regularizer as AdaRound.
- **Schedule:** 1500 iterations, with the same β schedule and lr as AdaRound.
- **Not implemented:** the membrane-grid threshold anchoring described for SpikeQ, because membranes stay float.

---

## 3. Results

RMSE is in pp, lower is better. "Flip L1/L2" is the fraction of (frame, timestep, neuron) entries whose activity differs from FP32: a spike vs. no spike for the SNN, ReLU active vs. inactive for analog. It is measured on all 200 frames.

### Naive per-tensor (plot 1, plus INT2)
| Model | Precision | Val RMSE | Train RMSE | Val MAE | Flip L1 | Flip L2 |
|---|---|---|---|---|---|---|
| SNN | FP32 | 5.543 | 2.554 | 3.841 | 0 | 0 |
| SNN | INT16 | 5.543 | 2.553 | 3.841 | 0.0002 | 0.0003 |
| SNN | INT8 | 5.443 | 2.485 | 3.698 | 0.005 | 0.036 |
| SNN | INT4 | 4.860 | 2.933 | 3.358 | 0.068 | 0.209 |
| SNN | INT2 | 17.376 | 13.493 | 15.227 | 0.177 | 0.331 |
| Analog | FP32 | 6.230 | 2.129 | 4.956 | 0 | 0 |
| Analog | INT16 | 6.230 | 2.129 | 4.956 | 0 | 0 |
| Analog | INT8 | 6.262 | 2.133 | 4.933 | 0.0002 | 0.0001 |
| Analog | INT4 | 7.543 | 3.524 | 5.320 | 0.015 | 0.012 |
| Analog | INT2 | 12.061 | 9.360 | 10.148 | 0.055 | 0.062 |

### Tailored strategies (plot 2)
| Model | Precision | Method | Val RMSE | Train RMSE | Val MAE | Flip L1 | Flip L2 |
|---|---|---|---|---|---|---|---|
| SNN | INT16 | Per-tensor Po2 | 5.543 | 2.553 | 3.841 | 0.0002 | 0.0003 |
| SNN | INT8 | Per-channel + bias corr. | 5.518 | 2.529 | 3.821 | 0.005 | 0.014 |
| SNN | INT4 | MSE clip + spike-guided rnd. + bias corr. | 5.574 | 2.494 | 4.053 | 0.042 | 0.128 |
| SNN | INT2 | Ternary fc1/fc2 + spike-guided + INT8 out/skip | 5.371 | 3.483 | 3.189 | 0.091 | 0.255 |
| Analog | INT16 | Per-tensor Po2 | 6.230 | 2.129 | 4.955 | 0 | 0 |
| Analog | INT8 | Per-channel + bias corr. | 6.229 | 2.134 | 4.953 | 0.0001 | 0.0002 |
| Analog | INT4 | MSE clip + AdaRound + bias corr. | 6.270 | 2.155 | 4.934 | 0.001 | 0.003 |
| Analog | INT2 | Ternary fc1/fc2 + AdaRound + INT8 out/skip | 5.560 | 2.905 | 4.365 | 0.062 | 0.025 |

### Validation errors per rat (prediction − actual, pp)
| Model / variant | Rat 6 | Rat 10 | Rat 15 | Rat 18 | Val RMSE without rat 6 |
|---|---|---|---|---|---|
| SNN FP32 | +10.36 | −0.69 | +0.45 | −3.87 | 2.28 |
| SNN naive INT8 | +10.22 | −0.43 | +0.43 | −3.71 | 2.17 |
| SNN naive INT4 | +9.23 | +1.59 | −0.01 | −2.59 | 1.75 |
| SNN strategy INT2 | +10.63 | +0.14 | +1.40 | −0.58 | 0.88 |
| Analog FP32 | +11.28 | +2.07 | −2.06 | −4.41 | 3.05 |
| Analog naive INT4 | +14.27 | +4.52 | +0.80 | −1.68 | 2.82 |
| Analog strategy INT2 | +9.09 | +6.23 | −1.09 | −1.06 | 3.70 |

The full table for every variant is in `results/per_rat_predictions.csv`.

---

## 4. Observations

1. **INT16 makes no difference.** Naive and Po2 Q-format alike stay within 0.001 pp of FP32. Po2 Q-format INT16 is effectively lossless, so it is a safe default for the FPGA.
2. **INT8 barely matters.** Naive per-tensor INT8 is already within about 0.1 pp. Per-channel with bias correction stays closer to FP32: for the SNN it changes 1.4% of layer-2 spikes, against 3.6% for naive.
3. **INT4 is where the strategy starts to matter.** With naive per-tensor INT4, analog training RMSE rises from 2.13 to 3.52 and SNN training RMSE from 2.55 to 2.93. With MSE clipping plus learned rounding, both stay at or slightly below FP32 training RMSE (analog 2.155, SNN 2.494).
4. **INT2 is unusable naively and workable with the strategy.**
   - Naive per-tensor ternary breaks both models: training RMSE is 13.5 for the SNN and 9.4 for analog.
   - Ternary fc1/fc2 with learned rounding, an INT8 readout and bias correction keeps training RMSE within about 0.8–0.9 pp of FP32 (SNN 3.48, analog 2.91).
   - 87% of the parameters are then 2-bit: the fc1 and fc2 weights, 576 of 665.
5. **The SNN is more sensitive to quantization than the analog model in spike terms.** Even when RMSE barely moves, 13–25% of layer-2 spikes flip at INT4/INT2. Its readout averages the pre-reset membrane voltage, which absorbs a lot of that.
6. **Validation RMSE falling below FP32 is not a real improvement.** This happens for SNN INT2 (5.37) and analog INT2 (5.56). Validation RMSE is a 4-rat statistic dominated by rat 6, which contributes 87% of the SNN's FP32 squared validation error and 82% of analog's. **Use training-rat RMSE (16 rats) as the cleaner signal of quantization damage**, and treat validation as a sanity check.

### Why the SNN's validation RMSE falls steadily in the naive plot
It is more specific than noise. The decline has a mechanism, but the mechanism makes the model less informative, not better:

- **Naive per-tensor quantization pulls the SNN's predictions toward the mean.**
  - Regressing the quantized predictions (minus target_mean) on the FP32 predictions gives slope 0.989 at INT8 and 0.783 at INT4 on the validation rats. On the training rats the slope is 0.945 at INT4.
  - At INT4, 21% of layer-2 spikes flip.
  - Per-tensor scales are set by the largest weights, so many small weights round to zero. The likely result is less spike-driven signal, leaving the output closer to bias + target_mean.
- **This validation set happens to reward shrinkage.** The FP32 SNN's two largest validation errors both point away from the mean: rat 6 is predicted too high (27.8 vs 17.4 actual) and rat 18 too low (15.1 vs 19.0). Pulling all predictions toward 17.4 shrinks both errors: at naive INT4, rat 6 goes from +10.4 to +9.2 and rat 18 from −3.9 to −2.6. Meanwhile rat 10 gets worse (−0.7 to +1.6).
- **Evidence that it is not a real improvement:**
  - Training RMSE gets **worse** at INT4 (2.55 to 2.93).
  - The correlation between prediction and truth on the validation rats **drops** (0.502 to 0.459).
  - The analog model shows no such effect: at INT4 its predictions shift upward overall (training bias +2.4 pp), which makes rat 6 worse.
- **Takeaway:** with a different 4-rat validation set this trend could just as easily go the other way. Don't read the naive INT4 SNN result as quantization helping.

---

## 5. Sanity check against the FPGA run

**There are no RMSE numbers in `FPGA_Project/`.** It contains only `skip8/config.json`, `model.py` and `weights.pt`.

**The FPGA checkpoint is not the same model as `snn_skip8`.**
- What matches: it is an SNN with the same 16 training rats, seed 42, gain and target_mean.
- What differs: its weights differ from `final_skip8_train_val/snn_skip8` by up to 0.050, so it was a separate training run.
- Its RMSE is therefore not a direct baseline for these quantized models.

**What the FPGA run does validate is the evaluation pipeline.** `fpga_real.json` holds the hardware's per-frame predictions for all 200 frames, which the hardware produced in Q20 fixed point, and `mcu_real.json` holds the MCU's. The script recomputes the FPGA checkpoint's RMSE with its own float pipeline and compares the two (`results/fpga_sanity_check.json`):

| | Train RMSE | Val RMSE |
|---|---|---|
| FPGA weights, this script's float pipeline | 2.0297 | 5.3074 |
| FPGA hardware (Q20), from `fpga_real.json` | 2.0299 | 5.3069 |
| MCU, from `mcu_real.json` | 2.0297 | 5.3074 |

The largest per-rat difference between the hardware and this script is 0.008 pp. This confirms that the tokens, labels, rat split, frame averaging and output scaling used here are the same as the deployed pipeline.

**Other baselines** for the unquantized models:
- `final_skip8_train_val/validation_summary.csv` is the one the script asserts against. It gives SNN validation RMSE 5.5428 and training 2.5539, analog validation 6.2296 and training 2.1291.
- `RF_experiment_CSVs/model_accuracy_summary.csv` uses a **different protocol**: 20-fold leave-one-rat-out across 5 seeds. It reports SNN 5.43 ± 0.58 pp and analog 5.04 ± 0.62 pp. These numbers are not comparable to the single 16/4 split used here.

---

## 6. Output files

```
Quantization/
  QuantizationAnalysis.py
  QUANTIZATION_NOTES.md                (this file)
  figures/naive_per_tensor.png
  figures/strategy_per_bitwidth.png
  results/naive_results.csv            metrics per variant (RMSE/MAE/bias for train and val, flip rates)
  results/strategy_results.csv
  results/per_rat_predictions.csv      prediction and error for every rat x variant
  results/fpga_sanity_check.json
  quantized_models/manifest.json       index of all 16 saved models plus the hyperparameters and provenance of the run
  quantized_models/<snn_skip8|analog_skip8>/<naive|strategy>_int<16|8|4|2>/
      config.json        original config plus a "quantization" block
      weights.pt         dequantized float32 state_dict (exactly codes * scale) plus the original gain/target_mean/split
      quant_params.npz   <tensor>_codes (int8 or int16), <tensor>_scale (float32; scalar or [rows,1]), <tensor>_bits
      quantization.json  full recipe (see below)
```

`quantization.json` contains, for each model:
- per tensor: bits, granularity, scale type, scales, Po2 exponents, MSE-clip α, rounding method, max code used, and mean error vs FP32;
- the exact bias-correction shifts subtracted;
- the rounding-optimization log (final loss, fraction of weights rounded differently from round-to-nearest);
- all hyperparameters;
- metrics and per-rat predictions;
- provenance: SHA-256 hashes of the script, the source weights/config and the labels CSV, plus library versions and the timestamp.

Loading one of the saved models:
```python
import importlib.util, torch, numpy as np
spec = importlib.util.spec_from_file_location("m", "final_skip8_train_val/snn_skip8/model.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
net, cfg = m.load_model("Quantization/quantized_models/snn_skip8/strategy_int4")
x = torch.tensor(np.stack([np.load(f"D:/.../tokens/float32/rat06_frame{i:02d}.npy") for i in range(10)]))
pp = cfg["target_mean"] + 10 * net(x)          # do NOT use predict_tokens(): tokens are already normalized
```
For hardware export, use the integer codes and scales in `quant_params.npz`. The Po2 exponents for the INT16 and bias tensors are in `quantization.json`.

---

## 7. Caveats and possible next steps
- **Weights only.** Quantizing activations and membranes, including anchoring the membrane grid to the 0.5 threshold, would bring the results closer to the real FPGA datapath. The deployed FPGA uses Q20 fixed point for the score.
- **Small validation set.** 4 rats is a very small validation set. For firmer conclusions, repeat this across the 20 leave-one-rat-out fold models if they are available (Google Drive `loocv_skip8_comparison`).
- **Labels are rounded.** They come from a transcribed CSV with 3 decimals. The effect on RMSE is under 0.001 pp.
- **Only one learned-rounding seed.** The rounding optimization ran with a single seed (0). Sensitivity to the seed and to hyperparameters (λ, iterations, loss weights) has not been tested.
