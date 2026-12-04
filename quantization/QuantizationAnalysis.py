"""Post-training weight quantization analysis for the Skip-8 analog and SNN models.

Produces (all under Quantization/)
  figures/naive_per_tensor.png        FP32 / INT16 / INT8 / INT4, naive per-tensor min-max
  figures/strategy_per_bitwidth.png   FP32 / INT16 / INT8 / INT4 / INT2, a tailored PTQ strategy per bit-width
  results/naive_results.csv, results/strategy_results.csv   per-variant metrics
  results/per_rat_predictions.csv     per-rat prediction / signed error for every variant
  results/fpga_sanity_check.json      pipeline check against the FPGA hardware run (fpga_real.json)
  quantized_models/<model>/<scheme>_int<b>/   every quantized model (see save_quantized_model)
  quantized_models/manifest.json      index of all saved models

Accuracy metric: per-rat RMSE in liver-fat percentage points (pp). A rat's prediction
is the mean over its 10 frames (same as validation_summary.csv). Validation rats come
from each model's config.json; the remaining (training) rats are the calibration set.

Only weights and biases are quantized (fake-quant: values snapped to the integer grid
times scale, arithmetic in float32). Nothing outside Quantization/ is written.
See QUANTIZATION_NOTES.md for a description of every strategy and the observed results.

Run with:  python.exe Quantization/QuantizationAnalysis.py
"""
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into the read-only model folders

import datetime
import hashlib
import importlib.util
import json
import math
import platform
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

torch.set_grad_enabled(False)

# --------------------------------------------------------------------------- paths
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
MODEL_DIRS = {
    "snn_skip8": PROJECT / "final_skip8_train_val" / "snn_skip8",
    "analog_skip8": PROJECT / "final_skip8_train_val" / "analog_skip8",
}
TOKENS_DIR = Path("D:/Stanford_Murine_Processed_RFData_SNNV2/skip8_V2.1_1127/tokens/float32")
LABELS_CSV = PROJECT / "RF_experiment_CSVs" / "heldout_rat_predictions.csv"
REPORTED_CSV = PROJECT / "final_skip8_train_val" / "validation_summary.csv"
FPGA_WEIGHTS = PROJECT / "FPGA_Project" / "skip8" / "weights.pt"
FPGA_CONFIG = PROJECT / "FPGA_Project" / "skip8" / "config.json"
FPGA_HW_JSON = PROJECT / "fpga_real.json"
FIG_DIR = HERE / "figures"
RES_DIR = HERE / "results"
QMODEL_DIR = HERE / "quantized_models"

FRAMES_PER_RAT = 10
BETA, THRESH = 0.875, 0.5
LAYERS = ["fc1", "fc2", "out", "skip"]  # skip has no bias
BIASES = ["fc1_b", "fc2_b", "out_b"]
SEED = 0

# All quantization hyperparameters. Copied verbatim into every saved model's quantization.json.
HP = {
    "seed": SEED,
    "grid": "symmetric, integer codes in [-qmax, qmax] with qmax = 2^(b-1)-1 (INT2 -> ternary {-1,0,1})",
    "minmax_scale": "s = max|w| / qmax",
    "po2_scale": "s = 2^ceil(log2(max|w| / qmax))  (Q-format; rescale = bit shift)",
    "mse_clip": {"alpha_grid_start": 0.2, "alpha_grid_stop": 1.0, "alpha_grid_points": 81,
                 "objective": "per output row: argmin_alpha ||w - Q(w; s = alpha*max|w|/qmax)||^2"},
    "soft_rounding": {"form": "w_q = s * clamp(floor(w/s) + h(V), -qmax, qmax); "
                              "h(V) = clamp(sigmoid(V)*(zeta-gamma)+gamma, 0, 1); final h -> (h >= 0.5)",
                      "zeta": 1.1, "gamma": -0.1, "init": "h(V0) = frac(w/s)",
                      "regularizer": "mean(1 - |2h-1|^beta)", "lambda": 0.01,
                      "beta_start": 20.0, "beta_end": 2.0, "beta_schedule": "cosine after warmup",
                      "warmup_frac": 0.2, "optimizer": "Adam", "lr": 0.01},
    "adaround_analog": {"iters_per_layer": 2000, "order": "fc1, fc2, out, skip (sequential)",
                        "loss": "mean((x_q W_hat^T - x_fp W^T)^2) / mean((x_fp W^T)^2) + lambda*reg; "
                                "x_q = inputs from the already-quantized upstream network"},
    "spike_guided_snn": {"iters": 1500, "optimized": "all rounded layers jointly, end-to-end through LIF dynamics",
                         "surrogate": "Heaviside forward, d/dv sigmoid(k*(v-0.5)) backward", "surrogate_k": 10.0,
                         "loss": "MSE(s1,s1_fp) + MSE(s2,s2_fp) + MSE(spike-count-rate L1) + MSE(spike-count-rate L2)"
                                 " + MSE(y,y_fp)/var(y_fp) + lambda*reg"},
    "bias_correction": "sequential fc1 -> fc2 -> readout; shift = mean over calibration frames and timesteps of "
                       "q_layer(input to quantized net) - fp_layer(input to FP net); bias -= shift; "
                       "readout shift (out + skip) absorbed into out.bias; corrected biases re-snapped to INT16 Po2",
}
ADAROUND_ITERS = HP["adaround_analog"]["iters_per_layer"]
SPIKE_ITERS = HP["spike_guided_snn"]["iters"]
LAMBDA = HP["soft_rounding"]["lambda"]
LR = HP["soft_rounding"]["lr"]
SURROGATE_K = HP["spike_guided_snn"]["surrogate_k"]

# Plot styling (reference categorical palette, slots 1 and 2; grey for reference curves)
COLORS = {"snn_skip8": "#257de0", "analog_skip8": "#f47230"}
NAMES = {"snn_skip8": "SNN", "analog_skip8": "Analog"}
GREY = "#9c9c9c"
TEXT, TEXT2 = "#191919", "#666666"


# --------------------------------------------------------------------------- loading
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_reference_model(folder):
    """Import model.py from the (read-only) model folder and load its checkpoint.
    Returns (module, net, config, params) with params keyed fc1_w, fc1_b, ..., skip_w."""
    spec = importlib.util.spec_from_file_location(f"model_{folder.name}", folder / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net, cfg = mod.load_model(folder)
    return mod, net, cfg, sd_to_params(net.state_dict())


def sd_to_params(sd):
    return {k.replace(".weight", "_w").replace(".bias", "_b"): v.detach().clone().float() for k, v in sd.items()}


def params_to_sd(p):
    return {k[:-2] + (".weight" if k.endswith("_w") else ".bias"): v.detach().clone().float() for k, v in p.items()}


def load_tokens():
    """All rats -> tensor [10, 16, 64] of pre-normalized tokens (gain + clip already applied)."""
    rats = {}
    for f in sorted(TOKENS_DIR.glob("rat*_frame*.npy")):
        rat = int(f.name[3:5])
        rats.setdefault(rat, []).append(np.load(f))
    out = {r: torch.tensor(np.stack(v), dtype=torch.float32) for r, v in rats.items()}
    for r, x in out.items():
        assert x.shape == (FRAMES_PER_RAT, 16, 64), (r, x.shape)
    return out


def load_labels():
    df = pd.read_csv(LABELS_CSV)
    return df.groupby("heldout_rat")["actual_pp"].first().to_dict()


# --------------------------------------------------------------------------- functional forward
def heaviside(v):
    return (v >= THRESH).float()


def surrogate_spike(v, k=SURROGATE_K):
    """Exact Heaviside forward, sigmoid-derivative backward (straight-through)."""
    soft = torch.sigmoid(k * (v - THRESH))
    return heaviside(v).detach() + soft - soft.detach()


def forward(p, x, kind, spike_fn=heaviside, record=False):
    """Mirror of Skip8SNN / Skip8Analog.forward using an explicit parameter dict.

    Returns the model score y (pp = target_mean + 10*y). With record=True also returns
    a dict of the per-timestep layer-1 / layer-2 activity and the mean layer-2 voltage.
    """
    n, T = x.shape[0], x.shape[1]
    m1 = x.new_zeros(n, 8)
    m2 = x.new_zeros(n, 8)
    vsum = x.new_zeros(n, 8)
    rec = {"a1": [], "a2": []} if record else None
    for t in range(T):
        v1 = BETA * m1 + x[:, t] @ p["fc1_w"].T + p["fc1_b"]
        if kind == "snn_skip8":
            h1 = spike_fn(v1)
            m1 = v1 - THRESH * h1
        else:
            h1 = torch.relu(v1)
            m1 = h1
        v2 = BETA * m2 + h1 @ p["fc2_w"].T + p["fc2_b"]
        if kind == "snn_skip8":
            a2 = spike_fn(v2)
            m2 = v2 - THRESH * a2
        else:
            a2 = torch.relu(v2)
            m2 = a2
        vsum = vsum + v2
        if record:
            rec["a1"].append(h1)  # layer-1 activity = input to fc2 (spikes or ReLU output)
            rec["a2"].append(a2)
    vmean = vsum / T
    y = (vmean @ p["out_w"].T + p["out_b"]).squeeze(-1) + (x.mean(1) @ p["skip_w"].T).squeeze(-1)
    if record:
        rec = {k: torch.stack(v, 1) for k, v in rec.items()}  # [n, T, 8]
        rec["vmean"] = vmean
        return y, rec
    return y


# --------------------------------------------------------------------------- evaluation
class Evaluator:
    def __init__(self, kind, cfg, tokens, labels):
        self.kind, self.cfg = kind, cfg
        self.val_rats = list(cfg["validation_rats"])
        self.train_rats = list(cfg["train_rats"])
        self.tokens, self.labels = tokens, labels
        self.all_x = torch.cat([tokens[r] for r in self.train_rats + self.val_rats])
        self.calib_x = torch.cat([tokens[r] for r in self.train_rats])

    def rat_pred(self, p, rat):
        y = forward(p, self.tokens[rat], self.kind)
        return float(self.cfg["target_mean"]) + 10.0 * y.mean().item()

    def per_rat(self, p):
        rows = []
        for split, rats in (("train", self.train_rats), ("val", self.val_rats)):
            for r in rats:
                pred = self.rat_pred(p, r)
                rows.append({"rat": r, "split": split, "actual_pp": self.labels[r],
                             "predicted_pp": pred, "error_pp": pred - self.labels[r]})
        return rows

    def metrics(self, p, p_fp=None):
        out = {}
        for split, rats in (("train", self.train_rats), ("val", self.val_rats)):
            e = np.array([self.rat_pred(p, r) - self.labels[r] for r in rats])
            out[f"{split}_rmse_pp"] = float(np.sqrt(np.mean(e ** 2)))
            out[f"{split}_mae_pp"] = float(np.mean(np.abs(e)))
            out[f"{split}_bias_pp"] = float(np.mean(e))
        if p_fp is not None:
            _, rq = forward(p, self.all_x, self.kind, record=True)
            _, rf = forward(p_fp, self.all_x, self.kind, record=True)
            flips = [((rq[k] > 0) != (rf[k] > 0)).float().mean().item() for k in ("a1", "a2")]
            out["activity_flip_rate_l1"], out["activity_flip_rate_l2"] = flips
        return out


# --------------------------------------------------------------------------- quantizer primitives
def qmax_of(bits):
    return 2 ** (bits - 1) - 1  # symmetric; INT2 -> {-1, 0, 1} (ternary)


def fake_quant(w, scale, bits):
    q = qmax_of(bits)
    return torch.clamp(torch.round(w / scale), -q, q) * scale


def per_tensor_scale(w, bits, po2=False):
    s = w.abs().max().clamp_min(1e-12) / qmax_of(bits)
    if po2:  # Q-format: scale = 2^-k, rescale becomes a bit shift
        s = torch.tensor(2.0 ** math.ceil(math.log2(s.item())))
    return s.reshape(())


def per_channel_scale(w, bits, alpha=None):
    """One scale per output neuron (row). alpha: optional [rows] clipping fractions of max|w|."""
    m = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    if alpha is not None:
        m = m * alpha.view(-1, 1)
    return m / qmax_of(bits)


def mse_clip_alpha(w, bits):
    """Per-row clipping fraction alpha minimizing ||w - Q(w)||^2."""
    c = HP["mse_clip"]
    grid = np.linspace(c["alpha_grid_start"], c["alpha_grid_stop"], c["alpha_grid_points"])
    alphas = []
    for row in w:
        m = row.abs().max().clamp_min(1e-12)
        errs = [((row - fake_quant(row, m * a / qmax_of(bits), bits)) ** 2).sum().item() for a in grid]
        alphas.append(grid[int(np.argmin(errs))])
    return torch.tensor(alphas, dtype=torch.float32)


def new_info():
    """Record of how every tensor was quantized; becomes quantization.json."""
    return {"tensors": {}, "bias_correction": None, "rounding_optimization": None}


def q_tensor(info, name, w, scale, bits, granularity, scale_type, clip_alpha=None):
    info["tensors"][name] = {"bits": bits, "granularity": granularity, "scale_type": scale_type,
                             "scale": scale.detach().clone(), "rounding": "nearest",
                             "clip_alpha": None if clip_alpha is None else clip_alpha.tolist()}
    return fake_quant(w, scale, bits)


def quantize_biases_po2_16(p, info):
    q = dict(p)
    for name in BIASES:
        q[name] = q_tensor(info, name, p[name], per_tensor_scale(p[name], 16, po2=True), 16, "per_tensor", "po2")
    return q


# --------------------------------------------------------------------------- bias correction
def bias_correct(p_fp, p_q, kind, calib_x, info):
    """Sequentially remove the mean output shift of fc1, fc2 and the final readout (see HP)."""
    p = dict(p_q)
    _, rf = forward(p_fp, calib_x, kind, record=True)
    x_flat = calib_x.reshape(-1, 64)

    # fc1: same input for both nets
    d1 = (x_flat @ p["fc1_w"].T + p["fc1_b"] - (x_flat @ p_fp["fc1_w"].T + p_fp["fc1_b"])).mean(0)
    p["fc1_b"] = p["fc1_b"] - d1

    # fc2: inputs are each network's own layer-1 activity
    _, rq = forward(p, calib_x, kind, record=True)
    hq, hf = rq["a1"].reshape(-1, 8), rf["a1"].reshape(-1, 8)
    d2 = (hq @ p["fc2_w"].T + p["fc2_b"] - (hf @ p_fp["fc2_w"].T + p_fp["fc2_b"])).mean(0)
    p["fc2_b"] = p["fc2_b"] - d2

    # readout: total model score shift (out + skip), absorbed into out.bias
    d3 = (forward(p, calib_x, kind) - forward(p_fp, calib_x, kind)).mean().reshape(1)
    p["out_b"] = p["out_b"] - d3
    info["bias_correction"] = {"fc1_b_shift_subtracted": d1.tolist(), "fc2_b_shift_subtracted": d2.tolist(),
                               "out_b_shift_subtracted": d3.tolist(),
                               "calibration_frames": int(calib_x.shape[0])}
    return quantize_biases_po2_16(p, info)


# --------------------------------------------------------------------------- AdaRound machinery
ZETA, GAMMA = HP["soft_rounding"]["zeta"], HP["soft_rounding"]["gamma"]


def rect_sigmoid(V):
    return torch.clamp(torch.sigmoid(V) * (ZETA - GAMMA) + GAMMA, 0.0, 1.0)


class SoftRound:
    """Learnable up/down rounding for a weight tensor on a fixed grid (AdaRound, Nagel et al. 2020)."""

    def __init__(self, w, scale, bits):
        self.scale, self.bits = scale, bits
        self.floor = torch.floor(w / scale)
        rest = (w / scale - self.floor).clamp(1e-4, 1 - 1e-4)
        # init so rect_sigmoid(V) == fractional part (i.e. starts at the unrounded weight)
        self.V = (-torch.log((ZETA - GAMMA) / (rest - GAMMA) - 1)).requires_grad_(True)

    def soft(self):
        q = qmax_of(self.bits)
        return torch.clamp(self.floor + rect_sigmoid(self.V), -q, q) * self.scale

    def hard(self):
        q = qmax_of(self.bits)
        return torch.clamp(self.floor + (rect_sigmoid(self.V) >= 0.5).float(), -q, q) * self.scale.detach()

    def reg(self, beta):
        return (1 - (2 * rect_sigmoid(self.V) - 1).abs().pow(beta)).mean()


def anneal_beta(it, iters):
    """Returns (beta, use_reg) for iteration it."""
    s = HP["soft_rounding"]
    warm, start, end = s["warmup_frac"], s["beta_start"], s["beta_end"]
    if it < warm * iters:
        return start, False
    frac = (it - warm * iters) / ((1 - warm) * iters)
    return end + 0.5 * (start - end) * (1 + math.cos(math.pi * frac)), True


def _optimize(rounders, loss_fn, iters):
    """Returns (hard weights, final loss of the hard weights without regularizer)."""
    with torch.enable_grad():
        opt = torch.optim.Adam([r.V for r in rounders.values()], lr=LR)
        for it in range(iters):
            beta, use_reg = anneal_beta(it, iters)
            loss = loss_fn({k: r.soft() for k, r in rounders.items()})
            if use_reg:
                loss = loss + LAMBDA * sum(r.reg(beta) for r in rounders.values())
            opt.zero_grad()
            loss.backward()
            opt.step()
    hard = {k: r.hard() for k, r in rounders.items()}
    return hard, float(loss_fn(hard))


def _flip_vs_nearest(w_fp, w_hard, scale, bits):
    return float((w_hard != fake_quant(w_fp, scale, bits)).float().mean())


def adaround_analog(p_fp, p_q, scales, bits, calib_x, layers, info):
    """Layer-wise AdaRound for the analog RNN, run sequentially so each layer sees the
    quantized upstream network's activations (see HP['adaround_analog'])."""
    kind = "analog_skip8"
    p = dict(p_q)
    _, rf = forward(p_fp, calib_x, kind, record=True)
    log = {}
    for name in layers:
        _, rq = forward(p, calib_x, kind, record=True)
        if name == "fc1":
            xin_q = xin_f = calib_x.reshape(-1, 64)
        elif name == "fc2":
            xin_q, xin_f = rq["a1"].reshape(-1, 8), rf["a1"].reshape(-1, 8)
        elif name == "out":
            xin_q, xin_f = rq["vmean"], rf["vmean"]
        else:  # skip
            xin_q = xin_f = calib_x.mean(1)
        target = xin_f @ p_fp[f"{name}_w"].T
        power = target.pow(2).mean().clamp_min(1e-12)
        r = SoftRound(p_fp[f"{name}_w"], scales[name], bits[name])

        def loss_fn(w, xin_q=xin_q, target=target, power=power, name=name):
            return (xin_q @ w[name].T - target).pow(2).mean() / power

        hard, final = _optimize({name: r}, loss_fn, ADAROUND_ITERS)
        p[f"{name}_w"] = hard[name]
        info["tensors"][f"{name}_w"]["rounding"] = "adaround"
        log[name] = {"final_normalized_recon_mse": final,
                     "frac_weights_rounded_differently_than_nearest":
                         _flip_vs_nearest(p_fp[f"{name}_w"], hard[name], scales[name], bits[name])}
    info["rounding_optimization"] = {"method": "adaround_layerwise", "layers": layers,
                                     "hyperparameters": {**HP["soft_rounding"], **HP["adaround_analog"]},
                                     "per_layer": log}
    return p


def spike_guided_round_snn(p_fp, p_q, scales, bits, calib_x, layers, info):
    """SNN-specific rounding: optimize all rounding variables jointly, end-to-end through the
    LIF dynamics (surrogate gradient), to reproduce the FP spike trains, per-neuron spike counts
    and the readout score rather than raw current MSE (see HP['spike_guided_snn'])."""
    kind = "snn_skip8"
    y_fp, rf = forward(p_fp, calib_x, kind, record=True)
    y_var = y_fp.var().clamp_min(1e-12)
    rounders = {n: SoftRound(p_fp[f"{n}_w"], scales[n], bits[n]) for n in layers}

    def build(ws):
        p = dict(p_q)
        for n, w in ws.items():
            p[f"{n}_w"] = w
        return p

    def loss_fn(ws):
        y, rq = forward(build(ws), calib_x, kind, spike_fn=surrogate_spike, record=True)
        spike = (rq["a1"] - rf["a1"]).pow(2).mean() + (rq["a2"] - rf["a2"]).pow(2).mean()
        count = (rq["a1"].mean(1) - rf["a1"].mean(1)).pow(2).mean() + \
                (rq["a2"].mean(1) - rf["a2"].mean(1)).pow(2).mean()
        out = (y - y_fp).pow(2).mean() / y_var
        return spike + count + out

    hard, final = _optimize(rounders, loss_fn, SPIKE_ITERS)
    for n in layers:
        info["tensors"][f"{n}_w"]["rounding"] = "spike_guided"
    info["rounding_optimization"] = {
        "method": "spike_guided_end_to_end", "layers": layers,
        "hyperparameters": {**HP["soft_rounding"], **HP["spike_guided_snn"]},
        "final_loss_hard_weights": final,
        "frac_weights_rounded_differently_than_nearest":
            {n: _flip_vs_nearest(p_fp[f"{n}_w"], hard[n], scales[n], bits[n]) for n in layers}}
    return build(hard)


def optimize_rounding(kind, p_fp, p_q, scales, bits, calib_x, layers, info):
    torch.manual_seed(SEED)
    if kind == "snn_skip8":
        return spike_guided_round_snn(p_fp, p_q, scales, bits, calib_x, layers, info)
    return adaround_analog(p_fp, p_q, scales, bits, calib_x, layers, info)


# --------------------------------------------------------------------------- schemes
# Every scheme: (kind, p_fp, calib_x) -> (quantized params, info)
def naive_per_tensor(kind, p_fp, calib_x, bits):
    """Uniform symmetric min-max per-tensor; weights AND biases at the same bit-width."""
    info = new_info()
    p = {k: q_tensor(info, k, v, per_tensor_scale(v, bits), bits, "per_tensor", "minmax") for k, v in p_fp.items()}
    return p, info


def strat_int16(kind, p_fp, calib_x):
    """Symmetric per-tensor power-of-two (Q-format) scaling, all tensors INT16."""
    info = new_info()
    p = {k: q_tensor(info, k, v, per_tensor_scale(v, 16, po2=True), 16, "per_tensor", "po2")
         for k, v in p_fp.items()}
    return p, info


def strat_int8(kind, p_fp, calib_x):
    """Symmetric per-channel (per-neuron) INT8 weights, INT16 Po2 biases, + bias correction."""
    info = new_info()
    p = quantize_biases_po2_16(p_fp, info)
    for n in LAYERS:
        w = p_fp[f"{n}_w"]
        p[f"{n}_w"] = q_tensor(info, f"{n}_w", w, per_channel_scale(w, 8), 8, "per_channel", "minmax")
    return bias_correct(p_fp, p, kind, calib_x, info), info


def _clipped_rounded(kind, p_fp, calib_x, bits, opt_layers):
    """Per-channel MSE-clipped scales at the given per-layer bit-widths, round-to-nearest start,
    then learned rounding on opt_layers, then bias correction."""
    info = new_info()
    p = quantize_biases_po2_16(p_fp, info)
    scales = {}
    for n in LAYERS:
        w = p_fp[f"{n}_w"]
        alpha = mse_clip_alpha(w, bits[n])
        scales[n] = per_channel_scale(w, bits[n], alpha)
        p[f"{n}_w"] = q_tensor(info, f"{n}_w", w, scales[n], bits[n], "per_channel", "mse_clip", alpha)
    p = optimize_rounding(kind, p_fp, p, scales, bits, calib_x, opt_layers, info)
    return bias_correct(p_fp, p, kind, calib_x, info), info


def strat_int4(kind, p_fp, calib_x):
    """Per-channel MSE clipping + AdaRound (analog) / spike-guided rounding (SNN), INT4 everywhere."""
    return _clipped_rounded(kind, p_fp, calib_x, {n: 4 for n in LAYERS}, LAYERS)


def strat_int2(kind, p_fp, calib_x):
    """Ternary per-channel fc1/fc2 with learned (spike-guided for SNN) rounding;
    mixed-precision readout: out and skip kept at INT8 per-channel."""
    bits = {"fc1": 2, "fc2": 2, "out": 8, "skip": 8}
    return _clipped_rounded(kind, p_fp, calib_x, bits, ["fc1", "fc2"])


STRATEGIES = [
    (16, "Per-tensor Po2\n(Q-format)", strat_int16),
    (8, "Per-channel\n+ bias corr.", strat_int8),
    (4, "Per-ch. MSE clip\n+ {rnd}", strat_int4),
    (2, "Ternary fc1/fc2\n+ {rnd}\n+ INT8 out/skip", strat_int2),
]


def strategy_label(label, kind):
    return label.format(rnd="spike-guided rnd." if kind == "snn_skip8" else "AdaRound")


# --------------------------------------------------------------------------- saving
def _jsonable(x):
    if isinstance(x, torch.Tensor):
        return x.tolist()
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def save_quantized_model(ref_mod, src_folder, cfg, ev, p_q, p_fp, info, scheme, bits, label, metrics, provenance):
    """Write one quantized model to quantized_models/<model>/<scheme>_int<bits>/:

    config.json          original config + a "quantization" block (so the ORIGINAL model.py's
                         load_model(<this folder>) works unchanged)
    weights.pt           {"state_dict": dequantized float32 weights (= codes * scale exactly), gain, ...}
    quant_params.npz     <tensor>_codes (int8/int16 integer codes), <tensor>_scale (float32; scalar for
                         per-tensor, [rows,1] for per-channel), <tensor>_bits
    quantization.json    full recipe: per-tensor bits / granularity / scale / Po2 exponent / clip alpha /
                         rounding method, bias-correction shifts, rounding-optimization log,
                         hyperparameters, metrics, provenance
    """
    kind = cfg["model"]
    out = QMODEL_DIR / kind / f"{scheme}_int{bits}"
    out.mkdir(parents=True, exist_ok=True)

    # integer codes + scales, verified to reproduce the dequantized weights exactly
    npz, tensor_meta = {}, {}
    for name, w in p_q.items():
        t = info["tensors"][name]
        scale, b = t["scale"], t["bits"]
        codes = torch.round(w / scale)
        assert (codes * scale - w).abs().max().item() <= 1e-6 * max(1.0, w.abs().max().item()), name
        assert codes.abs().max().item() <= qmax_of(b), name
        npz[f"{name}_codes"] = codes.numpy().astype(np.int8 if b <= 8 else np.int16)
        npz[f"{name}_scale"] = scale.numpy().astype(np.float32)
        npz[f"{name}_bits"] = np.array(b, dtype=np.int32)
        m = {k: v for k, v in t.items() if k != "scale"}
        m["scale"] = scale.flatten().tolist()
        if t["scale_type"] == "po2":
            m["po2_exponent"] = [int(round(math.log2(s))) for s in m["scale"]]
        m["shape"] = list(w.shape)
        m["max_abs_code_used"] = int(codes.abs().max().item())
        m["mean_abs_error_vs_fp32"] = float((w - p_fp[name]).abs().mean())
        tensor_meta[name] = m
    np.savez(out / "quant_params.npz", **npz)

    src_ckpt = torch.load(src_folder / "weights.pt", map_location="cpu", weights_only=True)
    ckpt = {k: v for k, v in src_ckpt.items() if k != "state_dict"}
    ckpt["state_dict"] = params_to_sd(p_q)
    ckpt["quantization"] = f"{scheme}_int{bits}"
    torch.save(ckpt, out / "weights.pt")

    new_cfg = dict(cfg)
    new_cfg["quantization"] = {"scheme": scheme, "nominal_bits": bits, "method": label,
                               "details": "quantization.json", "integer_codes": "quant_params.npz",
                               "fp32_source": str(src_folder)}
    (out / "config.json").write_text(json.dumps(new_cfg, indent=2))

    recipe = {
        "model": kind, "scheme": scheme, "nominal_bits": bits, "method": label,
        "description": {"naive": "Uniform symmetric min-max per-tensor; weights and biases at the same bit-width.",
                        "strategy": (STRATEGY_FN[bits].__doc__ or "").strip()}[scheme],
        "tensors": tensor_meta,
        "bias_correction": info["bias_correction"],
        "rounding_optimization": info["rounding_optimization"],
        "hyperparameters": HP,
        "metrics": metrics,
        "evaluation": {"metric": "per-rat RMSE/MAE/bias in pp; rat prediction = mean over 10 frames",
                       "prediction": "target_mean + 10 * model(tokens) (tokens already gain-divided and clipped)",
                       "train_rats": ev.train_rats, "validation_rats": ev.val_rats,
                       "calibration_rats": ev.train_rats if scheme == "strategy" and bits <= 8 else []},
        "per_rat": ev.per_rat(p_q),
        "provenance": provenance,
        "how_to_load": ["import importlib.util, torch",
                        f"spec = importlib.util.spec_from_file_location('m', r'{src_folder / 'model.py'}')",
                        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)",
                        f"net, cfg = m.load_model(r'{out}')",
                        "pp = cfg['target_mean'] + 10 * net(tokens)   # tokens from tokens/float32, NOT predict_tokens()"],
    }
    (out / "quantization.json").write_text(json.dumps(_jsonable(recipe), indent=2))

    # round-trip check: the ORIGINAL model.py loads the saved folder and reproduces our numbers
    net_q, _ = ref_mod.load_model(out)
    with torch.no_grad():
        y_saved = net_q(ev.all_x)
    assert torch.allclose(y_saved, forward(p_q, ev.all_x, kind), atol=1e-5), f"reload mismatch {out}"
    z = np.load(out / "quant_params.npz")
    for name, w in p_q.items():
        deq = torch.tensor(z[f"{name}_codes"].astype(np.float32)) * torch.tensor(z[f"{name}_scale"])
        assert torch.allclose(deq, w, atol=1e-7), f"npz mismatch {out} {name}"
    return out


STRATEGY_FN = {b: fn for b, _, fn in STRATEGIES}


# --------------------------------------------------------------------------- FPGA sanity check
def fpga_sanity_check(tokens, labels, snn_cfg):
    """The FPGA_Project/skip8 checkpoint is a DIFFERENT SNN (same 16 train rats, same seed, different
    weights) than final_skip8_train_val/snn_skip8. Its per-frame hardware outputs are in fpga_real.json.
    Recomputing its RMSE with this script's float pipeline and comparing to the hardware predictions
    validates the tokens, labels, rat split and metric used everywhere else."""
    if not (FPGA_WEIGHTS.exists() and FPGA_HW_JSON.exists()):
        return None
    fcfg = json.loads(FPGA_CONFIG.read_text())
    assert sorted(fcfg["train_rats"]) == sorted(snn_cfg["train_rats"])
    p = sd_to_params(torch.load(FPGA_WEIGHTS, map_location="cpu", weights_only=True)["state_dict"])
    ev = Evaluator("snn_skip8", snn_cfg, tokens, labels)
    hw = {}
    for f in json.loads(FPGA_HW_JSON.read_text())["frames"]:
        r = int(re.search(r"rat(\d+)_frame", f["input"]).group(1))
        hw.setdefault(r, []).append(f["predicted_target_percent"])
    res = {"fpga_weights_float_pipeline": ev.metrics(p)}
    for split, rats in (("train", ev.train_rats), ("val", ev.val_rats)):
        e = np.array([np.mean(hw[r]) - labels[r] for r in rats])
        res.setdefault("fpga_hardware_q20", {})[f"{split}_rmse_pp"] = float(np.sqrt(np.mean(e ** 2)))
        res["fpga_hardware_q20"][f"{split}_mae_pp"] = float(np.mean(np.abs(e)))
    res["max_rat_mean_diff_hw_vs_float_pp"] = max(abs(np.mean(hw[r]) - ev.rat_pred(p, r)) for r in hw)
    res["max_weight_diff_vs_snn_skip8"] = max(
        (p[k] - sd_to_params(torch.load(MODEL_DIRS["snn_skip8"] / "weights.pt", weights_only=True)["state_dict"])[k])
        .abs().max().item() for k in p)
    return res


# --------------------------------------------------------------------------- plotting
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def _line(ax, xs, ys, color, val, label=None, z=3):
    ax.plot(xs, ys, color=color, linewidth=2, linestyle="-" if val else "--",
            marker="o" if val else "s", markersize=7, markeredgecolor="white",
            markeredgewidth=1.5, label=label, zorder=z)


def plot_naive(df, path):
    order = ["FP32", "INT16", "INT8", "INT4"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    xs = np.arange(len(order))
    for kind in MODEL_DIRS:
        d = df[df.model == kind].set_index("precision").loc[order]
        for val in (True, False):
            col = "val_rmse_pp" if val else "train_rmse_pp"
            _line(ax, xs, d[col].values, COLORS[kind], val,
                  f"{NAMES[kind]} – {'validation' if val else 'train'} rats")
            ax.annotate(f"{NAMES[kind]} {'val' if val else 'train'}", (xs[-1], d[col].values[-1]),
                        xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax.set_xticks(xs, order)
    ax.set_xlim(-0.3, len(order) - 0.4)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Per-rat RMSE (pp liver fat)  ↓ better", color=TEXT)
    ax.set_xlabel("Weight / bias precision", color=TEXT)
    ax.set_title("Naive PTQ: symmetric per-tensor min-max (weights + biases)", color=TEXT, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_strategy(df_strat, df_naive, path):
    order = ["FP32", "INT16", "INT8", "INT4", "INT2"]
    xs = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150, sharey=True)
    for ax, kind in zip(axes, MODEL_DIRS):
        dn = df_naive[df_naive.model == kind].set_index("precision").loc[order]
        ds = df_strat[df_strat.model == kind].set_index("precision").loc[order]
        for val in (True, False):
            col = "val_rmse_pp" if val else "train_rmse_pp"
            _line(ax, xs, dn[col].values, GREY, val,
                  f"Naive per-tensor – {'val' if val else 'train'}", z=2)
            _line(ax, xs, ds[col].values, COLORS[kind], val,
                  f"Tailored strategy – {'val' if val else 'train'}")
        for x, v in zip(xs, ds["val_rmse_pp"].values):
            ax.annotate(f"{v:.2f}", (x, v), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=7.5, color=TEXT)
        ticks = ["FP32"] + [f"INT{b}\n{strategy_label(lbl, kind)}" for b, lbl, _ in STRATEGIES]
        ax.set_xticks(xs, ticks, fontsize=7)
        ax.set_xlim(-0.4, len(order) - 0.6)
        ax.set_title(f"{NAMES[kind]} Skip-8", color=TEXT, loc="left")
        _style(ax)
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    top = max(df_strat.val_rmse_pp.max(), df_strat.train_rmse_pp.max()) * 1.6
    naive_max = df_naive[df_naive.precision.isin(order)][["val_rmse_pp", "train_rmse_pp"]].values.max()
    axes[0].set_ylim(0, max(top, min(naive_max * 1.05, 4 * top)))
    axes[0].set_ylabel("Per-rat RMSE (pp liver fat)  ↓ better", color=TEXT)
    fig.suptitle("Per-bit-width PTQ strategies vs. naive per-tensor (biases INT16 Po2 in tailored schemes)",
                 color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    for d in (FIG_DIR, RES_DIR, QMODEL_DIR):
        d.mkdir(exist_ok=True)
    tokens, labels = load_tokens(), load_labels()
    reported = pd.read_csv(REPORTED_CSV).set_index("model")
    provenance_common = {
        "script": str(Path(__file__).resolve()), "script_sha256": sha256(__file__),
        "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "tokens_dir": str(TOKENS_DIR), "labels_csv": str(LABELS_CSV), "labels_csv_sha256": sha256(LABELS_CSV),
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "python_executable": sys.executable,
    }

    naive_rows, strat_rows, rat_rows, manifest = [], [], [], []
    for kind, folder in MODEL_DIRS.items():
        ref_mod, net, cfg, p_fp = load_reference_model(folder)
        ev = Evaluator(kind, cfg, tokens, labels)
        prov = {**provenance_common, "fp32_model_dir": str(folder),
                "fp32_weights_sha256": sha256(folder / "weights.pt"),
                "fp32_config_sha256": sha256(folder / "config.json")}

        # sanity: functional forward == reference model, FP32 matches reported validation RMSE
        with torch.no_grad():
            ref = net(ev.all_x)
        assert torch.allclose(forward(p_fp, ev.all_x, kind), ref, atol=1e-5), "forward mismatch"
        fp = ev.metrics(p_fp, p_fp)
        rep = float(reported.loc[kind, "validation_rmse_pp"])
        assert abs(fp["val_rmse_pp"] - rep) < 0.01, (kind, fp["val_rmse_pp"], rep)

        base = {"model": kind, "precision": "FP32", "bits": 32, "method": "float32 (no quantization)", **fp}
        naive_rows.append(base)
        strat_rows.append(base)
        rat_rows += [{"model": kind, "scheme": "fp32", "precision": "FP32", **r} for r in ev.per_rat(p_fp)]

        variants = [("naive", b, "naive per-tensor min-max",
                     lambda k, p, x, b=b: naive_per_tensor(k, p, x, b)) for b in (16, 8, 4, 2)]
        variants += [("strategy", b, strategy_label(lbl, kind).replace("\n", " "), fn) for b, lbl, fn in STRATEGIES]
        for scheme, bits, label, fn in variants:
            p_q, info = fn(kind, p_fp, ev.calib_x)
            m = ev.metrics(p_q, p_fp)
            row = {"model": kind, "precision": f"INT{bits}", "bits": bits, "method": label, **m}
            (naive_rows if scheme == "naive" else strat_rows).append(row)
            rat_rows += [{"model": kind, "scheme": scheme, "precision": f"INT{bits}", **r} for r in ev.per_rat(p_q)]
            out = save_quantized_model(ref_mod, folder, cfg, ev, p_q, p_fp, info, scheme, bits, label, m, prov)
            manifest.append({"model": kind, "scheme": scheme, "bits": bits, "method": label,
                             "path": str(out.relative_to(HERE)), "val_rmse_pp": m["val_rmse_pp"],
                             "train_rmse_pp": m["train_rmse_pp"]})
            print(f"  {kind:13s} {scheme:8s} INT{bits:<2d} {label:50s} "
                  f"val {m['val_rmse_pp']:.3f}  train {m['train_rmse_pp']:.3f}")

    (QMODEL_DIR / "manifest.json").write_text(json.dumps(
        {"generated_by": provenance_common, "hyperparameters": HP, "models": manifest}, indent=2))

    df_naive, df_strat = pd.DataFrame(naive_rows), pd.DataFrame(strat_rows)
    df_naive.to_csv(RES_DIR / "naive_results.csv", index=False)
    df_strat.to_csv(RES_DIR / "strategy_results.csv", index=False)
    pd.DataFrame(rat_rows).to_csv(RES_DIR / "per_rat_predictions.csv", index=False)
    plot_naive(df_naive, FIG_DIR / "naive_per_tensor.png")
    plot_strategy(df_strat, df_naive, FIG_DIR / "strategy_per_bitwidth.png")

    snn_cfg = json.loads((MODEL_DIRS["snn_skip8"] / "config.json").read_text())
    fpga = fpga_sanity_check(tokens, labels, snn_cfg)
    if fpga is not None:
        (RES_DIR / "fpga_sanity_check.json").write_text(json.dumps(fpga, indent=2))

    cols = ["model", "precision", "method", "val_rmse_pp", "train_rmse_pp", "val_mae_pp",
            "activity_flip_rate_l1", "activity_flip_rate_l2"]
    with pd.option_context("display.width", 220, "display.float_format", "{:.4f}".format):
        print("\nNaive per-tensor\n", df_naive[cols].to_string(index=False))
        print("\nTailored strategies\n", df_strat[cols].to_string(index=False))
    if fpga is not None:
        print("\nFPGA sanity check\n", json.dumps(fpga, indent=2))
    print(f"\nFigures -> {FIG_DIR}\nTables  -> {RES_DIR}\nModels  -> {QMODEL_DIR}")


if __name__ == "__main__":
    main()
