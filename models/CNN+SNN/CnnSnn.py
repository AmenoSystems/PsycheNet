"""
Single-channel CNN-SNN decoder for ds003626 (inner speech), hardware-matched.

Pipeline (matches the Methodology section):
  bipolar C3-CP5 -> input-referred noise -> analogue-chain emulation
  (1st-order 0.5 Hz high-pass, 2nd-order 70 Hz / Q=0.73 low-pass) -> resample to
  256 Hz -> causal band-pass -> epoch -> peak-to-peak rejection -> train-fold
  standardisation -> causal CNN -> stochastic rate encoding -> 2 LIF layers.

Protocols:
  within : subject-dependent, contiguous-block K-fold with purge gaps and a
           contiguous validation block carved from the training part.
  loso   : leave-one-subject-out (validation = next subject).

Usage:
  python cnn_snn_ds003626.py --audit                      # check condition codes first
  python cnn_snn_ds003626.py --inner-cond 1 --protocol within
"""
import argparse
import copy
import hashlib
import json
import time
from fractions import Fraction
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import snntorch as snn
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal, stats
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from snntorch import surrogate
from torch.utils.data import DataLoader, TensorDataset

mne.set_log_level("WARNING")

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
FS_OUT = 256
T = 640                                   # 2.5 s at 256 Hz
ACTION_TMIN, ACTION_TMAX = 1.0, 3.5       # verify against the trial timing
CLASS_EVENT_ID = {"Up": 31, "Down": 32, "Right": 33, "Left": 34}  # verify for your release
ID2NAME = {v: k for k, v in CLASS_EVENT_ID.items()}
CLASS_NAMES = ["Up", "Down", "Left", "Right"]                      # y = 0..3
PAIRS = [("Up", "Down"), ("Up", "Left"), ("Up", "Right"),
         ("Down", "Left"), ("Down", "Right"), ("Left", "Right")]
HP_HZ, LP_HZ, LP_Q = 0.5, 70.0, 0.73      # analogue chain (Table: front-end values)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class CausalConv1d(nn.Conv1d):
    """1D convolution padded on the left only (no access to future samples).
    causal=False gives symmetric padding, used only for the non-causal ablation."""

    def __init__(self, *args, causal=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.causal = causal
        self.total_pad = (self.kernel_size[0] - 1) * self.dilation[0]

    def forward(self, x):
        p = self.total_pad
        pad = (p, 0) if self.causal else (p // 2, p - p // 2)
        return super().forward(F.pad(x, pad))


class CNN_SNN(nn.Module):
    def __init__(self, num_classes=4, vth2=0.7, width=64, hidden=32, causal=True):
        super().__init__()
        self.cnn = nn.Sequential(
            CausalConv1d(1, width, 15, causal=causal), nn.ReLU(),
            CausalConv1d(width, width, 7, causal=causal), nn.ReLU(),
            CausalConv1d(width, width, 3, causal=causal),   # no ReLU: the sigmoid follows
        )
        grad = surrogate.atan(alpha=2.0)
        self.fc1 = nn.Linear(width, hidden)
        self.lif1 = snn.Leaky(beta=0.6, threshold=0.6, spike_grad=grad,
                              reset_mechanism="zero")
        self.fc2 = nn.Linear(hidden, num_classes)
        self.lif2 = snn.Leaky(beta=1.0, threshold=vth2, spike_grad=grad,
                              reset_mechanism="zero")

    def forward(self, x, generator=None):         # x: (B, 1, T)
        probs = torch.sigmoid(self.cnn(x))        # (B, 64, T) in (0, 1)
        spikes = torch.bernoulli(probs.detach(), generator=generator)
        s_in = probs + (spikes - probs).detach()  # straight-through estimator
        mem1, mem2 = self.lif1.init_leaky(), self.lif2.init_leaky()
        rec = []
        for t in range(s_in.size(-1)):
            spk1, mem1 = self.lif1(self.fc1(s_in[:, :, t]), mem1)
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            rec.append(spk2)
        rec = torch.stack(rec)                    # (T, B, K)
        return rec.mean(0), rec                   # firing rates, spike record


def make_optimizer(model):
    w = lambda ps: [p for p in ps if p.ndim > 1]
    b = lambda ps: [p for p in ps if p.ndim <= 1]
    cnn = list(model.cnn.parameters())
    snn_ = list(model.fc1.parameters()) + list(model.fc2.parameters())
    return torch.optim.AdamW([
        {"params": w(cnn), "lr": 3e-4, "weight_decay": 5e-5},
        {"params": b(cnn), "lr": 3e-4, "weight_decay": 0.0},
        {"params": w(snn_), "lr": 2e-4, "weight_decay": 5e-5},
        {"params": b(snn_), "lr": 2e-4, "weight_decay": 0.0},
    ])


# --------------------------------------------------------------------------
# Hardware-matched signal chain
# --------------------------------------------------------------------------
def analog_chain(x_volts, fs, noise_uv, rng):
    """Input-referred white noise, then the analogue front-end response.
    Applied causally at the native sampling rate. The low-pass uses a plain
    bilinear transform (no pre-warping); at fs >= 1 kHz the warping is negligible."""
    x = x_volts.astype(np.float64)
    if noise_uv > 0:
        x = x + rng.normal(0.0, noise_uv * 1e-6, size=x.shape)
    sos_hp = signal.butter(1, HP_HZ, "highpass", fs=fs, output="sos")
    w0 = 2 * np.pi * LP_HZ
    b, a = signal.bilinear([w0 ** 2], [1.0, w0 / LP_Q, w0 ** 2], fs=fs)
    sos_lp = signal.tf2sos(b, a)
    return signal.sosfilt(sos_lp, signal.sosfilt(sos_hp, x))


def resample_to_out(x, fs):
    if abs(fs - FS_OUT) < 1e-6:
        return x
    frac = Fraction(FS_OUT, int(round(fs))).limit_denominator(1000)
    return signal.resample_poly(x, frac.numerator, frac.denominator)


def causal_bandpass(x, band):
    # scipy's N is the prototype order, so a band-pass of N=2 is 4th order overall
    sos = signal.butter(2, band, "bandpass", fs=FS_OUT, output="sos")
    x = signal.sosfilt(sos, x)
    if band[1] > 45:                           # notch only for wide-band settings
        b, a = signal.iirnotch(50.0, 30.0, fs=FS_OUT)
        x = signal.lfilter(b, a, x)
    return x


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def locate(raw, name):
    """Index of an electrode: exact name, else nearest BioSemi-128 site."""
    if name in raw.ch_names:
        return raw.ch_names.index(name), name, 0.0
    bio = mne.channels.make_standard_montage("biosemi128").get_positions()["ch_pos"]
    tgt = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"][name]
    cands = [n for n in bio if n in raw.ch_names]
    d = np.array([np.linalg.norm(np.asarray(bio[n]) - np.asarray(tgt)) for n in cands])
    j = int(d.argmin())
    return raw.ch_names.index(cands[j]), cands[j], float(d[j])


def read_condition(path, n_events):
    df = pd.read_pickle(path)
    if not hasattr(df, "columns"):
        raise TypeError(f"{path} is not a DataFrame; inspect it and adapt read_condition().")
    col = next((c for c in df.columns if "cond" in str(c).lower()), None)
    if col is None:
        raise ValueError(f"No condition column in {path}: {list(df.columns)}")
    if len(df) != n_events:
        raise RuntimeError(f"{path}: {len(df)} rows vs {n_events} class events")
    return df[col]


def inner_mask(cond, inner_cond):
    if cond.dtype == object:
        mask = cond.astype(str).str.contains("inner", case=False, na=False).to_numpy()
    else:
        if inner_cond is None:
            raise ValueError("Numeric condition codes: run --audit, then pass --inner-cond.")
        mask = cond.to_numpy() == inner_cond
    if not mask.any():
        raise ValueError(f"No inner-speech trials found; values: {cond.unique()}")
    return mask


def load_session(root, sub, ses, cfg):
    sid, ssid = f"sub-{sub:02d}", f"ses-{ses:02d}"
    bdf = root / sid / ssid / "eeg" / f"{sid}_{ssid}_task-innerspeech_eeg.bdf"
    dat = root / "derivatives" / sid / ssid / f"{sid}_{ssid}_events.dat"
    if not bdf.exists():
        return None
    if not dat.exists():
        raise FileNotFoundError(dat)           # never fall back to unfiltered conditions

    raw = mne.io.read_raw_bdf(bdf, preload=False, verbose="WARNING")
    fs = raw.info["sfreq"]
    find_kw = dict(min_duration=0.002) if (sub == 10 and ses == 1) else {}
    events = mne.find_events(raw, initial_event=True, consecutive=True, **find_kw)
    events = events[np.isin(events[:, 2], list(CLASS_EVENT_ID.values()))]

    mask = inner_mask(read_condition(dat, len(events)), cfg.inner_cond)
    events = events[mask]
    y = np.array([CLASS_NAMES.index(ID2NAME[c]) for c in events[:, 2]], dtype=np.int64)

    i3, n3, d3 = locate(raw, "C3")
    i5, n5, d5 = locate(raw, "CP5")
    assert i3 != i5, "C3 and CP5 mapped to the same electrode"
    assert max(d3, d5) < 0.03, f"nearest-electrode mapping too far: {d3:.3f}, {d5:.3f} m"
    x = raw.get_data(picks=[i3, i5])
    bip = x[0] - x[1]

    rng = np.random.default_rng([cfg.noise_seed, sub, ses])
    sig = analog_chain(bip, fs, cfg.noise_uv, rng)
    sig = resample_to_out(sig, fs)
    sig = causal_bandpass(sig, cfg.band) * 1e6                      # microvolts

    onsets = np.round(events[:, 0] * FS_OUT / fs).astype(int)
    start = onsets + int(round(ACTION_TMIN * FS_OUT))
    inside = (start >= 0) & (start + T <= len(sig))
    start, y = start[inside], y[inside]
    X = np.stack([sig[s:s + T] for s in start])[:, None, :].astype(np.float32)

    n0, rejected = len(X), 0
    if cfg.ptp_uv is not None:
        ok = (X.max(-1) - X.min(-1)).ravel() <= cfg.ptp_uv
        rejected = int((~ok).sum())
        X, y = X[ok], y[ok]
    print(f"  {sid} {ssid}: fs={fs:.0f} Hz, {n3}/{n5} (d={d3*100:.1f}/{d5*100:.1f} cm), "
          f"inner={n0}, dropped_edge={int((~inside).sum())}, rejected={rejected}")
    return X, y


def cfg_key(cfg):
    blob = json.dumps(dict(band=list(cfg.band), noise=cfg.noise_uv, seed=cfg.noise_seed,
                           ptp=cfg.ptp_uv, inner=cfg.inner_cond, fs=FS_OUT, T=T,
                           t=[ACTION_TMIN, ACTION_TMAX], hp=HP_HZ, lp=LP_HZ, q=LP_Q),
                      sort_keys=True)
    return hashlib.md5(blob.encode()).hexdigest()[:10]


def load_subject(root, sub, cfg):
    cache = Path(cfg.cache) / f"sub-{sub:02d}_{cfg_key(cfg)}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["X"], d["y"]
    parts = [load_session(root, sub, ses, cfg) for ses in (1, 2, 3)]
    parts = [p for p in parts if p is not None]
    if not parts:
        raise FileNotFoundError(f"No sessions found for sub-{sub:02d}")
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, y=y)
    return X, y


# --------------------------------------------------------------------------
# Audit of condition codes (run once; see the dataset-pitfall papers)
# --------------------------------------------------------------------------
def audit(root, subs):
    rows = []
    for sub in subs:
        for ses in (1, 2, 3):
            sid, ssid = f"sub-{sub:02d}", f"ses-{ses:02d}"
            bdf = root / sid / ssid / "eeg" / f"{sid}_{ssid}_task-innerspeech_eeg.bdf"
            dat = root / "derivatives" / sid / ssid / f"{sid}_{ssid}_events.dat"
            if not (bdf.exists() and dat.exists()):
                continue
            raw = mne.io.read_raw_bdf(bdf, preload=False, verbose="WARNING")
            fs = raw.info["sfreq"]
            find_kw = dict(min_duration=0.002) if (sub == 10 and ses == 1) else {}
            ev = mne.find_events(raw, initial_event=True, consecutive=True, **find_kw)
            ev = ev[np.isin(ev[:, 2], list(CLASS_EVENT_ID.values()))]
            cond = read_condition(dat, len(ev)).to_numpy()
            exg = [i for i, n in enumerate(raw.ch_names) if n.startswith("EXG")]
            hi = min(100.0, 0.45 * fs)
            sos = signal.butter(4, [30, hi], "bandpass", fs=fs, output="sos")
            emg = signal.sosfiltfilt(sos, raw.get_data(picks=exg), axis=1)
            a, b = int(ACTION_TMIN * fs), int(ACTION_TMAX * fs)
            for e, c in zip(ev, cond):
                p = np.log10((emg[:, e[0] + a:e[0] + b] ** 2).mean() + 1e-30)
                rows.append((sub, ses, c, e[2], p))
    df = pd.DataFrame(rows, columns=["sub", "ses", "cond", "class_id", "log_emg"])
    print(df.groupby("cond").agg(n=("log_emg", "size"), mean_log_emg=("log_emg", "mean")))
    print("\nPronounced speech should have the highest EMG power. Inner speech is the code "
          "whose EMG matches the quiet conditions (with visualised). The dataset-pitfall "
          "audit reports 2,236 inner trials in total; compare. Also check class_id counts:")
    print(df.groupby(["cond", "class_id"]).size().unstack(fill_value=0))


# --------------------------------------------------------------------------
# Folds, prediction, metrics
# --------------------------------------------------------------------------
def block_folds(n, k=5, gap=5, val_frac=0.15):
    """Contiguous test blocks; `gap` trials purged around each test block and
    between train and validation to limit temporal-autocorrelation leakage."""
    edges = np.linspace(0, n, k + 1).astype(int)
    for i in range(k):
        te = np.arange(edges[i], edges[i + 1])
        lo, hi = edges[i] - gap, edges[i + 1] + gap
        rest = np.array([j for j in range(n) if j < lo or j >= hi])
        n_val = max(1, int(round(val_frac * len(rest))))
        va = rest[-n_val:]
        tr = rest[:max(0, len(rest) - n_val - gap)]
        yield tr, va, te


def binom_threshold(n, chance):
    """Smallest accuracy (%) that is significant at one-sided alpha = 0.05."""
    k = int(stats.binom.ppf(0.95, n, chance)) + 1
    return 100.0 * k / n


@torch.no_grad()
def predict_rates(model, X, device, n_draws, seed, bs=64):
    """Deterministic evaluation: seeded Bernoulli draws, averaged over n_draws."""
    model.eval()
    gen = torch.Generator(device=device)
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(device)
        acc = 0
        for d in range(n_draws):
            gen.manual_seed(seed * 100003 + i * 31 + d)
            r, _ = model(xb, generator=gen)
            acc = acc + r
        out.append(acc / n_draws)
    return torch.cat(out)


def decide(rates, seed):
    """argmax with seeded random tie-breaking (avoids a bias towards class 0)."""
    g = torch.Generator().manual_seed(seed)
    jitter = 1e-7 * torch.rand(rates.shape, generator=g)
    return (rates.detach().cpu() + jitter).argmax(1).numpy()


def run_fold(Xtr, ytr, Xva, yva, Xte, yte, K, cfg, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if cfg.shuffle_labels:                                    # negative control
        ytr = np.random.default_rng(seed).permutation(ytr)

    mu, sd = float(Xtr.mean()), float(Xtr.std()) + 1e-6       # training fold only
    prep = lambda a: torch.from_numpy(((a - mu) / sd).astype(np.float32))
    xtr, xva, xte = prep(Xtr), prep(Xva), prep(Xte)
    ytr_t = torch.from_numpy(ytr).long()
    yva_t = torch.from_numpy(yva).long().to(device)

    loader = DataLoader(TensorDataset(xtr, ytr_t), batch_size=cfg.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = CNN_SNN(K, vth2=cfg.vth2, width=cfg.width, hidden=cfg.hidden,
                    causal=not cfg.noncausal).to(device)
    opt = make_optimizer(model)

    best_loss, best_state, best_epoch, bad = float("inf"), None, 0, 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            rates, _ = model(xb)
            loss = F.cross_entropy(cfg.gamma * rates, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        va_rates = predict_rates(model, xva, device, cfg.val_draws, seed)
        va_loss = F.cross_entropy(cfg.gamma * va_rates, yva_t).item()
        if va_loss < best_loss - 1e-4:
            best_loss, best_epoch, bad = va_loss, epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    model.load_state_dict(best_state)                         # validation-selected checkpoint
    te_rates = predict_rates(model, xte, device, cfg.test_draws, seed).cpu()
    return te_rates, best_epoch


def pooled_metrics(rates, y, seed, K):
    pred = decide(rates, seed)
    n = len(y)
    acc = 100.0 * float((pred == y).mean())
    chance = 1.0 / K
    p = float(stats.binomtest(int((pred == y).sum()), n, chance, alternative="greater").pvalue)
    return dict(n_test=n, acc=acc,
                bacc=100.0 * balanced_accuracy_score(y, pred),
                f1m=100.0 * f1_score(y, pred, average="macro"),
                kappa=cohen_kappa_score(y, pred),
                silent=float((rates.sum(1) == 0).float().mean()),
                thr95=binom_threshold(n, chance), p_binom=p)


def pairwise(rates, y, seed):
    rng = np.random.default_rng(seed)
    r = rates.numpy()
    out = {}
    for a, b in PAIRS:
        ia, ib = CLASS_NAMES.index(a), CLASS_NAMES.index(b)
        sel = np.isin(y, [ia, ib])
        ra, rb = r[sel, ia], r[sel, ib]
        tie = rng.integers(0, 2, sel.sum())
        pred = np.where(rb > ra, 1, np.where(rb < ra, 0, tie))
        out[f"{a}/{b}"] = 100.0 * balanced_accuracy_score((y[sel] == ib).astype(int), pred)
    return out


# --------------------------------------------------------------------------
# Experiment driver
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(
        "/home/execphantasmagoria/University/proj-PsycheProcessor/PsycheNet/data/ds003626"))
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("results.csv"))
    ap.add_argument("--protocol", choices=["within", "loso"], default="within")
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--band", type=float, nargs=2, default=[0.5, 40.0])
    ap.add_argument("--noise-uv", type=float, default=0.0, help="input-referred noise RMS (uV); set from bench")
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--ptp-uv", type=float, default=None, help="peak-to-peak rejection threshold (uV)")
    ap.add_argument("--inner-cond", type=int, default=None, help="numeric code of inner speech (from --audit)")
    ap.add_argument("--vth2", type=float, default=0.7, choices=[0.2, 0.7])
    ap.add_argument("--gamma", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=64, help="CNN filters (32 = reduced variant)")
    ap.add_argument("--hidden", type=int, default=32, help="hidden LIF neurons (16 = reduced variant)")
    ap.add_argument("--noncausal", action="store_true", help="ablation: symmetric padding")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=350)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--val-draws", type=int, default=3)
    ap.add_argument("--test-draws", type=int, default=5)
    ap.add_argument("--shuffle-labels", action="store_true", help="negative control: should give chance")
    ap.add_argument("--audit", action="store_true")
    cfg = ap.parse_args()

    if cfg.audit:
        audit(cfg.root, cfg.subjects)
        return
    if cfg.ptp_uv is None:
        print("WARNING: amplitude rejection is disabled (--ptp-uv not set).")
    if cfg.noise_uv == 0:
        print("WARNING: no input-referred noise is added (--noise-uv=0).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K = len(CLASS_NAMES)
    print(f"Loading {len(cfg.subjects)} subjects (cfg {cfg_key(cfg)}), device={device}")
    data = {s: load_subject(cfg.root, s, cfg) for s in cfg.subjects}
    for s, (X, y) in data.items():
        print(f"  sub-{s:02d}: {len(y)} trials, class counts {np.bincount(y, minlength=K).tolist()}")

    rows = []
    for seed in range(cfg.seeds):
        for i, s in enumerate(cfg.subjects):
            t0 = time.time()
            rates_all, y_all, best_epochs = [], [], []
            if cfg.protocol == "within":
                X, y = data[s]
                for tr, va, te in block_folds(len(y), cfg.folds):
                    r, be = run_fold(X[tr], y[tr], X[va], y[va], X[te], y[te], K, cfg, seed, device)
                    rates_all.append(r); y_all.append(y[te]); best_epochs.append(be)
            else:                                                   # leave-one-subject-out
                subs = cfg.subjects
                v = subs[(i + 1) % len(subs)]
                tr_s = [t for t in subs if t not in (s, v)]
                Xtr = np.concatenate([data[t][0] for t in tr_s]); ytr = np.concatenate([data[t][1] for t in tr_s])
                r, be = run_fold(Xtr, ytr, data[v][0], data[v][1], data[s][0], data[s][1],
                                 K, cfg, seed, device)
                rates_all.append(r); y_all.append(data[s][1]); best_epochs.append(be)

            rates, y_true = torch.cat(rates_all), np.concatenate(y_all)
            m = pooled_metrics(rates, y_true, seed, K)
            m.update(pairwise(rates, y_true, seed))
            m.update(protocol=cfg.protocol, subject=s, seed=seed,
                     best_epoch=float(np.mean(best_epochs)), shuffled=cfg.shuffle_labels,
                     vth2=cfg.vth2, width=cfg.width, hidden=cfg.hidden, causal=not cfg.noncausal,
                     band=f"{cfg.band[0]}-{cfg.band[1]}", noise_uv=cfg.noise_uv)
            rows.append(m)
            print(f"seed {seed} sub-{s:02d} | n={m['n_test']} acc={m['acc']:.1f}% "
                  f"(thr95 {m['thr95']:.1f}%, p={m['p_binom']:.3f}) bacc={m['bacc']:.1f}% "
                  f"silent={m['silent']:.2f} | {time.time() - t0:.0f}s")
            pd.DataFrame(rows).to_csv(cfg.out, index=False)         # save as we go

    df = pd.DataFrame(rows)
    per_sub = df.groupby("subject")["acc"].mean()
    chance = 100.0 / K
    print(f"\n=== {cfg.protocol}: mean acc over subjects {per_sub.mean():.2f}% "
          f"(SD {per_sub.std():.2f}), chance {chance:.1f}%")
    seed_means = df.groupby("seed")["acc"].mean()
    print(f"    seed-to-seed SD of the subject-mean: {seed_means.std():.2f} pp")
    if len(per_sub) >= 6:
        w = stats.wilcoxon(per_sub - chance, alternative="greater")
        print(f"    one-sided Wilcoxon vs chance across subjects: p = {w.pvalue:.4f}")
    print(f"    fraction of (subject, seed) runs above their binomial threshold: "
          f"{(df['acc'] >= df['thr95']).mean():.2f}")


if __name__ == "__main__":
    main()