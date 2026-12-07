"""
Canonical, browser-parity DSP extractor shared between Python training and TypeScript inference.
Operates on 16 kHz mono float32 audio and precomputed YAMNet 64-bin Log-Mel spectrogram + STFT magnitudes.
"""
import numpy as np


def compute_canonical_dsp(y: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Extract 44 deterministic, zero-skew bioacoustic features matching src/audio/dsp.ts."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) < 400:
        y = np.pad(y, (0, 400 - len(y)))
    y = y - float(np.mean(y))
    dur = float(len(y)) / float(sr)

    frame_len = 400
    hop_len = 160
    fft_len = 512

    # Periodic Hann window matching tf.signal.stft / YAMNet
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(frame_len, dtype=np.float32) / frame_len)).astype(np.float32)

    n_frames = 1 + max(0, (len(y) - frame_len) // hop_len)
    freqs = np.fft.rfftfreq(fft_len, d=1.0 / sr).astype(np.float32)

    rms_list = np.zeros(n_frames, dtype=np.float32)
    zcr_list = np.zeros(n_frames, dtype=np.float32)
    cent_list = np.zeros(n_frames, dtype=np.float32)
    bw_list = np.zeros(n_frames, dtype=np.float32)
    roll_list = np.zeros(n_frames, dtype=np.float32)
    flat_list = np.zeros(n_frames, dtype=np.float32)
    mags = np.zeros((n_frames, fft_len // 2 + 1), dtype=np.float32)

    for i in range(n_frames):
        s = i * hop_len
        frame = y[s : s + frame_len]
        rms_list[i] = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        signs = frame[:-1] * frame[1:] < 0
        zcr_list[i] = float(np.mean(signs))

        wframe = np.zeros(fft_len, dtype=np.float32)
        wframe[:frame_len] = frame * win
        mag = np.abs(np.fft.rfft(wframe)).astype(np.float32)
        mags[i] = mag

        mag_sum = float(np.sum(mag)) + 1e-8
        cent = float(np.sum(freqs * mag) / mag_sum)
        cent_list[i] = cent
        bw_list[i] = float(np.sqrt(np.sum(((freqs - cent) ** 2) * mag) / mag_sum))

        # 85% spectral rolloff
        cum = np.cumsum(mag)
        idx85 = int(np.searchsorted(cum, 0.85 * cum[-1]))
        roll_list[i] = float(freqs[min(idx85, len(freqs) - 1)])

        # Spectral flatness (geometric / arithmetic mean of power)
        pow_spec = mag * mag + 1e-12
        geom = float(np.exp(np.mean(np.log(pow_spec))))
        arith = float(np.mean(pow_spec))
        flat_list[i] = geom / arith

    # 16-coeff DCT-II MFCC proxy over 32 log-energy spectral bands (fast, exact JS parity)
    n_bands = 32
    band_edges = np.linspace(0, len(freqs) - 1, n_bands + 1, dtype=np.int32)
    band_energies = np.zeros((n_frames, n_bands), dtype=np.float32)
    for b in range(n_bands):
        a, c = int(band_edges[b]), max(int(band_edges[b]) + 1, int(band_edges[b + 1]))
        band_energies[:, b] = np.log(np.mean(mags[:, a:c] ** 2, axis=1) + 1e-6)
    # DCT-II
    k_idx = np.arange(12, dtype=np.float32)[:, None]
    n_idx = np.arange(n_bands, dtype=np.float32)[None, :]
    dct_mat = np.cos(np.pi / n_bands * (n_idx + 0.5) * k_idx).astype(np.float32)
    mfcc = band_energies @ dct_mat.T  # [n_frames, 12]

    # Simple YIN-style autocorrelation F0 estimation on 1024-sample frames (hop 320 -> 20ms)
    f0_vals = []
    harm_ratios = []
    f0_frame_len = 1024
    f0_hop = 320
    min_lag = int(sr / 1400)  # 11 samples (~1454 Hz)
    max_lag = int(sr / 85)    # 188 samples (~85 Hz)
    rms_thresh = max(float(np.mean(rms_list)) * 0.35, 0.003)

    for s in range(0, max(1, len(y) - f0_frame_len + 1), f0_hop):
        seg = y[s : s + f0_frame_len]
        if len(seg) < f0_frame_len:
            break
        seg_rms = float(np.sqrt(np.mean(seg * seg)))
        if seg_rms < rms_thresh:
            continue
        seg = seg - float(np.mean(seg))
        ac = np.correlate(seg, seg, mode="full")[f0_frame_len - 1 :]
        if ac[0] <= 1e-9:
            continue
        ac_norm = ac / ac[0]
        sub = ac_norm[min_lag : min(max_lag, len(ac_norm))]
        if len(sub) == 0:
            continue
        best_idx = int(np.argmax(sub))
        peak_val = float(sub[best_idx])
        harm_ratios.append(max(0.0, peak_val))
        if peak_val > 0.35:
            lag = min_lag + best_idx
            f0_vals.append(float(sr) / float(lag))

    if len(f0_vals) >= 2:
        f0_arr = np.asarray(f0_vals, dtype=np.float32)
        f0_mean = float(np.mean(f0_arr))
        f0_std = float(np.std(f0_arr))
        f0_min = float(np.min(f0_arr))
        f0_max = float(np.max(f0_arr))
        x = np.arange(len(f0_arr), dtype=np.float32)
        xm, ym_f = float(np.mean(x)), f0_mean
        denom = float(np.sum((x - xm) ** 2)) + 1e-8
        f0_slope = float(np.sum((x - xm) * (f0_arr - ym_f)) / denom)
        voiced_frac = float(len(f0_arr)) / float(max(1, (len(y) - f0_frame_len) // f0_hop + 1))
    else:
        f0_mean = f0_std = f0_min = f0_max = f0_slope = voiced_frac = 0.0

    hnr_mean = float(np.mean(harm_ratios)) if harm_ratios else 0.0

    # 20-55 Hz purr envelope modulation ratio
    env = np.abs(y)
    step = 16
    n_ds = len(env) // step
    if n_ds >= 64:
        env_ds = env[: n_ds * step].reshape(n_ds, step).mean(axis=1)
        env_ds = env_ds - np.mean(env_ds)
        env_spec = np.abs(np.fft.rfft(env_ds)) ** 2
        efreqs = np.fft.rfftfreq(len(env_ds), d=step / float(sr))
        purr_e = float(np.sum(env_spec[(efreqs >= 20.0) & (efreqs <= 55.0)]))
        tot_e = float(np.sum(env_spec[(efreqs >= 5.0) & (efreqs <= 120.0)]) + 1e-8)
        purr_ratio = purr_e / tot_e
    else:
        purr_ratio = 0.0

    vec = np.concatenate([
        np.array([
            dur,
            float(np.mean(rms_list)),
            float(np.std(rms_list)),
            float(np.max(rms_list)),
            float(np.mean(zcr_list)),
            float(np.std(zcr_list)),
            float(np.mean(cent_list)),
            float(np.std(cent_list)),
            float(np.mean(bw_list)),
            float(np.std(bw_list)),
            float(np.mean(roll_list)),
            float(np.std(roll_list)),
            float(np.mean(flat_list)),
            float(np.std(flat_list)),
            f0_mean,
            f0_std,
            f0_min,
            f0_max,
            f0_slope,
            voiced_frac,
            hnr_mean,
            purr_ratio,
        ], dtype=np.float32),
        np.mean(mfcc, axis=0).astype(np.float32),
        np.std(mfcc, axis=0).astype(np.float32),
    ])
    # 22 + 12 + 12 = 46 features
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
