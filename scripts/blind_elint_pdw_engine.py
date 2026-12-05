#!/usr/bin/env python3
"""
Signal Research Lab — Channelized Sub-Band ELINT PDW Extractor with Cross-Channel NMS,
CDIF PRI De-interleaver & Intra-Pulse AMC Classifier (LFM / Barker-13 / QPSK)
"""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def channelized_pdw_extractor(iq: np.ndarray, fs: float) -> list[dict]:
    # 1. Coarse STFT channel discovery
    nfft = 128
    hop = 32
    win = np.hanning(nfft)
    n_frames = (len(iq) - nfft) // hop + 1
    stft = np.zeros((nfft, n_frames), dtype=float)
    for m in range(n_frames):
        stft[:, m] = np.abs(np.fft.fftshift(np.fft.fft(iq[m * hop : m * hop + nfft] * win))) ** 2

    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs))
    max_profile = np.percentile(stft, 98.5, axis=1)
    noise_floor = float(np.median(stft))

    min_bin_sep = int(round(3.5e6 / (fs / nfft)))
    active_bins = []
    for b in range(4, nfft - 4):
        if max_profile[b] > noise_floor * 10.0 and max_profile[b] == np.max(max_profile[b - 4 : b + 5]):
            if not active_bins or (b - active_bins[-1]) >= min_bin_sep:
                active_bins.append(b)

    # 2. Sub-band downconversion & 4.2 MHz matched low-pass filtering
    raw_pdws = []
    t_full = np.arange(len(iq)) / fs
    lpf_len = 31
    idx_lpf = np.arange(lpf_len) - (lpf_len - 1) / 2.0
    lpf = np.sinc(2.0 * 4.2e6 / fs * idx_lpf) * np.hanning(lpf_len)
    lpf /= np.sum(lpf)

    for b_idx in active_bins:
        fc_coarse = float(freqs[b_idx])
        bb_chan = np.convolve(iq * np.exp(-1j * 2.0 * np.pi * fc_coarse * t_full), lpf, mode="same")
        env = np.abs(bb_chan)
        sigma_est = float(np.median(env) / 0.83255)
        thresh = sigma_est * 3.2  # 10.1 dB CFAR gate

        above = (env > thresh).astype(int)
        # Bridge 3-sample phase-reversal nulls (Barker-13 & QPSK chip transitions)
        for i in range(1, len(above) - 3):
            if above[i - 1] == 1 and (above[i] == 0 or above[i + 1] == 0) and above[i + 2] == 1:
                above[i] = 1
                above[i + 1] = 1

        diffs = np.diff(np.concatenate(([0], above, [0])))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]

        for s0, s1 in zip(starts, ends):
            ns = s1 - s0
            if ns < 60:  # >= 3.0 us valid pulse
                continue
            toa_us = (s0 / fs) * 1e6
            pw_us = (ns / fs) * 1e6
            snr_db = 20.0 * math.log10(float(np.mean(env[s0:s1])) / max(sigma_est, 1e-12))

            seg_bb = bb_chan[s0:s1]
            sp = np.abs(np.fft.fftshift(np.fft.fft(seg_bb * np.hanning(ns), n=4096))) ** 2
            f_fine = np.fft.fftshift(np.fft.fftfreq(4096, d=1.0 / fs))
            fc_mhz = (fc_coarse + float(f_fine[int(np.argmax(sp))])) / 1e6

            tau = np.arange(ns) / fs
            seg_exact = bb_chan[s0:s1] * np.exp(-1j * 2.0 * np.pi * float(f_fine[int(np.argmax(sp))]) * tau)

            inst_freq = np.diff(np.unwrap(np.angle(seg_exact))) * fs / (2.0 * np.pi)
            trim = max(8, ns // 8)
            f_core = inst_freq[trim:-trim]
            t_us = np.arange(len(f_core)) * (1e6 / fs)
            chirp_slope = float(np.polyfit(t_us, f_core / 1e6, 1)[0]) if len(f_core) > 10 else 0.0

            seg_norm = seg_exact / (np.abs(seg_exact) + 1e-12)
            dphi = np.abs(np.angle(seg_norm[4:] * np.conj(seg_norm[:-4])))
            pi_jumps = int(np.sum(dphi > 2.3))
            quad_jumps = int(np.sum((dphi > 1.0) & (dphi <= 2.3)))

            if abs(chirp_slope) > 0.35:
                mod_class = "LFM_Chirp"
            elif pw_us > 11.0 and quad_jumps >= 12:
                mod_class = "QPSK_Burst"
            elif pi_jumps >= 4:
                mod_class = "Barker13_BPSK"
            else:
                mod_class = "Unmodulated_CW"

            raw_pdws.append({
                "toa_us": round(toa_us, 3),
                "pw_us": round(pw_us, 3),
                "fc_mhz": round(fc_mhz, 3),
                "snr_db": round(snr_db, 2),
                "chirp_mhz_us": round(chirp_slope, 3),
                "mod_class": mod_class,
            })

    # 3. Cross-Channel Non-Maximum Suppression
    raw_pdws.sort(key=lambda d: -d["snr_db"])
    dedup_pdws = []
    for cand in raw_pdws:
        is_dup = False
        for kept in dedup_pdws:
            if abs(cand["toa_us"] - kept["toa_us"]) < 3.0 and abs(cand["fc_mhz"] - kept["fc_mhz"]) < 4.5:
                is_dup = True
                break
        if not is_dup:
            dedup_pdws.append(cand)

    dedup_pdws.sort(key=lambda d: d["toa_us"])
    for idx, p in enumerate(dedup_pdws):
        p["pulse_id"] = idx
    return dedup_pdws

def compute_cdif(toas_us: np.ndarray, max_lag: int = 5, max_pri_us: float = 300.0) -> tuple[np.ndarray, np.ndarray]:
    bins = np.linspace(0, max_pri_us, 301)
    hist_total = np.zeros(len(bins) - 1, dtype=float)
    for k in range(1, max_lag + 1):
        if len(toas_us) <= k:
            break
        diffs = toas_us[k:] - toas_us[:-k]
        h, _ = np.histogram(diffs, bins=bins)
        hist_total += h
    return 0.5 * (bins[:-1] + bins[1:]), hist_total

def main() -> int:
    iq_path = Path("data/multi_emitter_elint_20msps.cf32")
    gt_path = Path("data/ground_truth_pdws.json")
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    fs = 20e6
    iq = np.fromfile(iq_path, dtype=np.complex64).astype(np.complex128)
    pdws = channelized_pdw_extractor(iq, fs)

    with (out_dir / "extracted_pdw_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pulse_id", "toa_us", "pw_us", "fc_mhz", "snr_db", "chirp_mhz_us", "mod_class"])
        w.writeheader()
        w.writerows(pdws)

    clusters = {}
    for p in pdws:
        clusters.setdefault(p["mod_class"], []).append(p)

    emitter_summary = {}
    for mod, plist in clusters.items():
        toas = np.array([p["toa_us"] for p in plist])
        pris = np.diff(toas)
        std_pri = float(np.std(pris)) if len(pris) else 0.0
        emitter_summary[mod] = {
            "pulse_count": len(plist),
            "mean_fc_mhz": round(float(np.mean([p["fc_mhz"] for p in plist])), 3),
            "mean_pw_us": round(float(np.mean([p["pw_us"] for p in plist])), 3),
            "mean_snr_db": round(float(np.mean([p["snr_db"] for p in plist])), 2),
            "mean_pri_us": round(float(np.mean(pris)), 2) if len(pris) else 0.0,
            "pri_std_us": round(std_pri, 2),
            "pri_type": "Constant_PRI" if std_pri < 1.0 else ("Staggered_PRI_3Level" if std_pri < 10.0 else "Jittered_PRI"),
        }

    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_toas = np.array([g["toa_us"] for g in gt["pdws"]])
    det_toas = np.array([p["toa_us"] for p in pdws])
    matched_errs_ns = [float(np.min(np.abs(det_toas - g_t))) * 1000.0 for g_t in gt_toas if np.min(np.abs(det_toas - g_t)) < 1.0]

    fig, axs = plt.subplots(2, 2, figsize=(14.5, 9.5), facecolor="#0b1320")
    for ax in axs.flat:
        ax.set_facecolor("#111c2e")
        ax.tick_params(colors="#94a3b8")
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")

    axs[0, 0].specgram(iq[:40000], NFFT=256, Fs=fs / 1e6, noverlap=192, cmap="inferno")
    axs[0, 0].set_title("1. Wideband 20 MSPS IF Spectrogram (3 Simultaneous Emitters)", color="white", fontsize=10.5)
    axs[0, 0].set_xlabel("Time (ms)", color="#94a3b8")
    axs[0, 0].set_ylabel("Baseband Frequency (MHz)", color="#94a3b8")

    palette = {"LFM_Chirp": "#38bdf8", "Barker13_BPSK": "#f43f5e", "QPSK_Burst": "#10b981", "Unmodulated_CW": "#facc15"}
    for mod, plist in clusters.items():
        t_arr = np.array([p["toa_us"] for p in plist])
        if len(t_arr) > 1:
            axs[0, 1].scatter(t_arr[1:] / 1000.0, np.diff(t_arr), color=palette.get(mod, "white"), s=28, label=f"{mod} (N={len(plist)})")
    axs[0, 1].set_title("2. De-interleaved PRI Trajectories (120 µs Constant | 75/85/95 µs Stagger | ~210 µs Jitter)", color="white", fontsize=10.5)
    axs[0, 1].set_xlabel("Time of Arrival (ms)", color="#94a3b8")
    axs[0, 1].set_ylabel("Pulse Repetition Interval — PRI (µs)", color="#94a3b8")
    axs[0, 1].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    c_bins, c_hist = compute_cdif(det_toas)
    axs[1, 0].plot(c_bins, c_hist, color="#a855f7", lw=1.4)
    for p_ref in [75.0, 85.0, 95.0, 120.0, 210.0]:
        axs[1, 0].axvline(p_ref, color="#facc15", linestyle="--", lw=0.9, alpha=0.8)
    axs[1, 0].set_title("3. Cumulative Difference Histogram (CDIF) Blind PRI Harmonics", color="white", fontsize=10.5)
    axs[1, 0].set_xlabel("Time Difference ΔTOA (µs)", color="#94a3b8")
    axs[1, 0].set_ylabel("Cumulative Pulse Pair Count", color="#94a3b8")

    for mod, plist in clusters.items():
        axs[1, 1].scatter([p["pw_us"] for p in plist], [p["fc_mhz"] for p in plist],
                          color=palette.get(mod, "white"), s=38, alpha=0.9, label=mod)
    axs[1, 1].set_title(f"4. NMS PDW Clustering ({len(matched_errs_ns)}/{len(gt_toas)} Pulses | Median TOA Err: {np.median(matched_errs_ns):.1f} ns)", color="white", fontsize=10.5)
    axs[1, 1].set_xlabel("Measured Pulse Width — PW (µs)", color="#94a3b8")
    axs[1, 1].set_ylabel("Measured Center RF (MHz)", color="#94a3b8")
    axs[1, 1].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    fig.suptitle("Signal Research Lab — Channelized ELINT PDW Extractor, CDIF PRI De-interleaver & Intra-Pulse AMC", color="white", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png = out_dir / "elint_pdw_cdif_dashboard.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    report = {
        "receiver_architecture": "Channelized Sub-Band STFT-CFAR + Cross-Channel NMS + Intra-Pulse AMC",
        "capture_fs_hz": fs,
        "ground_truth_pulses": len(gt_toas),
        "blindly_detected_pulses": len(pdws),
        "matched_pulses": len(matched_errs_ns),
        "median_toa_error_ns": round(float(np.median(matched_errs_ns)), 2),
        "deinterleaved_emitters": emitter_summary,
    }
    (out_dir / "elint_forensics_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
