#!/usr/bin/env python3
"""
Signal Research Lab — Multi-Emitter Interleaved Radar & Tactical ELINT IQ Synthesizer
Generates a 20 MSPS complex64 (.cf32) wideband capture containing 3 overlapping emitters:
  1. LFM Chirp Search Radar (Constant PRI = 120 us, BW = 12 MHz, Fc = -4.0 MHz)
  2. Barker-13 Phase-Coded Tracking Radar (Staggered PRI = [75, 85, 95] us, Fc = +2.5 MHz)
  3. Frequency-Hopping QPSK Tactical Datalink (Jittered PRI ~ 210 us, Fc = +6.5 MHz)
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

def main() -> int:
    fs = 20e6  # 20 MSPS wideband IF capture
    duration = 0.005  # 5.0 ms capture (100,000 complex samples — fast & exact)
    n_smp = int(fs * duration)
    rng = np.random.default_rng(2026)

    # Thermal AWGN noise floor (sigma = 0.05 per I/Q rail)
    noise_sigma = 0.05
    iq = noise_sigma * (rng.standard_normal(n_smp) + 1j * rng.standard_normal(n_smp))
    ground_truth_pdws = []

    # --- EMITTER 1: LFM Up-Chirp Search Radar (Constant PRI = 120 us) ---
    t_us = 15.0
    pw1 = 8.0
    fc1 = -4.0e6
    bw1 = 6.0e6
    amp1 = 0.65
    while t_us + pw1 < duration * 1e6:
        s0 = int(round(t_us * 1e-6 * fs))
        ns = int(round(pw1 * 1e-6 * fs))
        tau = np.arange(ns) / fs
        chirp_rate = bw1 / (pw1 * 1e-6)
        phase = 2.0 * np.pi * ((fc1 - bw1 / 2.0) * tau + 0.5 * chirp_rate * tau ** 2)
        iq[s0 : s0 + ns] += amp1 * np.exp(1j * phase)
        ground_truth_pdws.append({
            "emitter": "E1_LFM_Search_Radar", "toa_us": round(t_us, 3),
            "pw_us": pw1, "fc_mhz": round(fc1 / 1e6, 3), "modulation": "LFM_Chirp"
        })
        t_us += 120.0

    # --- EMITTER 2: Barker-13 Phase-Coded Tracking Radar (Staggered PRI = [75, 85, 95] us) ---
    barker13 = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1], dtype=float)
    stagger = [75.0, 85.0, 95.0]
    t_us = 22.0
    pw2 = 5.2  # 13 chips * 0.4 us/chip
    fc2 = 2.5e6
    amp2 = 0.45
    idx2 = 0
    while t_us + pw2 < duration * 1e6:
        s0 = int(round(t_us * 1e-6 * fs))
        ns = int(round(pw2 * 1e-6 * fs))
        chip_env = np.repeat(barker13, int(round(ns / 13)))[:ns]
        tau = np.arange(ns) / fs
        iq[s0 : s0 + ns] += amp2 * chip_env * np.exp(1j * 2.0 * np.pi * fc2 * tau)
        ground_truth_pdws.append({
            "emitter": "E2_Barker13_Track_Radar", "toa_us": round(t_us, 3),
            "pw_us": pw2, "fc_mhz": round(fc2 / 1e6, 3), "modulation": "Barker13_BPSK"
        })
        t_us += stagger[idx2 % 3]
        idx2 += 1

    # --- EMITTER 3: Tactical QPSK Burst Datalink (Jittered PRI ~ 210 us) ---
    t_us = 40.0
    pw3 = 15.0
    fc3 = 6.5e6
    amp3 = 0.35
    while t_us + pw3 < duration * 1e6:
        s0 = int(round(t_us * 1e-6 * fs))
        ns = int(round(pw3 * 1e-6 * fs))
        qpsk_syms = rng.choice([1+1j, 1-1j, -1+1j, -1-1j], size=30) / np.sqrt(2.0)
        base = np.repeat(qpsk_syms, int(round(ns / 30)))[:ns]
        tau = np.arange(ns) / fs
        iq[s0 : s0 + ns] += amp3 * base * np.exp(1j * 2.0 * np.pi * fc3 * tau)
        ground_truth_pdws.append({
            "emitter": "E3_Tactical_QPSK_Link", "toa_us": round(t_us, 3),
            "pw_us": pw3, "fc_mhz": round(fc3 / 1e6, 3), "modulation": "QPSK_Burst"
        })
        t_us += 210.0 + float(rng.uniform(-12.0, 12.0))

    ground_truth_pdws.sort(key=lambda d: d["toa_us"])
    out_iq = Path("data/multi_emitter_elint_20msps.cf32")
    iq.astype(np.complex64).tofile(out_iq)
    Path("data/ground_truth_pdws.json").write_text(json.dumps({
        "sample_rate_hz": fs,
        "duration_s": duration,
        "total_pulses": len(ground_truth_pdws),
        "pdws": ground_truth_pdws
    }, indent=2), encoding="utf-8")
    print(f"Generated {out_iq} ({out_iq.stat().st_size / 1e6:.2f} MB) with {len(ground_truth_pdws)} interleaved pulses!")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
