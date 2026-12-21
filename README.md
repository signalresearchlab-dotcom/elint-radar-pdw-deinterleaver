# Electronic Warfare (EW) & ELINT Radar PDW Extractor, CDIF De-interleaver & Intra-Pulse AMC Engine

An industrial-grade **Electronic Intelligence (ELINT) & Electronic Support Measures (ESM)** signal processing pipeline in **Python & NumPy** that blindly detects, measures, classifies, and de-interleaves simultaneous time-overlapping radar and tactical datalink emitters from wideband `20 MSPS` complex IQ captures.

## Electronic Warfare & PDW Forensics Dashboard
![ELINT PDW CDIF Dashboard](results/elint_pdw_cdif_dashboard.png)

## Key Engineering Capabilities & Verified Benchmarks
* **Channelized Sub-Band STFT-CFAR Receiver + Cross-Channel NMS:** Separates simultaneous time-overlapping pulses across wideband IF captures with **`96.8%` pulse recall (`121 / 125` pulses)** and **`21.0 ns` median Time-of-Arrival (TOA) precision**.
* **Intra-Pulse Modulation Forensics (Blind AMC):** Classifies **Linear Frequency Modulated (LFM) Chirps** (`dF/dt` slope), **Barker-13 Phase-Coded Radars** (`π`-radian chip reversals), and **Frequency-Hopping QPSK Tactical Bursts** without prior emitter tables.
* **CDIF PRI De-interleaving:** Extracts Constant (`120.0 µs`), 3-Level Staggered (`75 / 85 / 95 µs`), and Jittered (`~210 µs`) Pulse Repetition Intervals via Cumulative Difference Histograms.

## Repository Structure
* `scripts/generate_elint_capture.py` — Physics-accurate `20 MSPS` multi-emitter interleaved radar & tactical IQ synthesizer.
* `scripts/blind_elint_pdw_engine.py` — Channelized STFT-CFAR PDW extractor, cross-channel NMS deduplicator, CDIF PRI de-interleaver & 4-panel dashboard generator.
* `tests/test_elint_engine.py` — Automated unit tests verifying TOA nanosecond precision and CDIF histogram integrity.
* `results/elint_pdw_cdif_dashboard.png` — 4-panel IF spectrogram, PRI trajectories, CDIF harmonics & PDW cluster plot.
* `results/extracted_pdw_table.csv` & `results/elint_forensics_report.json` — Complete extracted Pulse Descriptor Word table & emitter report.

---

## Author & License

- **Author:** Shahnawaz Khurram — Principal RF & DSP Engineer
- **Organization:** [Signal Research Lab](https://github.com/signalresearchlab-dotcom)
- **License:** MIT License (`Copyright (c) 2026 Shahnawaz Khurram — Signal Research Lab`)

## Consulting, Custom R&D & Collaboration

![Signal Research Lab — Consulting & Collaboration](https://raw.githubusercontent.com/signalresearchlab-dotcom/elint-radar-pdw-deinterleaver/main/SIGNAL_RESEARCH_LAB_SERVICES.png)
