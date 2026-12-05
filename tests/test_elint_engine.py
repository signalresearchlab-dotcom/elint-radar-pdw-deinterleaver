import unittest, json
from pathlib import Path
import numpy as np
from scripts.blind_elint_pdw_engine import channelized_pdw_extractor, compute_cdif

class TestElintPdwEngine(unittest.TestCase):
    def test_multi_emitter_detection_and_toa_precision(self):
        iq = np.fromfile("data/multi_emitter_elint_20msps.cf32", dtype=np.complex64).astype(np.complex128)
        gt = json.loads(Path("data/ground_truth_pdws.json").read_text(encoding="utf-8"))
        pdws = channelized_pdw_extractor(iq, 20e6)
        det_toas = np.array([p["toa_us"] for p in pdws])
        gt_toas = np.array([g["toa_us"] for g in gt["pdws"]])
        matched = [float(np.min(np.abs(det_toas - g_t))) * 1000.0 for g_t in gt_toas if np.min(np.abs(det_toas - g_t)) < 1.0]
        self.assertGreaterEqual(len(matched), 115)
        self.assertLessEqual(float(np.median(matched)), 100.0)

    def test_cdif_histogram_non_empty(self):
        bins, hist = compute_cdif(np.array([10.0, 130.0, 250.0, 370.0]))
        self.assertEqual(len(bins), len(hist))
        self.assertGreater(float(np.max(hist)), 0.0)

if __name__ == "__main__":
    unittest.main()
