import unittest
from io import BytesIO

import numpy as np
from scipy.io import wavfile

from src.audio import RATE, WINDOW, read_audio, segments, target_id
from src.dataset import metadata
from src.evaluation import metrics, tune
from src.journal import export, read_tags


class TestCore(unittest.TestCase):
    def test_source_boundary(self):
        d = metadata()
        self.assertEqual(d[d.fold > 3].y.sum(), 16)
        self.assertEqual(d[d.fold <= 3].y.sum(), 24)

    def test_baseline(self):
        y = metadata().y
        m = metrics(y, np.zeros(len(y)), .5)
        self.assertEqual((m["Accuracy"], m["FN"], m["Recall"]), (.98, 40, 0))

    def test_wrong_fold(self):
        with self.assertRaises(ValueError):
            tune(metadata())

    def test_label(self):
        self.assertEqual(target_id({7: "Chainsaw", 347: "Other"}), 7)
        with self.assertRaises(ValueError):
            target_id({2: "Other"})

    def test_stereo(self):
        buf = BytesIO()
        wavfile.write(buf, 44100, np.ones((44100, 2), dtype="int16") * 16384)
        buf.seek(0)
        x, hz, duration = read_audio(buf)
        self.assertEqual((len(x), hz, duration), (RATE, 44100, 1))
        self.assertAlmostEqual(float(x.mean()), .5, places=3)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            read_audio(BytesIO(b"bad"))

    def test_windows(self):
        for size, n in [(1, 1), (WINDOW, 1), (WINDOW*2+1, 3)]:
            parts = list(segments(np.zeros(size)))
            self.assertEqual(len(parts), n)
            self.assertEqual(parts[-1][1], size/RATE)
            self.assertEqual(len(parts[-1][2]), WINDOW)

    def test_csv(self):
        import pandas as pd

        tags = read_tags("examples/synthetic.csv")
        self.assertEqual(len(tags), 2)
        self.assertIn("'=test", export(pd.DataFrame({"site": ["=test"]})).decode())
        with self.assertRaises(ValueError):
            read_tags(BytesIO(b"bad\n1"))
