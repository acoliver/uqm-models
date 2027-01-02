import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from keelmove import accents, performance


ROOT = Path(__file__).resolve().parents[1]


class AccentTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = {}
        cls.timed = {}
        for key in ("003", "040"):
            for collection, directory in ((cls.sources, ROOT / "tidalvoice"),
                                          (cls.timed, ROOT / "keelmove" / "expression-study" / "timed")):
                with np.load(directory / f"{key}.npz", allow_pickle=False) as archive:
                    collection[key] = {name: archive[name].copy() for name in archive.files}

    @staticmethod
    def rows(data):
        return {int(frame): row for row, frame in enumerate(data["indices"])}

    def test_source_corrections_keep_native_schedule_and_all_other_data(self):
        for key, expected_count, changed_rows in (
            ("003", 37, set(range(12, 37))),
            ("040", 174, set(range(25, 30)) | set(range(158, 165))),
        ):
            original = self.sources[key]
            adjusted = accents.adjust_source(key, original)
            self.assertEqual(len(adjusted["indices"]), expected_count)
            np.testing.assert_array_equal(adjusted["indices"], original["indices"])
            for name in original:
                if name in ("aperture", "controls"):
                    continue
                np.testing.assert_array_equal(adjusted[name], original[name], err_msg=f"{key}:{name}")
            for row in range(expected_count):
                if row not in changed_rows:
                    np.testing.assert_array_equal(adjusted["aperture"][row], original["aperture"][row])
                    np.testing.assert_array_equal(adjusted["controls"][row], original["controls"][row])

    def test_003_peak_moves_to_timeline_row_14_then_closes_and_tapers(self):
        source = self.sources["003"]
        adjusted = accents.adjust_source("003", source)
        self.assertEqual(len(adjusted["indices"]), 37)
        np.testing.assert_array_equal(adjusted["indices"], source["indices"])
        np.testing.assert_array_equal(adjusted["aperture"][:12], source["aperture"][:12])
        np.testing.assert_array_equal(adjusted["controls"][:12], source["controls"][:12])
        self.assertEqual(float(adjusted["aperture"][14]), float(source["aperture"][19]))
        self.assertEqual(float(adjusted["aperture"][14]) * np.float32(0.32), np.float32(0.2118901))
        np.testing.assert_array_equal(adjusted["controls"][14], source["controls"][19])
        self.assertLess(adjusted["aperture"][12], adjusted["aperture"][13])
        self.assertLess(adjusted["aperture"][13], adjusted["aperture"][14])
        self.assertGreater(adjusted["aperture"][15], 0)
        for row in (16, 17):
            self.assertEqual(adjusted["aperture"][row], 0)
            np.testing.assert_array_equal(adjusted["controls"][row], np.zeros(4, dtype=np.float32))
        self.assertTrue(np.all(adjusted["aperture"][18:26] > 0))
        self.assertTrue(np.all(np.diff(adjusted["aperture"][18:26]) < 0))
        np.testing.assert_array_equal(adjusted["aperture"][26:37], np.zeros(11, dtype=np.float32))
        np.testing.assert_array_equal(adjusted["controls"][26:37], np.zeros((11, 4), dtype=np.float32))

    def test_040_accent_rows_and_seals_remain_local(self):
        source = self.sources["040"]
        adjusted = accents.adjust_source("040", source)
        self.assertEqual(len(adjusted["indices"]), 174)
        np.testing.assert_array_equal(adjusted["indices"], source["indices"])
        self.assertGreater(float(adjusted["aperture"][26]) * 0.32, 0.09)
        for row in (28, 29, 161, 162):
            self.assertEqual(adjusted["aperture"][row], 0)
            np.testing.assert_array_equal(adjusted["controls"][row], np.zeros(4, dtype=np.float32))
        for row in range(30, 158):
            np.testing.assert_array_equal(adjusted["aperture"][row], source["aperture"][row])
            np.testing.assert_array_equal(adjusted["controls"][row], source["controls"][row])

    def test_applied_results_match_timed_rows_outside_accent_windows(self):
        with np.load(ROOT / "daybreakfit" / "curve" / "day-rig.npz", allow_pickle=False) as archive:
            day = {name: archive[name].copy() for name in archive.files}
        with np.load(ROOT / "keelmove" / "motion.npz", allow_pickle=False) as archive:
            motion = {name: archive[name].copy() for name in archive.files}
        windows = {"003": ((12, 36),), "040": ((25, 29), (158, 164))}
        for key in ("003", "040"):
            source = self.sources[key]
            blink = performance.blink_mask(key, len(source["indices"]))
            result = accents.apply_accented_performance(key, day, motion, source, blink)
            timed = self.timed[key]
            expected_count = 37 if key == "003" else 174
            self.assertEqual(result["v"].shape[0], expected_count)
            self.assertEqual(result["weights"].shape, (expected_count, len(performance.EXPRESSION_NAMES)))
            np.testing.assert_array_equal(result["indices"], source["indices"])
            np.testing.assert_array_equal(result["indices"], timed["indices"])
            np.testing.assert_array_equal(result["names"], timed["names"])
            for row, frame in enumerate(result["indices"]):
                if not any(start <= row <= end for start, end in windows[key]):
                    np.testing.assert_array_equal(result["weights"][row], timed["weights"][row], err_msg=f"{key}: weights row {row}")
                    np.testing.assert_array_equal(result["v"][row], timed["v"][row], err_msg=f"{key}: vertices row {row}")
                self.assertEqual(result["blink"][row], timed["blink"][row])
            np.testing.assert_array_equal(result["v"][0], motion["v"][0])
            np.testing.assert_array_equal(result["v"][-1], motion["v"][-1])
            self.assertTrue(np.all(result["weights"][:, 7:9] == timed["weights"][:, 7:9]))
            if key == "003":
                self.assertEqual(result["weights"][14, 0], np.float32(0.2118901))
                np.testing.assert_array_equal(result["weights"][[16, 17], :7], np.zeros((2, 7), dtype=np.float32))
            else:
                self.assertGreater(float(result["weights"][26, 0]), 0.09)
                np.testing.assert_array_equal(result["weights"][[28, 29, 161, 162], :7], np.zeros((4, 7), dtype=np.float32))
            with np.load(ROOT / "keelmove" / "expression-study" / "delivery" / f"{key}.npz", allow_pickle=False) as archive:
                for name in ("v", "indices", "weights", "names", "blink"):
                    np.testing.assert_array_equal(archive[name], result[name], err_msg=f"{key}: delivery {name}")

    def test_generator_recreates_both_delivery_archives_exactly(self):
        with TemporaryDirectory(dir=ROOT / "covefit" / ".local") as temporary:
            destination = Path(temporary)
            paths = accents.generate_deliveries(destination)
            self.assertEqual([path.name for path in paths], ["003.npz", "040.npz"])
            for key, path in zip(("003", "040"), paths):
                with np.load(ROOT / "keelmove" / "expression-study" / "delivery" / f"{key}.npz", allow_pickle=False) as expected:
                    with np.load(path, allow_pickle=False) as generated:
                        self.assertEqual(set(generated.files), set(expected.files))
                        for name in expected.files:
                            np.testing.assert_array_equal(generated[name], expected[name], err_msg=f"{key}: {name}")

    def test_module_default_destination_refuses_existing_delivery_archives(self):
        originals = {}
        for key in ("003", "040"):
            path = ROOT / "keelmove" / "expression-study" / "delivery" / f"{key}.npz"
            originals[key] = path.read_bytes()
        with self.assertRaises(FileExistsError):
            accents.main([])
        for key, original in originals.items():
            self.assertEqual((ROOT / "keelmove" / "expression-study" / "delivery" / f"{key}.npz").read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
