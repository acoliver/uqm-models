import tempfile
import unittest
from pathlib import Path

from PIL import Image, PngImagePlugin

from human_face.portrait_review import (
    FIVE_VIEWS,
    create_blind_batch,
    measure_profile_gap,
    validate_matched_inputs,
)


class PortraitReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.inputs = {}
        for candidate, shift in (("sienna", 0), ("umber", 10)):
            self.inputs[candidate] = {}
            for view in FIVE_VIEWS:
                path = self.root / f"{candidate}-{view}.png"
                Image.new("RGB", (32, 32), (40 + shift, 70, 100)).save(path)
                self.inputs[candidate][view] = path
        self.guides = {}
        for name, color in (("original", (10, 20, 30)), ("inferred", (30, 20, 10))):
            path = self.root / f"{name}.png"
            info = PngImagePlugin.PngInfo()
            info.add_text("subject", "private-name")
            Image.new("RGB", (32, 32), color).save(path, pnginfo=info)
            self.guides[name] = path

    def tearDown(self):
        self.temp.cleanup()

    def test_validates_exact_matched_five_view_sets(self):
        self.assertEqual(validate_matched_inputs(self.inputs), tuple(self.inputs))
        missing = {name: dict(views) for name, views in self.inputs.items()}
        del missing["sienna"]["rear"]
        with self.assertRaises(ValueError):
            validate_matched_inputs(missing)
        duplicate = {"sienna": self.inputs["sienna"], " Sienna ": self.inputs["umber"]}
        with self.assertRaises(ValueError):
            validate_matched_inputs(duplicate)

    def test_blind_batch_is_fresh_anonymous_and_metadata_free(self):
        out = self.root / "review-batch"
        key = self.root / "review-batch.key"
        result = create_blind_batch(self.inputs, self.guides, out, key, seed=7)
        self.assertEqual(set(result), {"batch_dir", "key_path", "codes"})
        self.assertEqual(len(result["codes"]), 2)
        self.assertTrue(key.exists())
        self.assertEqual({p.name for p in out.glob("*.png")}, {
            "original-guide.png", "inferred-guide.png",
            *[f"{code}-{view}.png" for code in result["codes"] for view in FIVE_VIEWS],
            *[f"{code}-sheet.png" for code in result["codes"]],
        })
        for path in out.glob("*.png"):
            with Image.open(path) as image:
                self.assertEqual(image.mode, "RGB")
                self.assertNotIn("subject", image.info)
        with self.assertRaises(FileExistsError):
            create_blind_batch(self.inputs, self.guides, out, key, seed=8)
        self.assertEqual(len(key.read_text().splitlines()), 2)

    def test_rejects_unsafe_labels_and_non_png_or_reused_paths(self):
        unsafe = {"../leak": self.inputs["sienna"]}
        with self.assertRaises(ValueError):
            validate_matched_inputs(unsafe)
        shared = {"sienna": self.inputs["sienna"], "umber": dict(self.inputs["umber"])}
        shared["umber"]["front"] = shared["sienna"]["front"]
        with self.assertRaises(ValueError):
            validate_matched_inputs(shared)
        hardlinked = self.root / "sienna-turn-hardlink.png"
        hardlinked.hardlink_to(self.inputs["sienna"]["turn"])
        hardlinked_views = {name: dict(views) for name, views in self.inputs.items()}
        hardlinked_views["umber"]["turn"] = hardlinked
        with self.assertRaises(ValueError):
            validate_matched_inputs(hardlinked_views)
        mismatched = {name: dict(views) for name, views in self.inputs.items()}
        replacement = self.root / "different-size.png"
        Image.new("RGB", (31, 32)).save(replacement)
        mismatched["umber"]["rear"] = replacement
        with self.assertRaises(ValueError):
            validate_matched_inputs(mismatched)

    def test_measures_uninterrupted_gap_above_ear_rim_per_column(self):
        bare = Image.new("RGB", (320, 400), (120, 120, 120))
        finished = bare.copy()
        for x in range(244, 275):
            for y in range(280, 316):
                finished.putpixel((x, y), (40, 40, 40))
        finished.putpixel((244, 318), (40, 40, 40))
        finished.putpixel((244, 317), (40, 40, 40))
        self.assertEqual(measure_profile_gap(bare, finished), 3)

    def test_gap_ignores_single_stray_and_subthreshold_shadow(self):
        bare = Image.new("RGB", (320, 400), (120, 120, 120))
        finished = bare.copy()
        for x in range(244, 275):
            for y in range(280, 316):
                finished.putpixel((x, y), (40, 40, 40))
        finished.putpixel((260, 318), (20, 20, 20))
        for x in range(244, 275):
            finished.putpixel((x, 317), (112, 112, 112))
        self.assertEqual(measure_profile_gap(bare, finished), 3)

    def test_darkened_row_count_remains_available_by_clear_name(self):
        from human_face.portrait_review import count_profile_row_darkening

        bare = Image.new("RGB", (320, 400), (100, 100, 100))
        finished = bare.copy()
        for x in range(250, 258):
            finished.putpixel((x, 319), (79, 100, 100))
        self.assertEqual(count_profile_row_darkening(bare, finished), 8)

    def test_blind_batch_accepts_original_guide_without_inferred_guide(self):
        out = self.root / "review-without-inferred"
        key = self.root / "review-without-inferred.key"
        result = create_blind_batch(self.inputs, {"original": self.guides["original"]}, out, key, seed=9)
        self.assertTrue((out / "original-guide.png").is_file())
        self.assertFalse((out / "inferred-guide.png").exists())
        self.assertEqual(len(result["codes"]), 2)
        with self.assertRaises(FileExistsError):
            create_blind_batch(self.inputs, {"original": self.guides["original"]}, out, key, seed=10)


    def test_rear_inferred_guide_uses_public_panel_filename(self):
        out = self.root / "rear-guide-batch"
        key = self.root / "rear-guide-batch.key"
        guides = dict(self.guides)
        rear = self.root / "rear-inferred-source.png"
        Image.new("RGB", (32, 32), (90, 80, 70)).save(rear)
        guides["rear-inferred"] = rear
        create_blind_batch(self.inputs, guides, out, key, seed=11)
        self.assertTrue((out / "rear-inferred.png").is_file())
        self.assertFalse((out / "rear-inferred-guide.png").exists())

    def test_rejects_rear_guide_aliasing_candidate_input(self):
        guides = {"original": self.inputs["sienna"]["front"]}
        with self.assertRaises(ValueError):
            create_blind_batch(self.inputs, guides, self.root / "alias-batch", self.root / "alias.key")

    def test_rejects_key_inside_batch(self):
        out = self.root / "nested-key-batch"
        with self.assertRaises(ValueError):
            create_blind_batch(self.inputs, self.guides, out, out / "key.txt")

    def test_failure_cleanup_preserves_unrelated_batch_files(self):
        from unittest.mock import patch
        from human_face import portrait_review

        out = self.root / "partial-batch"
        key = self.root / "partial.key"
        unrelated = out / "unrelated.txt"
        original_save = portrait_review._save_png

        def fail_after_unrelated(image, target, *, on_create=None):
            if target.name == "original-guide.png":
                unrelated.write_text("keep me")
                raise RuntimeError("injected write failure")
            original_save(image, target, on_create=on_create)

        with patch("human_face.portrait_review._save_png", side_effect=fail_after_unrelated):
            with self.assertRaises(RuntimeError):
                create_blind_batch(self.inputs, self.guides, out, key, seed=12)
        self.assertEqual(unrelated.read_text(), "keep me")
        self.assertFalse(key.exists())

    def test_every_written_png_has_no_metadata_chunks(self):
        exif = Image.Exif()
        exif[270] = "identifying-portrait-source"
        for views in self.inputs.values():
            for path in views.values():
                with Image.open(path) as image:
                    image.save(path, exif=exif, icc_profile=b"identifying-icc-profile")
                with Image.open(path) as image:
                    self.assertEqual(image.getexif()[270], "identifying-portrait-source")
                    self.assertEqual(image.info["icc_profile"], b"identifying-icc-profile")
        out = self.root / "metadata-batch"
        create_blind_batch(self.inputs, self.guides, out, self.root / "metadata.key", seed=13)
        for path in out.glob("*.png"):
            data = path.read_bytes()
            chunks = []
            cursor = 8
            while cursor < len(data):
                length = int.from_bytes(data[cursor:cursor + 4], "big")
                chunks.append(data[cursor + 4:cursor + 8])
                cursor += 12 + length
            self.assertEqual(set(chunks), {b"IHDR", b"IDAT", b"IEND"}, path.name)

if __name__ == "__main__":
    unittest.main()
