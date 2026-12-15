import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parent
MODEL_ROOT = TOOLS.parent
SPEC = importlib.util.spec_from_file_location("batch_videos", TOOLS / "batch_videos.py")
batch_videos = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(batch_videos)


class StandaloneLayoutTests(unittest.TestCase):
    def test_rebases_archived_media_and_nested_race_assets(self):
        with tempfile.TemporaryDirectory() as work_root:
            batch_videos.root = work_root
            media = batch_videos.rebase_path(
                "/old/checkout/tmp/3d/races/zoqfotpik/combo.ogg", "zoqfotpik"
            )
            model = batch_videos.rebase_path(
                "/old/checkout/tmp/3d/races/zoqfotpik/zoq/model.glb", "zoqfotpik"
            )
            self.assertEqual(media, os.path.join(work_root, "zoqfotpik", "combo.ogg"))
            self.assertEqual(model, os.path.join(work_root, "zoqfotpik", "zoq", "model.glb"))

    def test_rebases_line_and_video_paths_without_mutating_input_json(self):
        with tempfile.TemporaryDirectory() as work_root:
            batch_videos.root = work_root
            line_bytes = json.dumps({
                "ogg": "/old/races/zoqfotpik/combo.ogg",
                "txt": "/old/races/zoqfotpik/combo.txt",
                "ts": "/old/races/zoqfotpik/combo.ts",
            }, sort_keys=True).encode()
            line = json.loads(line_bytes)
            rebased = batch_videos.rebase_line(line, "zoqfotpik")
            self.assertEqual(rebased["ogg"], os.path.join(work_root, "zoqfotpik", "combo.ogg"))
            self.assertEqual(json.dumps(json.loads(line_bytes), sort_keys=True).encode(), line_bytes)
            spec = {"voice": "/old/races/zoqfotpik/combo.ogg",
                    "plate": "/old/races/zoqfotpik/plate.png",
                    "instances": [{"model": "/old/races/zoqfotpik/zoq/model.glb",
                                   "anim": "/old/races/zoqfotpik/zoq/anim.json"}]}
            normalized = batch_videos.rebase_video_spec(spec, "zoqfotpik")
            self.assertEqual(normalized["instances"][0]["model"],
                             os.path.join(work_root, "zoqfotpik", "zoq", "model.glb"))

    def test_gallery_requires_explicit_external_destination(self):
        proc = subprocess.run(
            [sys.executable, str(TOOLS / "build_gallery.py"), str(MODEL_ROOT),
             "--gallery-dir", str(MODEL_ROOT / "gallery")],
            capture_output=True, text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("must be outside the uqm-models tree", proc.stderr)
        self.assertFalse((MODEL_ROOT / "gallery").exists())


if __name__ == "__main__":
    unittest.main()
