"""Standalone tracked-source checks for the Syreen portrait recipe."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT / "scripts" / "build_syreen.py"
RECIPE = PROJECT / "recipes" / "syreen" / "portrait"
SCRATCH = PROJECT / "scratch" / "syreen-render-test"


class SyreenRecipeTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("UQM_RUN_RENDER_INTEGRATION") == "1",
                         "set UQM_RUN_RENDER_INTEGRATION=1 to render a frame")
    def test_real_render_from_external_working_directory(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as temporary:
            work = Path(temporary)
            output = work / "frame.png"
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env.update({"TMPDIR": str(work), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
            result = subprocess.run(
                [sys.executable, "-B", str(SCRIPT), "--key", "003", "--frame", "14",
                 "--output", str(output)],
                cwd=work,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(output.is_file())
            from PIL import Image
            with Image.open(output) as image:
                self.assertEqual(image.size, (1200, 1200))
                self.assertEqual(image.mode, "RGB")
                self.assertGreater(len(image.getcolors(1200 * 1200) or []), 100)

    def test_recipe_contains_active_sources_and_calibrated_inputs(self):
        required = (
            "keelmove/portrait.py",
            "keelmove/oral.py",
            "keelmove/groom.py",
            "keelmove/fixation.py",
            "keelmove/motion.npz",
            "keelmove/expression-study/delivery/003.npz",
            "keelmove/expression-study/delivery/040.npz",
            "keelmove/regalia/fitted.npz",
            "keelmove/inset/fitted.npz",
            "port/tide.png",
            "port/talana.npz",
        )
        for relative in required:
            with self.subTest(relative=relative):
                self.assertTrue((RECIPE / relative).is_file())

    def test_builder_has_frame_cli_and_does_not_depend_on_scratch(self):
        self.assertTrue(SCRIPT.is_file())
        text = SCRIPT.read_text()
        self.assertIn("--key", text)
        self.assertIn("--frame", text)
        self.assertIn("--output", text)
        self.assertNotIn("scratch/syreen-lagoon", text)

    def test_builder_renders_selected_frame_to_requested_path(self):
        spec = importlib.util.spec_from_file_location("build_syreen_recipe", SCRIPT)
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.DEFAULT_KEY, "003")
        self.assertEqual(module.DEFAULT_FRAME, 14)
        self.assertTrue(callable(module.render_frame))

    def test_builder_refuses_to_overwrite_existing_output(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        spec = importlib.util.spec_from_file_location("build_syreen_recipe", SCRIPT)
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as temporary:
            output = Path(temporary) / "existing.png"
            output.write_bytes(b"preserve me")
            with self.assertRaises(FileExistsError):
                module.render_frame("003", 14, output)
            self.assertEqual(output.read_bytes(), b"preserve me")


if __name__ == "__main__":
    unittest.main()
