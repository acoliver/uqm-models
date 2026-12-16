from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_index.py"


class IndexSafetyTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(
            prefix=".test-index-", dir=SCRIPT.parents[1]
        )
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name) / "repo"
        self.repo.mkdir()
        env = os.environ.copy()
        env.update(
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_TERMINAL_PROMPT="0",
        )
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True, env=env)
        self.env = env

    def stage(self, name: str, data: bytes):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        subprocess.run(["git", "add", "--", name], cwd=self.repo, check=True, env=self.env)

    def check(self):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--repo", str(self.repo), "--all"],
            text=True,
            capture_output=True,
            env=self.env,
        )

    def test_accepts_normal_staged_assets_and_stable_model_names(self):
        self.stage("characters/races/urquan/model.glb", b"glTF\x02\x00\x00\x00")
        self.stage("characters/races/urquan/props.glb", b"glTF\x02\x00\x00\x00")
        self.stage("characters/races/urquan/plate.png", b"image bytes")
        self.stage("characters/commander/source/Commander_T6_Head_Assembly.blend", b"study")
        self.stage("characters/commander/reviews/t6-speech-front.mp4", b"study")
        self.stage("characters/commander/source/hair_01/Commander_Hair.blend", b"stable")
        self.stage("characters/commander/source/hair_01/append/Commander_Hair_Collection.blend", b"stable")
        self.stage("recipes/models.json", b"{}\n")
        self.stage("tools/fetch_pinned_weights.py", b"# source code, not a weight file\n")

        result = self.check()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_rejects_blob_at_github_size_limit(self):
        path = self.repo / "large.bin"
        with path.open("wb") as stream:
            stream.truncate(100 * 1024 * 1024)
        subprocess.run(["git", "add", "--", "large.bin"], cwd=self.repo, check=True, env=self.env)

        result = self.check()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("100 MiB", result.stdout + result.stderr)

    def test_rejects_lfs_pointer(self):
        pointer = (
            b"version https://git-lfs.github.com/spec/v1\n"
            b"oid sha256:" + b"0" * 64 + b"\nsize 12\n"
        )
        self.stage("characters/races/urquan/model.glb", pointer)

        result = self.check()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LFS pointer", result.stdout + result.stderr)

    def test_rejects_model_weights_and_cache_paths(self):
        self.stage("characters/races/urquan/checkpoint.safetensors", b"weights")

        result = self.check()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("model weight/cache", result.stdout + result.stderr)

    def test_rejects_revisioned_character_binary_assets(self):
        paths = (
            "characters/commander/reviews/video-1.mp4",
            "characters/races/urquan/model_v2.glb",
            "characters/races/urquan/video.v03.blend",
            "characters/commander/reviews/integration-preview-01.mp4",
            "characters/races/urquan/v1/model.glb",
            "characters/commander/source/v2/turnaround.blend",
        )
        for index, path in enumerate(paths):
            with self.subTest(path=path):
                self.stage(path, f"revision {index}".encode())
                result = self.check()

                self.assertNotEqual(result.returncode, 0)
                self.assertIn("stable", result.stdout + result.stderr)

    def test_rejects_numbered_character_glb_revisions(self):
        self.stage("characters/races/urquan/urquan-1.glb", b"glTF revision")

        result = self.check()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("stable", result.stdout + result.stderr)

    def test_checks_blobs_already_in_a_cloned_repository(self):
        self.stage("characters/races/urquan/model.glb", b"glTF\x02\x00\x00\x00")
        subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "seed"],
            cwd=self.repo,
            check=True,
            env=self.env,
        )
        self.stage("safe.txt", b"safe")
        self.stage("characters/races/urquan/model.glb", b"version https://git-lfs.github.com/spec/v1\n")

        result = self.check()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LFS pointer", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
