import json
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

RECIPE = Path(__file__).parents[1] / "recipes" / "models.json"
SCRIPT = Path(__file__).with_name("fetch_pinned_weights.py")
spec = importlib.util.spec_from_file_location("fetch_pinned_weights", SCRIPT)
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


class FetchPinnedWeightsTest(unittest.TestCase):
    def test_multiview_recipe_pins_shape_and_vae_snapshots(self):
        repositories = json.loads(RECIPE.read_text())["repositories"]
        expected = {
            "hunyuan3d-2mv-turbo": (
                "tencent/Hunyuan3D-2mv",
                "3a761b539b29fe4ff64714813aa9560fd66f5de0",
                "hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors",
                4930777530,
                "172d7a989b99f66af760da0080d8c6f6350c72609536cf0c55b87a4afa574e45",
            ),
            "hunyuan3d-2-vae-turbo": (
                "tencent/Hunyuan3D-2",
                "9cd649ba6913f7a852e3286bad86bfa9a2d83dcf",
                "hunyuan3d-vae-v2-0-turbo/model.fp16.safetensors",
                407410402,
                "66b7af697118db2de00c22f63a385c75f9049709739281971837af9e4ce31cb4",
            ),
        }
        for key, (repo_id, revision, model_path, size, sha256) in expected.items():
            with self.subTest(repository=key):
                repo = repositories[key]
                self.assertEqual(repo["id"], repo_id)
                self.assertEqual(repo["revision"], revision)
                artifacts = {item["path"]: item for item in repo["files"]}
                config_path = "hunyuan3d-dit-v2-mv-turbo/config.yaml" if key.endswith("mv-turbo") else "hunyuan3d-vae-v2-0-turbo/config.yaml"
                self.assertIn(config_path, artifacts)
                self.assertEqual(artifacts[model_path]["size"], size)
                self.assertEqual(artifacts[model_path]["sha256"], sha256)
    def test_offline_fetch_checks_hash_size_and_existing_file(self):
        payload = b"offline fixture: pinned bytes\n"
        digest = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "source"
            source.mkdir()
            (source / "weights.bin").write_bytes(payload)
            out = root / "out"
            artifact = {"path": "weights.bin", "size": len(payload), "sha256": digest}
            target = fetch.fetch_one(source.as_uri(), artifact, out)
            self.assertEqual(target.read_bytes(), payload)
            self.assertEqual(fetch.fetch_one(source.as_uri(), artifact, out), target)

    def test_rejects_hash_mismatch_without_leaving_partial_file(self):
        payload = b"fixture"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "weights.bin").write_bytes(payload)
            out = root / "out"
            artifact = {"path": "weights.bin", "size": len(payload), "sha256": "0" * 64}
            with self.assertRaisesRegex(ValueError, "integrity failure"):
                fetch.fetch_one(root.as_uri(), artifact, out)
            self.assertFalse((out / "weights.bin").exists())
            self.assertEqual(list(out.iterdir()), [])

    def test_rejects_traversal_and_bad_existing_file(self):
        with self.assertRaisesRegex(ValueError, "unsafe artifact path"):
            fetch.safe_relative_path("../outside")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "weights.bin"
            target.write_bytes(b"wrong")
            artifact = {"path": "weights.bin", "size": 3, "sha256": hashlib.sha256(b"yes").hexdigest()}
            with self.assertRaisesRegex(ValueError, "existing file"):
                fetch.fetch_one("file:///unused", artifact, root)

    def test_size_only_pinned_file_is_supported_when_sha_is_not_observed(self):
        payload = b"small config pinned by commit and size"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.yaml").write_bytes(payload)
            dest = root / "destination"
            artifact = {"path": "config.yaml", "size": len(payload)}
            self.assertEqual(fetch.fetch_one(root.as_uri(), artifact, dest).read_bytes(), payload)

    def test_git_blob_id_is_checked_for_small_config_files(self):
        payload = b"config tracked by its Git blob ID"
        blob_id = hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.yaml").write_bytes(payload)
            artifact = {"path": "config.yaml", "size": len(payload), "git_blob_id": blob_id}
            dest = root / "destination"
            self.assertEqual(fetch.fetch_one(root.as_uri(), artifact, dest).read_bytes(), payload)

            bad_dest = root / "bad-destination"
            artifact["git_blob_id"] = "0" * 40
            with self.assertRaisesRegex(ValueError, "integrity failure"):
                fetch.fetch_one(root.as_uri(), artifact, bad_dest)
            self.assertFalse((bad_dest / "config.yaml").exists())


if __name__ == "__main__":
    unittest.main()
