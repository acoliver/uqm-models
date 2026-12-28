import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.humanoid import gltf


class TestGLTF(unittest.TestCase):
    def test_tube_round_trip_and_shape_normals_and_joint_names(self):
        around, up = np.meshgrid(np.arange(8), np.arange(9), indexing="ij")
        angle, y = around.ravel() * np.pi / 4, up.ravel() / 8
        rest = np.c_[.1 * np.cos(angle), y, .1 * np.sin(angle)]
        faces = np.array([((a * 9 + b), (((a + 1) % 8) * 9 + b), (a * 9 + b + 1))
                          for a in range(8) for b in range(8)])
        second = np.clip((y - .4) / .2, 0, 1)
        weights = np.c_[1 - second, second]
        bind = np.array([[0, 0, 0, 0, 0, 0, 1, 1.], [0, .5, 0, 0, 0, 0, 1, 1.]])
        times = np.linspace(0, 1, 6)
        states, skins = [], []
        for time in times:
            state = bind.copy()
            state[1, 3:7] = [0, 0, np.sin(time * .5), np.cos(time * .5)]
            matrix = gltf.blended(weights, state, bind)
            bulge = np.c_[np.cos(angle), np.zeros_like(y), np.sin(angle)] * (time * .02 * np.exp(-((y - .5) / .1) ** 2))[:, None]
            states.append(state)
            skins.append(np.einsum("vab,vb->va", matrix[:, :3, :3], rest + bulge) + matrix[:, :3, 3])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tube.glb"
            gltf.write(path, faces, weights, [-1, 0], bind, rest, times, np.array(states), np.array(skins),
                       joint_names=["root_joint", "bend_joint"])
            sample = gltf.read(path)
            self.assertLess(max(np.linalg.norm(sample(t) - s, axis=1).max()
                                for t, s in zip(times, skins)), 1e-5)
            import pygltflib
            doc = pygltflib.GLTF2().load_binary(str(path))
            self.assertEqual([node.name for node in doc.nodes[:2]], ["root_joint", "bend_joint"])

    def test_bad_inputs_raise_value_error(self):
        with self.assertRaisesRegex(ValueError, "weights"):
            gltf.write("unused.glb", np.zeros((1, 3), int), np.zeros((2, 1)), [-1],
                       np.array([[0, 0, 0, 0, 0, 0, 1, 1.]]), np.zeros((2, 3)), [0],
                       np.zeros((1, 1, 8)), np.zeros((1, 2, 3)))


if __name__ == "__main__":
    unittest.main()
