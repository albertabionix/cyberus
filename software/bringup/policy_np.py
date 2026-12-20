"""The trained actor in numpy: the same code runs in evaluate.py and on the Jetson. No torch needed."""
import json

import numpy as np


class Policy:
    def __init__(self, path):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        self.mean, self.std = z["obs_mean"], np.sqrt(z["obs_var"] + 1e-8)
        self.W = [z[f"W{i}"] for i in range(self.meta["n_layers"])]
        self.b = [z[f"b{i}"] for i in range(self.meta["n_layers"])]
        self.scale = z["action_scale"]
        self.feedback = self.meta["feedback"]
        self.obs_dim = self.W[0].shape[0]

    def act(self, obs):
        """obs (..., obs_dim) -> action (..., 12) in [-1, 1]. Multiply by self.scale for radians."""
        x = np.clip((np.asarray(obs, np.float32) - self.mean) / self.std, -5, 5)
        for W, b in zip(self.W[:-1], self.b[:-1]):
            x = x @ W + b
            x = np.where(x > 0, x, np.expm1(x))
        return np.clip(x @ self.W[-1] + self.b[-1], -1.0, 1.0)
