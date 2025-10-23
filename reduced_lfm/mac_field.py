import taichi as ti
import numpy as np


@ti.data_oriented
class MacField:
    def __init__(self, dim, res, steps=None, _type=float, real=float, needs_grad=False):
        self.dim = dim
        self.res = res
        self.steps = steps
        self.type = _type
        self.real = real
        self.needs_grad = needs_grad
        self.reset()

    def reset(self):
        if self.steps is not None:
            assert self.steps > 0  # must be positive
            if self.dim == 2:
                if self.type == ti.i32:
                    self.data = [
                        ti.field(self.real, shape=(self.steps, self.res[0] + 1, self.res[1]), needs_grad=self.needs_grad),
                        ti.field(self.real, shape=(self.steps, self.res[0], self.res[1] + 1), needs_grad=self.needs_grad),
                    ]
                elif self.type == float:
                    self.data = [
                        ti.field(self.real, shape=(self.steps, self.res[0] + 1, self.res[1]), needs_grad=self.needs_grad),
                        ti.field(self.real, shape=(self.steps, self.res[0], self.res[1] + 1), needs_grad=self.needs_grad),
                    ]
                elif self.type == ti.math.vec2:
                    self.data = [
                        ti.Vector.field(self.dim, dtype=self.real, shape=(self.steps, self.res[0] + 1, self.res[1]), needs_grad=self.needs_grad),
                        ti.Vector.field(self.dim, dtype=self.real, shape=(self.steps, self.res[0], self.res[1] + 1), needs_grad=self.needs_grad),
                    ]
                elif self.type == ti.math.mat2:
                    self.data = [
                        ti.Matrix.field(
                            self.dim, self.dim, dtype=self.real, shape=(self.steps, self.res[0] + 1, self.res[1]), needs_grad=self.needs_grad
                        ),
                        ti.Matrix.field(
                            self.dim, self.dim, dtype=self.real, shape=(self.steps, self.res[0], self.res[1] + 1), needs_grad=self.needs_grad
                        ),
                    ]
            elif self.dim == 3:
                if self.type == ti.i32:
                    self.data = [
                        ti.field(self.real, shape=(self.steps, self.res[0] + 1, self.res[1], self.res[2]), needs_grad=self.needs_grad),
                        ti.field(self.real, shape=(self.steps, self.res[0], self.res[1] + 1, self.res[2]), needs_grad=self.needs_grad),
                        ti.field(self.real, shape=(self.steps, self.res[0], self.res[1], self.res[2] + 1), needs_grad=self.needs_grad),
                    ]
                elif self.type == float:
                    self.data = [
                        ti.field(self.real, shape=(self.steps, self.res[0] + 1, self.res[1], self.res[2]), needs_grad=self.needs_grad),
                        ti.field(self.real, shape=(self.steps, self.res[0], self.res[1] + 1, self.res[2]), needs_grad=self.needs_grad),
                        ti.field(self.real, shape=(self.steps, self.res[0], self.res[1], self.res[2] + 1), needs_grad=self.needs_grad),
                    ]
                elif self.type == ti.math.vec3:
                    self.data = [
                        ti.Vector.field(
                            self.dim,
                            dtype=self.real,
                            shape=(self.steps, self.res[0] + 1, self.res[1], self.res[2]),
                            needs_grad=self.needs_grad,
                        ),
                        ti.Vector.field(
                            self.dim,
                            dtype=self.real,
                            shape=(self.steps, self.res[0], self.res[1] + 1, self.res[2]),
                            needs_grad=self.needs_grad,
                        ),
                        ti.Vector.field(
                            self.dim,
                            dtype=self.real,
                            shape=(self.steps, self.res[0], self.res[1], self.res[2] + 1),
                            needs_grad=self.needs_grad,
                        ),
                    ]
                elif self.type == ti.math.mat3:
                    self.data = [
                        ti.Matrix.field(
                            self.dim,
                            self.dim,
                            dtype=self.real,
                            shape=(self.steps, self.res[0] + 1, self.res[1], self.res[2]),
                            needs_grad=self.needs_grad,
                        ),
                        ti.Matrix.field(
                            self.dim,
                            self.dim,
                            dtype=self.real,
                            shape=(self.steps, self.res[0], self.res[1] + 1, self.res[2]),
                            needs_grad=self.needs_grad,
                        ),
                        ti.Matrix.field(
                            self.dim,
                            self.dim,
                            dtype=self.real,
                            shape=(self.steps, self.res[0], self.res[1], self.res[2] + 1),
                            needs_grad=self.needs_grad,
                        ),
                    ]
            return
        if self.dim == 2:
            if self.type == ti.i32:
                self.data = [
                    ti.field(self.real, shape=(self.res[0] + 1, self.res[1]), needs_grad=self.needs_grad),
                    ti.field(self.real, shape=(self.res[0], self.res[1] + 1), needs_grad=self.needs_grad),
                ]
            elif self.type == float:
                self.data = [
                    ti.field(self.real, shape=(self.res[0] + 1, self.res[1]), needs_grad=self.needs_grad),
                    ti.field(self.real, shape=(self.res[0], self.res[1] + 1), needs_grad=self.needs_grad),
                ]
            elif self.type == ti.math.vec2:
                self.data = [
                    ti.Vector.field(self.dim, dtype=self.real, shape=(self.res[0] + 1, self.res[1]), needs_grad=self.needs_grad),
                    ti.Vector.field(self.dim, dtype=self.real, shape=(self.res[0], self.res[1] + 1), needs_grad=self.needs_grad),
                ]
            elif self.type == ti.math.mat2:
                self.data = [
                    ti.Matrix.field(
                        self.dim,
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0] + 1, self.res[1]),
                        needs_grad=self.needs_grad,
                    ),
                    ti.Matrix.field(
                        self.dim,
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0], self.res[1] + 1),
                        needs_grad=self.needs_grad,
                    ),
                ]
        elif self.dim == 3:
            if self.type == ti.i32:
                self.data = [
                    ti.field(self.real, shape=(self.res[0] + 1, self.res[1], self.res[2]), needs_grad=self.needs_grad),
                    ti.field(self.real, shape=(self.res[0], self.res[1] + 1, self.res[2]), needs_grad=self.needs_grad),
                    ti.field(self.real, shape=(self.res[0], self.res[1], self.res[2] + 1), needs_grad=self.needs_grad),
                ]
            elif self.type == float:
                self.data = [
                    ti.field(self.real, shape=(self.res[0] + 1, self.res[1], self.res[2]), needs_grad=self.needs_grad),
                    ti.field(self.real, shape=(self.res[0], self.res[1] + 1, self.res[2]), needs_grad=self.needs_grad),
                    ti.field(self.real, shape=(self.res[0], self.res[1], self.res[2] + 1), needs_grad=self.needs_grad),
                ]
            elif self.type == ti.math.vec3:
                self.data = [
                    ti.Vector.field(
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0] + 1, self.res[1], self.res[2]),
                        needs_grad=self.needs_grad,
                    ),
                    ti.Vector.field(
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0], self.res[1] + 1, self.res[2]),
                        needs_grad=self.needs_grad,
                    ),
                    ti.Vector.field(
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0], self.res[1], self.res[2] + 1),
                        needs_grad=self.needs_grad,
                    ),
                ]
            elif self.type == ti.math.mat3:
                self.data = [
                    ti.Matrix.field(
                        self.dim,
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0] + 1, self.res[1], self.res[2]),
                        needs_grad=self.needs_grad,
                    ),
                    ti.Matrix.field(
                        self.dim,
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0], self.res[1] + 1, self.res[2]),
                        needs_grad=self.needs_grad,
                    ),
                    ti.Matrix.field(
                        self.dim,
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0], self.res[1], self.res[2] + 1),
                        needs_grad=self.needs_grad,
                    ),
                ]

    def to_numpy(self, time_step=None):
        if time_step is not None:
            assert time_step >= 0
            assert time_step < self.steps
            np_data = []
            for i in range(self.dim):
                np_data.append(self.data[i].to_numpy()[time_step].astype(self.real))
            return np_data
        np_data = []
        for i in range(self.dim):
            np_data.append(self.data[i].to_numpy().astype(self.real))
        return np_data

    def load_ckpts(self, ckpt_path):
        npz_data = np.load(ckpt_path, allow_pickle=True)
        for i in range(self.dim):
            self.data[i].from_numpy(npz_data[f"field_{i}"])
        print("load ckpt:", ckpt_path)

    def save_ckpts(self, ckpt_path):
        np_data = {}
        for i in range(self.dim):
            np_data[f"field_{i}"] = self.data[i].to_numpy().astype(self.real)
        np.savez(ckpt_path, **np_data)
        print("save ckpt:", ckpt_path)
