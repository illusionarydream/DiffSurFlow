import taichi as ti
import numpy as np


@ti.data_oriented
class MacField:
    def __init__(self, dim, res, _type=float, real=float, need_grad=False):
        self.dim = dim
        self.real = real
        self.res = res
        self.type = _type
        self.need_grad = need_grad
        self.reset()

    def reset(self):
        print(self.type)
        if self.dim == 2:
            if self.type == float:
                self.data = [
                    ti.field(self.real, shape=(self.res[0] + 1, self.res[1]), needs_grad=self.need_grad),
                    ti.field(self.real, shape=(self.res[0], self.res[1] + 1), needs_grad=self.need_grad),
                ]
            elif self.type == ti.math.vec2:
                self.data = [
                    ti.Vector.field(
                        self.dim, dtype=self.real, shape=(self.res[0] + 1, self.res[1]), needs_grad=self.need_grad
                    ),
                    ti.Vector.field(
                        self.dim, dtype=self.real, shape=(self.res[0], self.res[1] + 1), needs_grad=self.need_grad
                    ),
                ]
            elif self.type == ti.math.mat2:
                self.data = [
                    ti.Matrix.field(
                        self.dim,
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0] + 1, self.res[1]),
                        needs_grad=self.need_grad,
                    ),
                    ti.Matrix.field(
                        self.dim,
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0], self.res[1] + 1),
                        needs_grad=self.need_grad,
                    ),
                ]
        elif self.dim == 3:
            if self.type == float:
                self.data = [
                    ti.field(self.real, shape=(self.res[0] + 1, self.res[1], self.res[2]), needs_grad=self.need_grad),
                    ti.field(self.real, shape=(self.res[0], self.res[1] + 1, self.res[2]), needs_grad=self.need_grad),
                    ti.field(self.real, shape=(self.res[0], self.res[1], self.res[2] + 1), needs_grad=self.need_grad),
                ]
            elif self.type == ti.math.vec3:
                self.data = [
                    ti.Vector.field(
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0] + 1, self.res[1], self.res[2]),
                        needs_grad=self.need_grad,
                    ),
                    ti.Vector.field(
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0], self.res[1] + 1, self.res[2]),
                        needs_grad=self.need_grad,
                    ),
                    ti.Vector.field(
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0], self.res[1], self.res[2] + 1),
                        needs_grad=self.need_grad,
                    ),
                ]
            elif self.type == ti.math.mat3:
                self.data = [
                    ti.Matrix.field(
                        self.dim,
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0] + 1, self.res[1], self.res[2]),
                        needs_grad=self.need_grad,
                    ),
                    ti.Matrix.field(
                        self.dim,
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0], self.res[1] + 1, self.res[2]),
                        needs_grad=self.need_grad,
                    ),
                    ti.Matrix.field(
                        self.dim,
                        self.dim,
                        dtype=self.real,
                        shape=(self.res[0], self.res[1], self.res[2] + 1),
                        needs_grad=self.need_grad,
                    ),
                ]
