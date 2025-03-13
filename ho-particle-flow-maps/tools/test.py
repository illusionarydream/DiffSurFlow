import numpy as np
import taichi as ti

ti.init(arch=ti.gpu)

x = ti.field(float, shape=(10000,), needs_grad=True)
y = ti.field(float, shape=(), needs_grad=True)


@ti.func
def square0(a):
    return a * a

@ti.func
def square1(a):
    return square0(a)

@ti.func
def square(a):
    return square1(a)

@ti.kernel
def func():
    for i in x:
        y[None] += square(x[i])


with ti.ad.Tape(loss=y):
    func()