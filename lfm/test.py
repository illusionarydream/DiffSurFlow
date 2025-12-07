import taichi as ti
from io_utils import *

ti.init(arch=ti.gpu)
shape = [1 for _ in range(3)]


@ti.kernel
def assign_large_arrays(M: ti.template()):
    for I in ti.grouped(M):
        M[I] = 1.0


print_gpu_memory("Initial")
A = [ti.field(dtype=ti.f32, shape=shape) for _ in range(1)]
print_gpu_memory("After allocation")
