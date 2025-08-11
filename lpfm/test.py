import taichi as ti
from io_utils import *
from mac_field import MacField


ti.init(arch=ti.gpu)


print_gpu_memory("test")

# A = ti.field(ti.float32, shape=(8192, 8192), needs_grad=True)
# B = ti.field(ti.float32, shape=(), needs_grad=True)
# ti.sync()

B = ti.field(ti.float32, shape=(2048, 2048, 16), needs_grad=True)

ti.sync()
print_gpu_memory("alloc")

A = ti.field(float)

dim1 = 2**10
dim2 = 4
whole_dim = dim1 * dim2
# grid = ti.root.pointer(ti.ij, [dim1, dim1]).dense(ti.ij, dim2).place(A)


ti.sync()
print_gpu_memory("alloc")
