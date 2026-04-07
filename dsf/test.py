import taichi as ti

ti.init(arch=ti.gpu)


@ti.kernel
def test(A: ti.template(), B: ti.template()):
    for i in range(A.shape[0]):
        A[i] += B[i]


A = ti.field(float, shape=10)
A.fill(1.0)

test(A, A)

print(A.to_numpy())
