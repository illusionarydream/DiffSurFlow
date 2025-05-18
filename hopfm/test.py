import taichi as ti
import numpy as np


ti.init(arch=ti.gpu, debug=True)
eps = 1e-6
n = 256
m = 4
dx = 1.0 / n
psi0 = ti.Vector.field(2, dtype=ti.f32, shape=(n, n), needs_grad=True)
psi1 = ti.Vector.field(2, dtype=ti.f32, shape=(n, n), needs_grad=True)
T0 = ti.Vector.field(2, dtype=ti.f32, shape=(n, n), needs_grad=True)
T1 = ti.Vector.field(2, dtype=ti.f32, shape=(n, n), needs_grad=True)
ux = ti.field(float, shape=(n, n), needs_grad=True)
uy = ti.field(float, shape=(n, n), needs_grad=True)
loss = ti.field(float, shape=(), needs_grad=True)


@ti.func
def sample2D(qf: ti.template(), u: float, v: float):
    u_dim, v_dim = qf.shape[0], qf.shape[1]
    i = ti.max(0, ti.min(int(u), u_dim - 1))
    j = ti.max(0, ti.min(int(v), v_dim - 1))
    return qf[i, j]


@ti.func
def interp_macu_2_grad2D(vf, p):
    u_dim, v_dim = vf.shape[0], vf.shape[1]  # since the zero-th dimension is time

    inv_dx = 1.0 / dx
    u, v = p * inv_dx

    s = ti.max(eps, ti.min(u, u_dim - 4 - eps))
    t = ti.max(eps, ti.min(v, v_dim - 4 - eps))

    # floor
    iu, iv = ti.floor(s - 1.0), ti.floor(t - 1.0)
    ds, dt = s - iu, t - iv

    # 3rd order spline(default)
    w_x = ti.Vector(
        [
            1.0 / 6.0 * (2.0 - ds) ** 3,
            2.0 / 3.0 - (ds - 1.0) ** 2 + 0.5 * (ds - 1.0) ** 3,
            2.0 / 3.0 - (ds - 2.0) ** 2 - 0.5 * (ds - 2.0) ** 3,
            1.0 / 6.0 * (ds - 1.0) ** 3,
        ]
    )
    w_y = ti.Vector(
        [
            1.0 / 6.0 * (2.0 - dt) ** 3,
            2.0 / 3.0 - (dt - 1.0) ** 2 + 0.5 * (dt - 1.0) ** 3,
            2.0 / 3.0 - (dt - 2.0) ** 2 - 0.5 * (dt - 2.0) ** 3,
            1.0 / 6.0 * (dt - 1.0) ** 3,
        ]
    )
    dw_x = ti.Vector(
        [
            -0.5 * (2.0 - ds) ** 2,
            1.5 * (ds - 1.0) ** 2 - 2.0 * (ds - 1.0),
            -1.5 * (ds - 2.0) ** 2 - 2.0 * (ds - 2.0),
            0.5 * (ds - 1.0) ** 2,
        ]
    )
    dw_y = ti.Vector(
        [
            -0.5 * (2.0 - dt) ** 2,
            1.5 * (dt - 1.0) ** 2 - 2.0 * (dt - 1.0),
            -1.5 * (dt - 2.0) ** 2 - 2.0 * (dt - 2.0),
            0.5 * (dt - 1.0) ** 2,
        ]
    )

    partial_x = 0.0
    partial_y = 0.0
    interped = 0.0

    # loop over 16 indices
    for i in range(m):
        for j in range(m):
            value = sample2D(vf, iu + i, iv + j)
            partial_x += inv_dx * value * dw_x[i] * w_y[j]
            partial_y += inv_dx * value * w_x[i] * dw_y[j]
            interped += value * w_x[i] * w_y[j]

    return interped, ti.Vector([partial_x, partial_y])


@ti.func
def interp_u_MAC_grad(u_x, u_y, p):
    u_x_p, grad_u_x_p = interp_macu_2_grad2D(u_x, p)
    u_y_p, grad_u_y_p = interp_macu_2_grad2D(u_y, p)
    return ti.Vector([u_x_p, u_y_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p])


@ti.kernel
def RK4_grid2D(
    psi_x_out: ti.template(),
    T_x_out: ti.template(),
    psi_x_in: ti.template(),
    T_x_in: ti.template(),
    u_x0: ti.template(),
    u_y0: ti.template(),
    dt: float,
):
    # advance the grid psi and T of [i, j] and one particular direction using RK4 method.
    for i, j in ti.ndrange(psi_x_out.shape[0], psi_x_out.shape[1]):
        neg_dt = -1 * dt  # travel back in time
        # first
        u1, grad_u_at_psi = interp_u_MAC_grad(u_x0, u_y0, psi_x_in[i, j])
        dT_x_dt1 = grad_u_at_psi @ T_x_in[i, j]  # time derivative of T
        # prepare second
        psi_x1 = psi_x_in[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
        T_x1 = T_x_in[i, j] + 0.5 * neg_dt * dT_x_dt1
        # second
        u2, grad_u_at_psi = interp_u_MAC_grad(u_x0, u_y0, psi_x1)
        dT_x_dt2 = grad_u_at_psi @ T_x1  # time derivative of T
        # prepare third
        psi_x2 = psi_x_in[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
        T_x2 = T_x_in[i, j] + 0.5 * neg_dt * dT_x_dt2
        # third
        u3, grad_u_at_psi = interp_u_MAC_grad(u_x0, u_y0, psi_x2)
        dT_x_dt3 = grad_u_at_psi @ T_x2  # time derivative of T
        # prepare fourth
        psi_x3 = psi_x_in[i, j] + 1.0 * neg_dt * u3
        T_x3 = T_x_in[i, j] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
        # fourth
        u4, grad_u_at_psi = interp_u_MAC_grad(u_x0, u_y0, psi_x3)
        dT_x_dt4 = grad_u_at_psi @ T_x3  # time derivative of T

        # final advance
        psi_x_out[i, j] = psi_x_in[i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
        T_x_out[i, j] = T_x_in[i, j] + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full

        loss[None] += (T_x_out[i, j] - 0.2).norm_sqr() * 1e-2 + (psi_x_out[i, j] - 0.2).norm_sqr() * 1e-5


with ti.ad.Tape(loss):
    RK4_grid2D(
        psi0,
        T0,
        psi1,
        T1,
        ux,
        uy,
        0.01,
    )

    RK4_grid2D(
        psi0,
        T0,
        psi1,
        T1,
        ux,
        uy,
        0.01,
    )

    RK4_grid2D(
        psi0,
        T0,
        psi1,
        T1,
        ux,
        uy,
        0.01,
    )

    RK4_grid2D(
        psi0,
        T0,
        psi1,
        T1,
        ux,
        uy,
        0.01,
    )
