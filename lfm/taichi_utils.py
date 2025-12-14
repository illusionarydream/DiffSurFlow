import taichi as ti
import torch
from mac_field import MacField
import numpy as np

utils_dim = 2  # need to be edited, which is used for selecting proper kernel
eps = 1.0e-6
data_type = ti.f32
torch_type = torch.float32


# scale field
@ti.kernel
def scale_field(a: ti.template(), alpha: float, result: ti.template()):
    for i, j in result:
        result[i, j] = alpha * a[i, j]


@ti.kernel
def scale_field2D_with_time(a: ti.template(), alpha: float, t: int):
    for i, j in ti.ndrange(a.shape[1], a.shape[2]):
        a[t, i, j] = alpha * a[t, i, j]


# scale gradient
@ti.kernel
def scale_grad2D_with_time(a: ti.template(), alpha: float, t: int):
    for i, j in ti.ndrange(a.shape[1], a.shape[2]):
        a.grad[t, i, j] = alpha * a.grad[t, i, j]


@ti.kernel
def add_fields(f1: ti.template(), f2: ti.template(), dest: ti.template(), multiplier: float):
    for I in ti.grouped(dest):
        dest[I] = f1[I] + multiplier * f2[I]


@ti.kernel
def copy_to(source: ti.template(), dest: ti.template()):
    for I in ti.grouped(source):
        dest[I] = source[I]


# sample functions with zero boundary
@ti.func
def sample2D_zero_boundary(qf: ti.template(), u: float, v: float):
    u_dim, v_dim = qf.shape
    i, j = int(u), int(v)
    ret = 0.0
    if 0 <= i < u_dim and 0 <= j < v_dim:
        ret = qf[i, j]
    return ret


@ti.func
def sample3D_zero_boundary(qf: ti.template(), u: float, v: float, w: float):
    u_dim, v_dim, w_dim = qf.shape
    i, j, k = int(u), int(v), int(w)
    ret = 0.0
    if 0 <= i < u_dim and 0 <= j < v_dim and 0 <= k < w_dim:
        ret = qf[i, j, k]
    return ret


# sample functions
@ti.func
def sample2D(qf: ti.template(), u: float, v: float):
    u_dim, v_dim = qf.shape
    i = ti.max(0, ti.min(int(u), u_dim - 1))
    j = ti.max(0, ti.min(int(v), v_dim - 1))
    return qf[i, j]


@ti.func
def sample3D(qf: ti.template(), u: float, v: float, w: float):
    u_dim, v_dim, w_dim = qf.shape
    i = ti.max(0, ti.min(int(u), u_dim - 1))
    j = ti.max(0, ti.min(int(v), v_dim - 1))
    k = ti.max(0, ti.min(int(w), w_dim - 1))
    return qf[i, j, k]


# sample functions with time
@ti.func
def sample2D_with_time(qf: ti.template(), u: float, v: float, time_step: int):
    u_dim, v_dim = qf.shape[1], qf.shape[2]
    i = ti.max(0, ti.min(int(u), u_dim - 1))
    j = ti.max(0, ti.min(int(v), v_dim - 1))
    return qf[time_step, i, j]


@ti.func
def sample3D_with_time(qf: ti.template(), u: float, v: float, w: float, time_step: int):
    u_dim, v_dim, w_dim = qf.shape[1], qf.shape[2], qf.shape[3]
    i = ti.max(0, ti.min(int(u), u_dim - 1))
    j = ti.max(0, ti.min(int(v), v_dim - 1))
    k = ti.max(0, ti.min(int(w), w_dim - 1))
    return qf[time_step, i, j, k]


@ti.func
def lerp(vl, vr, frac):
    # frac: [0.0, 1.0]
    return vl + frac * (vr - vl)


# Initial center grid coordinates
@ti.kernel
def center_coords_func2D(pf: ti.template(), dx: float):
    for i, j in pf:
        pf[i, j] = ti.Vector([i + 0.5, j + 0.5]) * dx


@ti.kernel
def center_coords_func2D_with_time(pf: ti.template(), dx: float, t: int):
    for i, j in ti.ndrange(pf.shape[1], pf.shape[2]):
        pf[t, i, j] = ti.Vector([i + 0.5, j + 0.5]) * dx


@ti.kernel
def center_coords_func3D(pf: ti.template(), dx: float):
    for i, j, k in pf:
        pf[i, j, k] = ti.Vector([i + 0.5, j + 0.5, k + 0.5]) * dx


@ti.kernel
def center_coords_func3D_with_time(pf: ti.template(), dx: float, t: int):
    for i, j, k in ti.ndrange(pf.shape[1], pf.shape[2], pf.shape[3]):
        pf[t, i, j, k] = ti.Vector([i + 0.5, j + 0.5, k + 0.5]) * dx


# Initial mac grid coordinates
@ti.kernel
def mac_coords_func2D(pf_x: ti.template(), pf_y: ti.template(), dx: float):
    for i, j in pf_x:
        pf_x[i, j] = ti.Vector([i, j + 0.5]) * dx
    for i, j in pf_y:
        pf_y[i, j] = ti.Vector([i + 0.5, j]) * dx


@ti.kernel
def mac_coords_func2D_with_time(pf_x: ti.template(), pf_y: ti.template(), dx: float, t: int):
    for i, j in ti.ndrange(pf_x.shape[1], pf_x.shape[2]):
        pf_x[t, i, j] = ti.Vector([i, j + 0.5]) * dx
    for i, j in ti.ndrange(pf_y.shape[1], pf_y.shape[2]):
        pf_y[t, i, j] = ti.Vector([i + 0.5, j]) * dx


@ti.kernel
def mac_coords_func3D(pf_x: ti.template(), pf_y: ti.template(), pf_z: ti.template(), dx: float):
    for i, j, k in pf_x:
        pf_x[i, j, k] = ti.Vector([i, j + 0.5, k + 0.5]) * dx
    for i, j, k in pf_y:
        pf_y[i, j, k] = ti.Vector([i + 0.5, j, k + 0.5]) * dx
    for i, j, k in pf_z:
        pf_z[i, j, k] = ti.Vector([i + 0.5, j + 0.5, k]) * dx


@ti.kernel
def mac_coords_func3D_with_time(pf_x: ti.template(), pf_y: ti.template(), pf_z: ti.template(), dx: float, t: int):
    for i, j, k in ti.ndrange(pf_x.shape[1], pf_x.shape[2], pf_x.shape[3]):
        pf_x[t, i, j, k] = ti.Vector([i, j + 0.5, k + 0.5]) * dx
    for i, j, k in ti.ndrange(pf_y.shape[1], pf_y.shape[2], pf_y.shape[3]):
        pf_y[t, i, j, k] = ti.Vector([i + 0.5, j, k + 0.5]) * dx
    for i, j, k in ti.ndrange(pf_z.shape[1], pf_z.shape[2], pf_z.shape[3]):
        pf_z[t, i, j, k] = ti.Vector([i + 0.5, j + 0.5, k]) * dx


# get central vector from mac grid
@ti.kernel
def get_central_vector2D(horizontal: ti.template(), vertical: ti.template(), central: ti.template()):
    for i, j in central:
        central[i, j].x = 0.5 * (horizontal[i + 1, j] + horizontal[i, j])
        central[i, j].y = 0.5 * (vertical[i, j + 1] + vertical[i, j])


@ti.kernel
def get_central_vector3D(horizontal: ti.template(), vertical: ti.template(), depth: ti.template(), central: ti.template()):
    for i, j, k in central:
        central[i, j, k].x = 0.5 * (horizontal[i + 1, j, k] + horizontal[i, j, k])
        central[i, j, k].y = 0.5 * (vertical[i, j + 1, k] + vertical[i, j, k])
        central[i, j, k].z = 0.5 * (depth[i, j, k + 1] + depth[i, j, k])


# split central vector to mac grid
@ti.kernel
def split_central_vector2D(central: ti.template(), horizontal: ti.template(), vertical: ti.template()):
    for i, j in horizontal:
        r = sample2D(central, i, j)
        l = sample2D(central, i - 1, j)
        horizontal[i, j] = 0.5 * (r.x + l.x)
    for i, j in vertical:
        t = sample2D(central, i, j)
        b = sample2D(central, i, j - 1)
        vertical[i, j] = 0.5 * (t.y + b.y)


@ti.kernel
def split_central_vector3D(central: ti.template(), horizontal: ti.template(), vertical: ti.template(), depth: ti.template()):
    for i, j, k in horizontal:
        r = sample3D(central, i, j, k)
        l = sample3D(central, i - 1, j, k)
        horizontal[i, j, k] = 0.5 * (r.x + l.x)
    for i, j, k in vertical:
        t = sample3D(central, i, j, k)
        b = sample3D(central, i, j - 1, k)
        vertical[i, j, k] = 0.5 * (t.y + b.y)
    for i, j, k in depth:
        f = sample3D(central, i, j, k)
        n = sample3D(central, i, j, k - 1)
        depth[i, j, k] = 0.5 * (f.z + n.z)


# @ti.kernel
# def sizing_function(u: ti.template(), sizing: ti.template(), dx: float):
#     u_dim, v_dim = u.shape
#     for i, j in u:
#         u_l = sample2D(u, i - 1, j)
#         u_r = sample2D(u, i + 1, j)
#         u_t = sample2D(u, i, j + 1)
#         u_b = sample2D(u, i, j - 1)
#         partial_x = 1.0 / (2 * dx) * (u_r - u_l)
#         partial_y = 1.0 / (2 * dx) * (u_t - u_b)
#         if i == 0:
#             partial_x = 1.0 / (2 * dx) * (u_r - 0)
#         elif i == u_dim - 1:
#             partial_x = 1.0 / (2 * dx) * (0 - u_l)
#         if j == 0:
#             partial_y = 1.0 / (2 * dx) * (u_t - 0)
#         elif j == v_dim - 1:
#             partial_y = 1.0 / (2 * dx) * (0 - u_b)

#         sizing[i, j] = ti.sqrt(partial_x.x**2 + partial_x.y**2 + partial_y.x**2 + partial_y.y**2)


# @ti.kernel
# def diffuse_grid(value: ti.template(), tmp: ti.template()):
#     for i, j in tmp:
#         tmp[i, j] = 0.25 * (sample2D(value, i + 1, j) + sample2D(value, i - 1, j) + sample2D(value, i, j + 1) + sample2D(value, i, j - 1))
#     for i, j in tmp:
#         value[i, j] = ti.max(value[i, j], tmp[i, j])


# # # # ti and torch conversion # # # #


# @ti.kernel
# def ti2torch(field: ti.template(), data: ti.types.ndarray()):
#     for I in ti.grouped(data):
#         data[I] = field[I]


# @ti.kernel
# def torch2ti(data: ti.types.ndarray(), field: ti.template()):
#     for I in ti.grouped(data):
#         field[I] = data[I]


# @ti.kernel
# def torch2ti_grad(grad: ti.types.ndarray(), field: ti.template()):
#     for I in ti.grouped(grad):
#         field.grad[I] = grad[I]


# @ti.kernel
# def ti2torch_grad(field: ti.template(), grad: ti.types.ndarray()):
#     for I in ti.grouped(grad):
#         grad[I] = field.grad[I]


# @ti.kernel
# def random_initialize(data: ti.types.ndarray()):
#     for I in ti.grouped(data):
#         data[I] = (ti.random() * 2.0 - 1.0) * 1e-4


# * MAIN FUNCTIONS FOR DIFFPFM * #
# Split central vector with time
@ti.kernel
def split_central_vector2D_with_time(central: ti.template(), horizontal: ti.template(), vertical: ti.template(), t: int):
    for i, j in ti.ndrange(horizontal.shape[1], horizontal.shape[2]):
        _r = sample2D(central, i, j)
        _l = sample2D(central, i - 1, j)
        horizontal[t, i, j] = 0.5 * (_r.x + _l.x)
    for i, j in ti.ndrange(vertical.shape[1], vertical.shape[2]):
        _t = sample2D(central, i, j)
        _b = sample2D(central, i, j - 1)
        vertical[t, i, j] = 0.5 * (_t.y + _b.y)


@ti.kernel
def add_central_vector2D_with_time(central: ti.template(), horizontal: ti.template(), vertical: ti.template(), factor: float, t: int):
    for i, j in ti.ndrange(horizontal.shape[1], horizontal.shape[2]):
        _r = sample2D(central, i, j)
        _l = sample2D(central, i - 1, j)
        horizontal[t, i, j] = 0.5 * (_r.x + _l.x) * factor + horizontal[t, i, j] * (1 - factor)
    for i, j in ti.ndrange(vertical.shape[1], vertical.shape[2]):
        _t = sample2D(central, i, j)
        _b = sample2D(central, i, j - 1)
        vertical[t, i, j] = 0.5 * (_t.y + _b.y) * factor + vertical[t, i, j] * (1 - factor)


@ti.kernel
def add_central_vector2D_with_time_adjoint(central: ti.template(), horizontal: ti.template(), vertical: ti.template(), factor: float, t: int):
    for i, j in ti.ndrange(horizontal.shape[1], horizontal.shape[2]):
        _r = sample2D(central, i, j)
        _l = sample2D(central, i - 1, j)
        horizontal[t, i, j] = (horizontal[t, i, j] - 0.5 * (_r.x + _l.x) * factor) / (1 - factor)

        ii = ti.max(0, ti.min(i, central.shape[0] - 1))
        ii_1 = ti.max(0, ti.min(i - 1, central.shape[0] - 1))

        horizontal_grad = horizontal.grad[t, i, j]
        central.grad[ii, j].x += 0.5 * horizontal_grad * factor
        central.grad[ii_1, j].x += 0.5 * horizontal_grad * factor

        horizontal.grad[t, i, j] = horizontal.grad[t, i, j] * (1 - factor)

    for i, j in ti.ndrange(vertical.shape[1], vertical.shape[2]):
        _t = sample2D(central, i, j)
        _b = sample2D(central, i, j - 1)
        vertical[t, i, j] = (vertical[t, i, j] - 0.5 * (_t.y + _b.y) * factor) / (1 - factor)

        jj = ti.max(0, ti.min(j, central.shape[1] - 1))
        jj_1 = ti.max(0, ti.min(j - 1, central.shape[1] - 1))

        vertical_grad = vertical.grad[t, i, j]
        central.grad[i, jj].y += 0.5 * vertical_grad * factor
        central.grad[i, jj_1].y += 0.5 * vertical_grad * factor

        vertical.grad[t, i, j] = vertical.grad[t, i, j] * (1 - factor)


@ti.kernel
def split_central_vector3D_with_time(central: ti.template(), horizontal: ti.template(), vertical: ti.template(), depth: ti.template(), t: int):
    for i, j, k in ti.ndrange(horizontal.shape[1], horizontal.shape[2], horizontal.shape[3]):
        _r = sample3D(central, i, j, k)
        _l = sample3D(central, i - 1, j, k)
        horizontal[t, i, j, k] = 0.5 * (_r.x + _l.x)
    for i, j, k in ti.ndrange(vertical.shape[1], vertical.shape[2], vertical.shape[3]):
        _t = sample3D(central, i, j, k)
        _b = sample3D(central, i, j - 1, k)
        vertical[t, i, j, k] = 0.5 * (_t.y + _b.y)
    for i, j, k in ti.ndrange(depth.shape[1], depth.shape[2], depth.shape[3]):
        _f = sample3D(central, i, j, k)
        _n = sample3D(central, i, j, k - 1)
        depth[t, i, j, k] = 0.5 * (_f.z + _n.z)


@ti.kernel
def add_central_vector3D_with_time(
    central: ti.template(), horizontal: ti.template(), vertical: ti.template(), depth: ti.template(), factor: float, t: int
):
    for i, j, k in ti.ndrange(horizontal.shape[1], horizontal.shape[2], horizontal.shape[3]):
        _r = sample3D(central, i, j, k)
        _l = sample3D(central, i - 1, j, k)
        horizontal[t, i, j, k] = 0.5 * (_r.x + _l.x) * factor + horizontal[t, i, j, k] * (1 - factor)
    for i, j, k in ti.ndrange(vertical.shape[1], vertical.shape[2], vertical.shape[3]):
        _t = sample3D(central, i, j, k)
        _b = sample3D(central, i, j - 1, k)
        vertical[t, i, j, k] = 0.5 * (_t.y + _b.y) * factor + vertical[t, i, j, k] * (1 - factor)
    for i, j, k in ti.ndrange(depth.shape[1], depth.shape[2], depth.shape[3]):
        _f = sample3D(central, i, j, k)
        _n = sample3D(central, i, j, k - 1)
        depth[t, i, j, k] = 0.5 * (_f.z + _n.z) * factor + depth[t, i, j, k] * (1 - factor)


@ti.kernel
def add_central_vector3D_with_time_adjoint(
    central: ti.template(), horizontal: ti.template(), vertical: ti.template(), depth: ti.template(), factor: float, t: int
):
    for i, j, k in ti.ndrange(horizontal.shape[1], horizontal.shape[2], horizontal.shape[3]):
        _r = sample3D(central, i, j, k)
        _l = sample3D(central, i - 1, j, k)
        horizontal[t, i, j, k] = (horizontal[t, i, j, k] - 0.5 * (_r.x + _l.x) * factor) / (1 - factor)

        ii = ti.max(0, ti.min(i, central.shape[0] - 1))
        ii_1 = ti.max(0, ti.min(i - 1, central.shape[0] - 1))
        horizontal_grad = horizontal.grad[t, i, j, k]
        central.grad[ii, j, k].x += 0.5 * horizontal_grad * factor
        central.grad[ii_1, j, k].x += 0.5 * horizontal_grad * factor

        horizontal.grad[t, i, j, k] = horizontal.grad[t, i, j, k] * (1 - factor)

    for i, j, k in ti.ndrange(vertical.shape[1], vertical.shape[2], vertical.shape[3]):
        _t = sample3D(central, i, j, k)
        _b = sample3D(central, i, j - 1, k)
        vertical[t, i, j, k] = (vertical[t, i, j, k] - 0.5 * (_t.y + _b.y) * factor) / (1 - factor)

        jj = ti.max(0, ti.min(j, central.shape[1] - 1))
        jj_1 = ti.max(0, ti.min(j - 1, central.shape[1] - 1))
        vertical_grad = vertical.grad[t, i, j, k]
        central.grad[i, jj, k].y += 0.5 * vertical_grad * factor
        central.grad[i, jj_1, k].y += 0.5 * vertical_grad * factor

        vertical.grad[t, i, j, k] = vertical.grad[t, i, j, k] * (1 - factor)

    for i, j, k in ti.ndrange(depth.shape[1], depth.shape[2], depth.shape[3]):
        _f = sample3D(central, i, j, k)
        _n = sample3D(central, i, j, k - 1)
        depth[t, i, j, k] = (depth[t, i, j, k] - 0.5 * (_f.z + _n.z) * factor) / (1 - factor)

        kk = ti.max(0, ti.min(k, central.shape[2] - 1))
        kk_1 = ti.max(0, ti.min(k - 1, central.shape[2] - 1))
        depth_grad = depth.grad[t, i, j, k]
        central.grad[i, j, kk].z += 0.5 * depth_grad * factor
        central.grad[i, j, kk_1].z += 0.5 * depth_grad * factor

        depth.grad[t, i, j, k] = depth.grad[t, i, j, k] * (1 - factor)


#  Get central vector from mac grid with time
@ti.kernel
def get_central_vector2D_with_time(horizontal: ti.template(), vertical: ti.template(), central: ti.template(), t: int):
    for i, j in central:
        central[i, j].x = 0.5 * (horizontal[t, i + 1, j] + horizontal[t, i, j])
        central[i, j].y = 0.5 * (vertical[t, i, j + 1] + vertical[t, i, j])


@ti.kernel
def get_central_vector3D_with_time(horizontal: ti.template(), vertical: ti.template(), depth: ti.template(), central: ti.template(), t: int):
    for i, j, k in central:
        central[i, j, k].x = 0.5 * (horizontal[t, i + 1, j, k] + horizontal[t, i, j, k])
        central[i, j, k].y = 0.5 * (vertical[t, i, j + 1, k] + vertical[t, i, j, k])
        central[i, j, k].z = 0.5 * (depth[t, i, j, k + 1] + depth[t, i, j, k])


# Get central vector from mac grid with time and mask with mac_alpha
@ti.kernel
def get_central_vector2D_with_time_and_alpha(
    horizontal: ti.template(),
    vertical: ti.template(),
    central: ti.template(),
    ux_alpha: ti.template(),
    uy_alpha: ti.template(),
    t: int,
):
    for i, j in central:
        central[i, j].x = 0.5 * (horizontal[t, i + 1, j] * ux_alpha[i + 1, j] + horizontal[t, i, j] * ux_alpha[i, j])
        central[i, j].y = 0.5 * (vertical[t, i, j + 1] * uy_alpha[i, j + 1] + vertical[t, i, j] * uy_alpha[i, j])


@ti.kernel
def get_central_vector3D_with_time_and_alpha(
    horizontal: ti.template(),
    vertical: ti.template(),
    depth: ti.template(),
    central: ti.template(),
    ux_alpha: ti.template(),
    uy_alpha: ti.template(),
    uz_alpha: ti.template(),
    t: int,
):
    for i, j, k in central:
        central[i, j, k].x = 0.5 * (horizontal[t, i + 1, j, k] * ux_alpha[i + 1, j, k] + horizontal[t, i, j, k] * ux_alpha[i, j, k])
        central[i, j, k].y = 0.5 * (vertical[t, i, j + 1, k] * uy_alpha[i, j + 1, k] + vertical[t, i, j, k] * uy_alpha[i, j, k])
        central[i, j, k].z = 0.5 * (depth[t, i, j, k + 1] * uz_alpha[i, j, k + 1] + depth[t, i, j, k] * uz_alpha[i, j, k])


# Copy field with time
@ti.kernel
def copy1D_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i in ti.ndrange(source.shape[1]):
        dest[dst_step, i] = source[src_step, i]


@ti.kernel
def copy2D_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i, j in ti.ndrange(source.shape[1], source.shape[2]):
        dest[dst_step, i, j] = source[src_step, i, j]


@ti.kernel
def copy3D_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i, j, k in ti.ndrange(source.shape[1], source.shape[2], source.shape[3]):
        dest[dst_step, i, j, k] = source[src_step, i, j, k]


# Copy with dst time
@ti.kernel
def copy1D_with_dst_time(source: ti.template(), dest: ti.template(), dst_step: int):
    for i in ti.ndrange(source.shape[0]):
        dest[dst_step, i] = source[i]


@ti.kernel
def copy2D_with_dst_time(source: ti.template(), dest: ti.template(), dst_step: int):
    for i, j in ti.ndrange(source.shape[0], source.shape[1]):
        dest[dst_step, i, j] = source[i, j]


@ti.kernel
def copy3D_with_dst_time(source: ti.template(), dest: ti.template(), dst_step: int):
    for i, j, k in ti.ndrange(source.shape[0], source.shape[1], source.shape[2]):
        dest[dst_step, i, j, k] = source[i, j, k]


@ti.kernel
def copy4D_with_dst_time(source: ti.template(), dest: ti.template(), dst_step: int):
    for i, j, k, l in ti.ndrange(source.shape[0], source.shape[1], source.shape[2], source.shape[3]):
        dest[dst_step, i, j, k, l] = source[i, j, k, l]


@ti.kernel
def copy5D_with_dst_time(source: ti.template(), dest: ti.template(), dst_step: int):
    for i, j, k, l, m in ti.ndrange(source.shape[0], source.shape[1], source.shape[2], source.shape[3], source.shape[4]):
        dest[dst_step, i, j, k, l, m] = source[i, j, k, l, m]


# Copy with src time
@ti.kernel
def copy1D_with_src_time(source: ti.template(), dest: ti.template(), src_step: int):
    for i in ti.ndrange(source.shape[1]):
        dest[i] = source[src_step, i]


@ti.kernel
def copy2D_with_src_time(source: ti.template(), dest: ti.template(), src_step: int):
    for i, j in ti.ndrange(source.shape[1], source.shape[2]):
        dest[i, j] = source[src_step, i, j]


@ti.kernel
def copy3D_with_src_time(source: ti.template(), dest: ti.template(), src_step: int):
    for i, j, k in ti.ndrange(source.shape[1], source.shape[2], source.shape[3]):
        dest[i, j, k] = source[src_step, i, j, k]


@ti.kernel
def copy4D_with_src_time(source: ti.template(), dest: ti.template(), src_step: int):
    for i, j, k, l in ti.ndrange(source.shape[1], source.shape[2], source.shape[3], source.shape[4]):
        dest[i, j, k, l] = source[src_step, i, j, k, l]


@ti.kernel
def copy5D_with_src_time(source: ti.template(), dest: ti.template(), src_step: int):
    for i, j, k, l, m in ti.ndrange(source.shape[1], source.shape[2], source.shape[3], source.shape[4], source.shape[5]):
        dest[i, j, k, l, m] = source[src_step, i, j, k, l, m]


# Copy grad with time
@ti.kernel
def copy1D_grad_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i in ti.ndrange(source.shape[1]):
        dest.grad[dst_step, i] = source.grad[src_step, i]


@ti.kernel
def copy2D_grad_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i, j in ti.ndrange(source.shape[1], source.shape[2]):
        dest.grad[dst_step, i, j] = source.grad[src_step, i, j]


@ti.kernel
def copy3D_grad_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i, j, k in ti.ndrange(source.shape[1], source.shape[2], source.shape[3]):
        dest.grad[dst_step, i, j, k] = source.grad[src_step, i, j, k]


# Add grad with time: accumulate gradient from source to destination
@ti.kernel
def add1D_grad_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i in ti.ndrange(source.shape[1]):
        dest.grad[dst_step, i] += source.grad[src_step, i]


@ti.kernel
def add2D_grad_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i, j in ti.ndrange(source.shape[1], source.shape[2]):
        dest.grad[dst_step, i, j] += source.grad[src_step, i, j]


@ti.kernel
def add3D_grad_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i, j, k in ti.ndrange(source.shape[1], source.shape[2], source.shape[3]):
        dest.grad[dst_step, i, j, k] += source.grad[src_step, i, j, k]


# Fill mac grid with time
@ti.kernel
def fill1D_with_time(data: ti.template(), value: ti.template(), time_step: int):
    for i in ti.ndrange(data.shape[1]):
        data[time_step, i] = value


@ti.kernel
def fill2D_with_time(data: ti.template(), value: ti.template(), time_step: int):
    for i, j in ti.ndrange(data.shape[1], data.shape[2]):
        data[time_step, i, j] = value


@ti.kernel
def fill3D_with_time(data: ti.template(), value: ti.template(), time_step: int):
    for i, j, k in ti.ndrange(data.shape[1], data.shape[2], data.shape[3]):
        data[time_step, i, j, k] = value


# Reset Identity
@ti.kernel
def reset_mac_identity2D(horizontal: ti.template(), vertical: ti.template()):
    for i, j in horizontal:
        horizontal[i, j] = ti.Vector([1.0, 0.0])
    for i, j in vertical:
        vertical[i, j] = ti.Vector([0.0, 1.0])


@ti.kernel
def reset_mac_identity2D_with_time(horizontal: ti.template(), vertical: ti.template(), time_step: int):
    for i, j in ti.ndrange(horizontal.shape[1], horizontal.shape[2]):
        horizontal[time_step, i, j] = ti.Vector([1.0, 0.0])
    for i, j in ti.ndrange(vertical.shape[1], vertical.shape[2]):
        vertical[time_step, i, j] = ti.Vector([0.0, 1.0])


@ti.kernel
def reset_mac_identity3D(horizontal: ti.template(), vertical: ti.template(), depth: ti.template()):
    for i, j, k in horizontal:
        horizontal[i, j, k] = ti.Vector([1.0, 0.0, 0.0])
    for i, j, k in vertical:
        vertical[i, j, k] = ti.Vector([0.0, 1.0, 0.0])
    for i, j, k in depth:
        depth[i, j, k] = ti.Vector([0.0, 0.0, 1.0])


@ti.kernel
def reset_mac_identity3D_with_time(horizontal: ti.template(), vertical: ti.template(), depth: ti.template(), time_step: int):
    for i, j, k in ti.ndrange(horizontal.shape[1], horizontal.shape[2], horizontal.shape[3]):
        horizontal[time_step, i, j, k] = ti.Vector([1.0, 0.0, 0.0])
    for i, j, k in ti.ndrange(vertical.shape[1], vertical.shape[2], vertical.shape[3]):
        vertical[time_step, i, j, k] = ti.Vector([0.0, 1.0, 0.0])
    for i, j, k in ti.ndrange(depth.shape[1], depth.shape[2], depth.shape[3]):
        depth[time_step, i, j, k] = ti.Vector([0.0, 0.0, 1.0])


@ti.kernel
def reset_identity2D(data: ti.template()):
    for I in ti.grouped(data):
        data[I] = ti.Matrix.identity(ti.f32, 2)


@ti.kernel
def reset_identity3D(data: ti.template()):
    for I in ti.grouped(data):
        data[I] = ti.Matrix.identity(ti.f32, 3)


# Curl
@ti.kernel
def curl2D(vf: ti.template(), cf: ti.template(), dx: float):
    for i, j in vf:
        vl = sample2D(vf, i - 1, j)
        vr = sample2D(vf, i + 1, j)
        vb = sample2D(vf, i, j - 1)
        vt = sample2D(vf, i, j + 1)
        cf[i, j] = (vr.y - vl.y - vt.x + vb.x) / (2 * dx)


@ti.kernel
def curl3D(vf: ti.template(), cf: ti.template(), dx: float):
    for i, j, k in vf:
        _vl = sample3D(vf, i - 1, j, k)
        _vr = sample3D(vf, i + 1, j, k)
        _vb = sample3D(vf, i, j - 1, k)
        _vt = sample3D(vf, i, j + 1, k)
        _vn = sample3D(vf, i, j, k - 1)
        _vf = sample3D(vf, i, j, k + 1)

        dw_dy = (_vt.z - _vb.z) * 0.5 / dx
        dv_dz = (_vf.y - _vn.y) * 0.5 / dx
        du_dz = (_vf.x - _vn.x) * 0.5 / dx
        dw_dx = (_vr.z - _vl.z) * 0.5 / dx
        dv_dx = (_vr.y - _vl.y) * 0.5 / dx
        du_dy = (_vt.x - _vb.x) * 0.5 / dx

        curl_x = dw_dy - dv_dz
        curl_y = du_dz - dw_dx
        curl_z = dv_dx - du_dy
        cf[i, j, k] = ti.Vector([curl_x, curl_y, curl_z])


# cubic bezier interpolation
@ti.func
def interp_cubic_bezier(P, t):
    """
    P: vector of control points, P0, P1, P2, P3.
    """
    u = 1.0 - t
    b0 = u * u * u
    b1 = 3.0 * u * u * t
    b2 = 3.0 * u * t * t
    b3 = t * t * t
    x = b0 * P[0] + b1 * P[2] + b2 * P[4] + b3 * P[6]
    y = b0 * P[1] + b1 * P[3] + b2 * P[5] + b3 * P[7]
    return x, y


# judge wthether the global field has NAN
def has_nan(field: ti.template()):
    field_np = field.to_numpy()
    nan_indices = np.argwhere(np.isnan(field_np))
    if nan_indices.size > 0:
        return True, tuple(nan_indices[0])
    return False, None
