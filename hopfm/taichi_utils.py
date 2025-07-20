import taichi as ti
import torch
from mac_field import MacField

utils_dim = 2  # need to be edited, which is used for selecting proper kernel
eps = 1.0e-6
data_type = ti.f32
torch_type = torch.float32


@ti.kernel
def scale_field(a: ti.template(), alpha: float, result: ti.template()):
    for i, j in result:
        result[i, j] = alpha * a[i, j]


@ti.kernel
def add_fields(f1: ti.template(), f2: ti.template(), dest: ti.template(), multiplier: float):
    for I in ti.grouped(dest):
        dest[I] = f1[I] + multiplier * f2[I]


@ti.kernel
def copy_to(source: ti.template(), dest: ti.template()):
    for I in ti.grouped(source):
        dest[I] = source[I]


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


@ti.kernel
def center_coords_func2D(pf: ti.template(), dx: float):
    for i, j in pf:
        pf[i, j] = ti.Vector([i + 0.5, j + 0.5]) * dx


@ti.kernel
def center_coords_func3D(pf: ti.template(), dx: float):
    for i, j, k in pf:
        pf[i, j, k] = ti.Vector([i + 0.5, j + 0.5, k + 0.5]) * dx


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
def get_central_vector(horizontal: ti.template(), vertical: ti.template(), central: ti.template()):
    for i, j in central:
        central[i, j].x = 0.5 * (horizontal[i + 1, j] + horizontal[i, j])
        central[i, j].y = 0.5 * (vertical[i, j + 1] + vertical[i, j])


# split central vector to mac grid
@ti.kernel
def split_central_vector(central: ti.template(), horizontal: ti.template(), vertical: ti.template()):
    for i, j in horizontal:
        r = sample2D(central, i, j)
        l = sample2D(central, i - 1, j)
        horizontal[i, j] = 0.5 * (r.x + l.x)
    for i, j in vertical:
        t = sample2D(central, i, j)
        b = sample2D(central, i, j - 1)
        vertical[i, j] = 0.5 * (t.y + b.y)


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
def split_central_vector_with_time2D(central: ti.template(), horizontal: ti.template(), vertical: ti.template(), t: int):
    for i, j in ti.ndrange(horizontal.shape[1], horizontal.shape[2]):
        _r = sample2D(central, i, j)
        _l = sample2D(central, i - 1, j)
        horizontal[t, i, j] = 0.5 * (_r.x + _l.x)
    for i, j in ti.ndrange(vertical.shape[1], vertical.shape[2]):
        _t = sample2D(central, i, j)
        _b = sample2D(central, i, j - 1)
        vertical[t, i, j] = 0.5 * (_t.y + _b.y)


@ti.kernel
def split_central_vector_with_time3D(central: ti.template(), horizontal: ti.template(), vertical: ti.template(), depth: ti.template(), t: int):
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


def split_central_vector_with_time(central: ti.template(), mac_u: MacField, t: int):
    if ti.static(utils_dim) == 2:
        split_central_vector_with_time2D(central, mac_u.data[0], mac_u.data[1], t)
    elif ti.static(utils_dim) == 3:
        split_central_vector_with_time3D(central, mac_u.data[0], mac_u.data[1], mac_u.data[2], t)


def split_central_vector_with_time__grad(central: ti.template(), mac_u: MacField, t: int):
    if ti.static(utils_dim) == 2:
        split_central_vector_with_time2D.grad(central, mac_u.data[0], mac_u.data[1], t)
    elif ti.static(utils_dim) == 3:
        split_central_vector_with_time3D.grad(central, mac_u.data[0], mac_u.data[1], mac_u.data[2], t)


#  Get central vector from mac grid with time
@ti.kernel
def get_central_vector_with_time2D(horizontal: ti.template(), vertical: ti.template(), central: ti.template(), t: int):
    for i, j in central:
        central[i, j].x = 0.5 * (horizontal[t, i + 1, j] + horizontal[t, i, j])
        central[i, j].y = 0.5 * (vertical[t, i, j + 1] + vertical[t, i, j])


@ti.kernel
def get_central_vector_with_time3D(horizontal: ti.template(), vertical: ti.template(), depth: ti.template(), central: ti.template(), t: int):
    for i, j, k in central:
        central[i, j, k].x = 0.5 * (horizontal[t, i + 1, j, k] + horizontal[t, i, j, k])
        central[i, j, k].y = 0.5 * (vertical[t, i, j + 1, k] + vertical[t, i, j, k])
        central[i, j, k].z = 0.5 * (depth[t, i, j, k + 1] + depth[t, i, j, k])


def get_central_vector_with_time(mac_u: MacField, central: ti.template(), t: int):
    if ti.static(utils_dim) == 2:
        get_central_vector_with_time2D(mac_u.data[0], mac_u.data[1], central, t)
    elif ti.static(utils_dim) == 3:
        get_central_vector_with_time3D(mac_u.data[0], mac_u.data[1], mac_u.data[2], central, t)


def get_central_vector_with_time__grad(mac_u: MacField, central: ti.template(), t: int):
    if ti.static(utils_dim) == 2:
        get_central_vector_with_time2D.grad(mac_u.data[0], mac_u.data[1], central, t)
    elif ti.static(utils_dim) == 3:
        get_central_vector_with_time3D.grad(mac_u.data[0], mac_u.data[1], mac_u.data[2], central, t)


# Copy mac grid with time
@ti.kernel
def copy2D_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i, j in ti.ndrange(source.shape[1], source.shape[2]):
        dest[dst_step, i, j] = source[src_step, i, j]


@ti.kernel
def copy3D_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i, j, k in ti.ndrange(source.shape[1], source.shape[2], source.shape[3]):
        dest[dst_step, i, j, k] = source[src_step, i, j, k]


def copy_mac_with_time(source: MacField, dest: MacField, src_step: int, dst_step: int):
    if ti.static(utils_dim) == 2:
        copy2D_with_time(source.data[0], dest.data[0], src_step, dst_step)
        copy2D_with_time(source.data[1], dest.data[1], src_step, dst_step)
    elif ti.static(utils_dim) == 3:
        copy3D_with_time(source.data[0], dest.data[0], src_step, dst_step)
        copy3D_with_time(source.data[1], dest.data[1], src_step, self.steps_shape[0], dst_step)
        copy3D_with_time(source.data[2], dest.data[2], src_step, dst_step)


def copy_mac_with_time__grad(source: MacField, dest: MacField, src_step: int, dst_step: int):
    if ti.static(utils_dim) == 2:
        copy2D_with_time.grad(source.data[0], dest.data[0], src_step, dst_step)
        copy2D_with_time.grad(source.data[1], dest.data[1], src_step, dst_step)
    elif ti.static(utils_dim) == 3:
        copy3D_with_time.grad(source.data[0], dest.data[0], src_step, dst_step)
        copy3D_with_time.grad(source.data[1], dest.data[1], src_step, dst_step)
        copy3D_with_time.grad(source.data[2], dest.data[2], src_step, dst_step)


# Copy particles with time ( 2D/3D )
@ti.kernel
def copy_particles_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i in ti.ndrange(source.shape[1]):
        dest[dst_step, i] = source[src_step, i]


@ti.kernel
def copy_particles_grad_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i in ti.ndrange(source.shape[1]):
        dest.grad[dst_step, i] = source.grad[src_step, i]


# Fill mac grid
def fill_mac(mac: MacField, value: ti.template()):
    for d in ti.static(range(utils_dim)):
        mac.data[d].fill(value)


def fill_mac__grad(mac: MacField, value: ti.template()):
    for d in ti.static(range(utils_dim)):
        mac.data[d].grad.fill(value)


# Fill mac grid with time
@ti.kernel
def fill_with_time2D(data: ti.template(), value: ti.template(), time_step: int):
    for i, j in ti.ndrange(data.shape[1], data.shape[2]):
        data[time_step, i, j] = value


@ti.kernel
def fill_with_time3D(data: ti.template(), value: ti.template(), time_step: int):
    for i, j, k in ti.ndrange(data.shape[1], data.shape[2], data.shape[3]):
        data[time_step, i, j, k] = value


def fill_mac_with_time(mac: MacField, value: ti.template(), time_step: int):
    if ti.static(utils_dim) == 2:
        fill_with_time2D(mac.data[0], value, time_step)
        fill_with_time2D(mac.data[1], value, time_step)
    elif ti.static(utils_dim) == 3:
        fill_with_time3D(mac.data[0], value, time_step)
        fill_with_time3D(mac.data[1], value, time_step)
        fill_with_time3D(mac.data[2], value, time_step)


def fill_mac_with_time__grad(mac: MacField, value: ti.template(), time_step: int):
    if ti.static(utils_dim) == 2:
        fill_with_time2D.grad(mac.data[0], value, time_step)
        fill_with_time2D.grad(mac.data[1], value, time_step)
    elif ti.static(utils_dim) == 3:
        fill_with_time3D.grad(mac.data[0], value, time_step)
        fill_with_time3D.grad(mac.data[1], value, time_step)
        fill_with_time3D.grad(mac.data[2], value, time_step)


# Fill particles with time ( 2D/3D )
@ti.kernel
def fill_particles_with_time(data: ti.template(), value: ti.template(), time_step: int):
    for i in ti.ndrange(data.shape[1]):
        data[time_step, i] = value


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


def curl(vf: ti.template(), cf: ti.template(), dx: float):
    if ti.static(utils_dim) == 2:
        curl2D(vf, cf, dx)
    elif ti.static(utils_dim) == 3:
        curl3D(vf, cf, dx)


def curl__grad(vf: ti.template(), cf: ti.template(), dx: float):
    if ti.static(utils_dim) == 2:
        curl2D.grad(vf, cf, dx)
    elif ti.static(utils_dim) == 3:
        curl3D.grad(vf, cf, dx)


# * Analysis functions * #
cosine_similarity = []
MSE_similarity = []
magnitude_list = []


@ti.kernel
def compute_cosine_similarity_for_single_step(x: ti.template(), sub_x: ti.template(), similarity: ti.template(), tU: int, tL: int):
    for i in ti.ndrange(x.shape[1]):
        similarity[tU] += x.grad[tL, i].dot(sub_x[tU, i]) / (x.grad[tL, i].norm() * sub_x[tU, i].norm() + 1e-20) * x.grad[tL, i].norm()


@ti.kernel
def compute_MSE_for_single_step(x: ti.template(), sub_x: ti.template(), similarity: ti.template(), tU: int, tL: int):
    for i in ti.ndrange(x.shape[1]):
        similarity[tU] += (x.grad[tL, i] - sub_x[tU, i]).norm_sqr()


@ti.kernel
def compute_magnitude_for_single_step(sub_x: ti.template(), magnitude: ti.template(), tU: int):
    for i in ti.ndrange(sub_x.shape[1]):
        magnitude[tU] += sub_x[tU, i].norm()


@ti.kernel
def compute_magnitude(x: ti.template(), magnitude: ti.template(), tU: int, tL: int):
    for i in ti.ndrange(x.shape[1]):
        magnitude[tU] += x.grad[tL, i].norm()


def compute_similarity(x: ti.template(), sub_x: ti.template(), tL: int, uniform_steps: int):
    """
    Compute the cosine similarity between two vectors
    x: [tL, res]
    sub_x: [0:uniform_steps, res]
    Get the cosine similarity between x.grad and sub_x (from 0 to uniform_steps - 1)
    """
    cosine_field = ti.field(ti.float32, shape=(uniform_steps + 1,))
    MSE_field = ti.field(ti.float32, shape=(uniform_steps + 1,))
    magnitude_field = ti.field(ti.float32, shape=(uniform_steps + 2,))
    for tU in range(uniform_steps + 1):
        compute_cosine_similarity_for_single_step(x, sub_x, cosine_field, tU, tL)
        compute_MSE_for_single_step(x, sub_x, MSE_field, tU, tL)
        compute_magnitude_for_single_step(sub_x, magnitude_field, tU)
    compute_magnitude(x, magnitude_field, uniform_steps + 1, 0)

    for tU in range(uniform_steps, -1, -1):
        if magnitude_field[tU] > 1e-20:
            cosine_similarity.insert(0, cosine_field[tU] / magnitude_field[uniform_steps + 1])
            MSE_similarity.insert(0, MSE_field[tU])
            magnitude_list.insert(0, magnitude_field[tU])

    print(f"Cosine similarity: {cosine_similarity}")
    print(f"MSE similarity: {MSE_similarity}")
    print(f"Magnitude: {magnitude_list}")

    sub_x.fill(0.0)


def compute_single_similarity(m_a: ti.template(), m_aprime: ti.template()):
    cosine_sim = ti.field(ti.float32, shape=(1,))
    MSE_sim = ti.field(ti.float32, shape=(1,))
    magnitude = ti.field(ti.float32, shape=(1,))

    compute_cosine_similarity_for_single_step(m_a, m_aprime, cosine_sim, 0, 0)
    compute_MSE_for_single_step(m_a, m_aprime, MSE_sim, 0, 0)
    compute_magnitude(m_a, magnitude, 0, 0)

    cosine_similarity.insert(0, cosine_sim[0] / magnitude[0])
    MSE_similarity.insert(0, MSE_sim[0])
    print(f"Cosine similarity: {cosine_similarity}")
    print(f"MSE similarity: {MSE_similarity}")

    # clear gradients
    m_aprime.fill(0.0)


# ? debug
@ti.kernel
def copy1D_inside(field: ti.template(), src_step: int, dst_step: int):
    for i in ti.ndrange(field.shape[1]):
        field[dst_step, i] = field[src_step, i]


@ti.kernel
def add1D_inside(field: ti.template(), src_step: int, dst_step: int, multiplier: float):
    for i in ti.ndrange(field.shape[1]):
        field[dst_step, i] += multiplier * field[src_step, i]


@ti.kernel
def copy1D_grad_inside(field: ti.template(), src_step: int, dst_step: int):
    for i in ti.ndrange(field.shape[1]):
        field.grad[dst_step, i] = field.grad[src_step, i]


@ti.kernel
def add1D_grad_inside(field: ti.template(), src_step: int, dst_step: int, multiplier: float):
    for i in ti.ndrange(field.shape[1]):
        field.grad[dst_step, i] += multiplier * field.grad[src_step, i]


@ti.kernel
def add1D_grad_with_time(src: ti.template(), dest: ti.template(), src_step: int, dest_step: int, multiplier: float):
    for i in ti.ndrange(src.shape[1]):
        dest.grad[dest_step, i] += multiplier * src.grad[src_step, i]


@ti.kernel
def copy2D_inside(field: ti.template(), src_step: int, dst_step: int):
    for i, j in ti.ndrange(field.shape[1], field.shape[2]):
        field[dst_step, i, j] = field[src_step, i, j]
