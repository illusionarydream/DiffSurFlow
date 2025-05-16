import taichi as ti
import torch

# from tensor import *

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


@ti.kernel
def copy_to_with_time(source: ti.template(), dest: ti.template(), time_step: int):
    for I in ti.grouped(source):
        dest[time_step, I] = source[I]


@ti.kernel
def copy_from_with_time(source: ti.template(), dest: ti.template(), time_step: int):
    for I in ti.grouped(dest):
        dest[I] = source[time_step, I]


@ti.kernel
def copy2D_to_with_time(source: ti.template(), dest: ti.template(), time_step: int):
    for i, j in source:
        dest[time_step, i, j] = source[i, j]


@ti.kernel
def copy2D_from_with_time(source: ti.template(), dest: ti.template(), time_step: int):
    for i, j in dest:
        dest[i, j] = source[time_step, i, j]


@ti.kernel
def copy1D_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i in ti.ndrange(source.shape[1]):
        dest[dst_step, i] = source[src_step, i]


@ti.kernel
def copy2D_with_time(source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
    for i, j in ti.ndrange(source.shape[1], source.shape[2]):
        dest[dst_step, i, j] = source[src_step, i, j]


@ti.func
def sample(qf: ti.template(), u: float, v: float):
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


@ti.func
def sample_with_time(qf: ti.template(), u: float, v: float, time_step: int):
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


@ti.kernel
def get_central_vector(horizontal: ti.template(), vertical: ti.template(), central: ti.template()):
    for i, j in central:
        central[i, j].x = 0.5 * (horizontal[i + 1, j] + horizontal[i, j])
        central[i, j].y = 0.5 * (vertical[i, j + 1] + vertical[i, j])


@ti.kernel
def get_central_vector_with_time(horizontal: ti.template(), vertical: ti.template(), central: ti.template(), t: int):
    for i, j in central:
        central[i, j].x = 0.5 * (horizontal[t, i + 1, j] + horizontal[t, i, j])
        central[i, j].y = 0.5 * (vertical[t, i, j + 1] + vertical[t, i, j])


@ti.kernel
def split_central_vector(central: ti.template(), horizontal: ti.template(), vertical: ti.template()):
    for i, j in horizontal:
        r = sample(central, i, j)
        l = sample(central, i - 1, j)
        horizontal[i, j] = 0.5 * (r.x + l.x)
    for i, j in vertical:
        t = sample(central, i, j)
        b = sample(central, i, j - 1)
        vertical[i, j] = 0.5 * (t.y + b.y)


@ti.kernel
def split_central_vector_with_time(central: ti.template(), horizontal: ti.template(), vertical: ti.template(), t: int):
    for i, j in ti.ndrange(horizontal.shape[1], horizontal.shape[2]):
        _r = sample(central, i, j)
        _l = sample(central, i - 1, j)
        horizontal[t, i, j] = 0.5 * (_r.x + _l.x)
    for i, j in ti.ndrange(vertical.shape[1], vertical.shape[2]):
        _t = sample(central, i, j)
        _b = sample(central, i, j - 1)
        vertical[t, i, j] = 0.5 * (_t.y + _b.y)


@ti.kernel
def sizing_function(u: ti.template(), sizing: ti.template(), dx: float):
    u_dim, v_dim = u.shape
    for i, j in u:
        u_l = sample(u, i - 1, j)
        u_r = sample(u, i + 1, j)
        u_t = sample(u, i, j + 1)
        u_b = sample(u, i, j - 1)
        partial_x = 1.0 / (2 * dx) * (u_r - u_l)
        partial_y = 1.0 / (2 * dx) * (u_t - u_b)
        if i == 0:
            partial_x = 1.0 / (2 * dx) * (u_r - 0)
        elif i == u_dim - 1:
            partial_x = 1.0 / (2 * dx) * (0 - u_l)
        if j == 0:
            partial_y = 1.0 / (2 * dx) * (u_t - 0)
        elif j == v_dim - 1:
            partial_y = 1.0 / (2 * dx) * (0 - u_b)

        sizing[i, j] = ti.sqrt(partial_x.x**2 + partial_x.y**2 + partial_y.x**2 + partial_y.y**2)


@ti.kernel
def diffuse_grid(value: ti.template(), tmp: ti.template()):
    for i, j in tmp:
        tmp[i, j] = 0.25 * (sample(value, i + 1, j) + sample(value, i - 1, j) + sample(value, i, j + 1) + sample(value, i, j - 1))
    for i, j in tmp:
        value[i, j] = ti.max(value[i, j], tmp[i, j])


@ti.kernel
def curl(vf: ti.template(), cf: ti.template(), dx: float):
    for i, j in vf:
        vl = sample(vf, i - 1, j)
        vr = sample(vf, i + 1, j)
        vb = sample(vf, i, j - 1)
        vt = sample(vf, i, j + 1)
        cf[i, j] = (vr.y - vl.y - vt.x + vb.x) / (2 * dx)


@ti.kernel
def curl_increment(vf: ti.template(), cf: ti.template(), dx: float):
    for i, j in vf:
        vl = sample(vf, i - 1, j)
        vr = sample(vf, i + 1, j)
        vb = sample(vf, i, j - 1)
        vt = sample(vf, i, j + 1)
        cf[i, j] += (vr.y - vl.y - vt.x + vb.x) / (2 * dx)


# # # # ti and torch conversion # # # #


@ti.kernel
def ti2torch(field: ti.template(), data: ti.types.ndarray()):
    for I in ti.grouped(data):
        data[I] = field[I]


@ti.kernel
def torch2ti(data: ti.types.ndarray(), field: ti.template()):
    for I in ti.grouped(data):
        field[I] = data[I]


@ti.kernel
def torch2ti_grad(grad: ti.types.ndarray(), field: ti.template()):
    for I in ti.grouped(grad):
        field.grad[I] = grad[I]


@ti.kernel
def ti2torch_grad(field: ti.template(), grad: ti.types.ndarray()):
    for I in ti.grouped(grad):
        grad[I] = field.grad[I]


@ti.kernel
def random_initialize(data: ti.types.ndarray()):
    for I in ti.grouped(data):
        data[I] = (ti.random() * 2.0 - 1.0) * 1e-4


@ti.kernel
def fill_with_time2D(data: ti.template(), value: ti.template(), time_step: int):
    for i in ti.ndrange(data.shape[1]):
        data[time_step, i] = value


@ti.kernel
def fill_with_time3D(data: ti.template(), value: ti.template(), time_step: int):
    for i, j in ti.ndrange(data.shape[1], data.shape[2]):
        data[time_step, i, j] = value


@ti.kernel
def fill_with_time2D_grad(data: ti.template(), value: ti.template(), time_step: int):
    for i in ti.ndrange(data.shape[1]):
        data.grad[time_step, i] = value


@ti.kernel
def fill_with_time3D_grad(data: ti.template(), value: ti.template(), time_step: int):
    for i, j in ti.ndrange(data.shape[1], data.shape[2]):
        data.grad[time_step, i, j] = value


@ti.kernel
def fill_with_grad1D(data: ti.template(), value: ti.template()):
    for i in ti.ndrange(data.shape[0]):
        data.grad[i] = value


@ti.kernel
def fill_with_grad2D(data: ti.template(), value: ti.template()):
    for i, j in ti.ndrange(data.shape[0], data.shape[1]):
        data.grad[i, j] = value


@ti.data_oriented
class Utils:

    # Split central vector with time
    @ti.kernel
    def split_central_vector_with_time2D(self, central: ti.template(), horizontal: ti.template(), vertical: ti.template(), t: int):
        for i, j in ti.ndrange(horizontal.shape[1], horizontal.shape[2]):
            _r = sample(central, i, j)
            _l = sample(central, i - 1, j)
            horizontal[t, i, j] = 0.5 * (_r.x + _l.x)
        for i, j in ti.ndrange(vertical.shape[1], vertical.shape[2]):
            _t = sample(central, i, j)
            _b = sample(central, i, j - 1)
            vertical[t, i, j] = 0.5 * (_t.y + _b.y)

    @ti.kernel
    def split_central_vector_with_time3D(
        self, central: ti.template(), horizontal: ti.template(), vertical: ti.template(), depth: ti.template(), t: int
    ):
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

    def split_central_vector_with_time(self, central, mac_u, t: int):
        if ti.static(self.dim) == 2:
            self.split_central_vector_with_time2D(central, mac_u.data[0], mac_u.data[1], t)
        elif ti.static(self.dim) == 3:
            self.split_central_vector_with_time3D(central, mac_u.data[0], mac_u.data[1], mac_u.data[2], t)

    def split_central_vector_with_time__grad(self, central, mac_u, t: int):
        if ti.static(self.dim) == 2:
            self.split_central_vector_with_time2D.grad(central, mac_u.data[0], mac_u.data[1], t)
        elif ti.static(self.dim) == 3:
            self.split_central_vector_with_time3D.grad(central, mac_u.data[0], mac_u.data[1], mac_u.data[2], t)

    #  Get central vector from mac grid with time
    @ti.kernel
    def get_central_vector_with_time2D(self, horizontal: ti.template(), vertical: ti.template(), central: ti.template(), t: int):
        for i, j in central:
            central[i, j].x = 0.5 * (horizontal[t, i + 1, j] + horizontal[t, i, j])
            central[i, j].y = 0.5 * (vertical[t, i, j + 1] + vertical[t, i, j])

    @ti.kernel
    def get_central_vector_with_time3D(
        self, horizontal: ti.template(), vertical: ti.template(), depth: ti.template(), central: ti.template(), t: int
    ):
        for i, j, k in central:
            central[i, j, k].x = 0.5 * (horizontal[t, i + 1, j, k] + horizontal[t, i, j, k])
            central[i, j, k].y = 0.5 * (vertical[t, i, j + 1, k] + vertical[t, i, j, k])
            central[i, j, k].z = 0.5 * (depth[t, i, j, k + 1] + depth[t, i, j, k])

    def get_central_vector_with_time(self, mac_u, central, t: int):
        if ti.static(self.dim) == 2:
            self.get_central_vector_with_time2D(mac_u.data[0], mac_u.data[1], central, t)
        elif ti.static(self.dim) == 3:
            self.get_central_vector_with_time3D(mac_u.data[0], mac_u.data[1], mac_u.data[2], central, t)

    def get_central_vector_with_time__grad(self, mac_u, central, t: int):
        if ti.static(self.dim) == 2:
            self.get_central_vector_with_time2D.grad(mac_u.data[0], mac_u.data[1], central, t)
        elif ti.static(self.dim) == 3:
            self.get_central_vector_with_time3D.grad(mac_u.data[0], mac_u.data[1], mac_u.data[2], central, t)

    # Copy mac grid with time
    @ti.kernel
    def copy2D_with_time(self, source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
        for i, j in ti.ndrange(source.shape[1], source.shape[2]):
            dest[dst_step, i, j] = source[src_step, i, j]

    @ti.kernel
    def copy3D_with_time(self, source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
        for i, j, k in ti.ndrange(source.shape[1], source.shape[2], source.shape[3]):
            dest[dst_step, i, j, k] = source[src_step, i, j, k]

    def copy_mac_with_time(self, source, dest, src_step: int, dst_step: int):
        if ti.static(self.dim) == 2:
            self.copy2D_with_time(source.data[0], dest.data[0], src_step, dst_step)
            self.copy2D_with_time(source.data[1], dest.data[1], src_step, dst_step)
        elif ti.static(self.dim) == 3:
            self.copy3D_with_time(source.data[0], dest.data[0], src_step, dst_step)
            self.copy3D_with_time(source.data[1], dest.data[1], src_step, dst_step)
            self.copy3D_with_time(source.data[2], dest.data[2], src_step, dst_step)

    def copy_mac_with_time__grad(self, source, dest, src_step: int, dst_step: int):
        if ti.static(self.dim) == 2:
            self.copy2D_with_time.grad(source.data[0], dest.data[0], src_step, dst_step)
            self.copy2D_with_time.grad(source.data[1], dest.data[1], src_step, dst_step)
        elif ti.static(self.dim) == 3:
            self.copy3D_with_time.grad(source.data[0], dest.data[0], src_step, dst_step)
            self.copy3D_with_time.grad(source.data[1], dest.data[1], src_step, dst_step)
            self.copy3D_with_time.grad(source.data[2], dest.data[2], src_step, dst_step)

    # Copy particles with time
    @ti.kernel
    def copy_particles_with_time(self, source: ti.template(), dest: ti.template(), src_step: int, dst_step: int):
        for i in ti.ndrange(source.shape[1]):
            dest[dst_step, i] = source[src_step, i]

    # Fill mac grid
    def fill_mac(self, mac, value):
        for d in ti.static(range(self.dim)):
            mac.data[d].fill(value)

    def fill_mac__grad(self, mac, value):
        for d in ti.static(range(self.dim)):
            mac.data[d].grad.fill(value)

    # Fill mac grid with time
    @ti.kernel
    def fill_with_time2D(self, data: ti.template(), value: ti.template(), time_step: int):
        for i, j in ti.ndrange(data.shape[1], data.shape[2]):
            data[time_step, i, j] = value

    @ti.kernel
    def fill_with_time3D(self, data: ti.template(), value: ti.template(), time_step: int):
        for i, j, k in ti.ndrange(data.shape[1], data.shape[2], data.shape[3]):
            data[time_step, i, j, k] = value

    def fill_mac_with_time(self, mac, value, time_step: int):
        if ti.static(self.dim) == 2:
            self.fill_with_time2D(mac.data[0], value, time_step)
            self.fill_with_time2D(mac.data[1], value, time_step)
        elif ti.static(self.dim) == 3:
            self.fill_with_time3D(mac.data[0], value, time_step)
            self.fill_with_time3D(mac.data[1], value, time_step)
            self.fill_with_time3D(mac.data[2], value, time_step)

    def fill_mac_with_time__grad(self, mac, value, time_step: int):
        if ti.static(self.dim) == 2:
            self.fill_with_time2D.grad(mac.data[0], value, time_step)
            self.fill_with_time2D.grad(mac.data[1], value, time_step)
        elif ti.static(self.dim) == 3:
            self.fill_with_time3D.grad(mac.data[0], value, time_step)
            self.fill_with_time3D.grad(mac.data[1], value, time_step)
            self.fill_with_time3D.grad(mac.data[2], value, time_step)

    # Fill particles with time
    @ti.kernel
    def fill_particles_with_time(self, data: ti.template(), value: ti.template(), time_step: int):
        for i in ti.ndrange(data.shape[1]):
            data[time_step, i] = value

    # Curl
    @ti.kernel
    def curl2D(vf: ti.template(), cf: ti.template(), dx: float):
        for i, j in vf:
            vl = sample(vf, i - 1, j)
            vr = sample(vf, i + 1, j)
            vb = sample(vf, i, j - 1)
            vt = sample(vf, i, j + 1)
            cf[i, j] = (vr.y - vl.y - vt.x + vb.x) / (2 * dx)

    @ti.kernel
    def curl3D(self, vf: ti.template(), cf: ti.template(), dx: float):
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

    def curl(self, vf, cf, dx: float):
        if ti.static(self.dim) == 2:
            self.curl2D(vf, cf, dx)
        elif ti.static(self.dim) == 3:
            self.curl3D(vf, cf, dx)

    def curl__grad(self, vf, cf, dx: float):
        if ti.static(self.dim) == 2:
            self.curl2D.grad(vf, cf, dx)
        elif ti.static(self.dim) == 3:
            self.curl3D.grad(vf, cf, dx)

    def __init__(self, dim: int):
        self.dim = dim

        print("Utils:", self.dim)
