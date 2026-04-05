import taichi as ti
import level_set_utils
import taichi_utils
from PIL import Image
from scipy.ndimage import zoom
import numpy as np


@ti.func
def angular_vel_func(r, rad, strength):
    r = r + 1e-6
    linear_vel = strength * 1.0 / r * (1.0 - ti.exp(-(r**2) / (rad**2)))
    return 1.0 / r * linear_vel


@ti.kernel
def stripe_func(qf: ti.template(), pf: ti.template(), start: ti.template(), end: ti.template()):
    for i, j in qf:
        if start.x <= pf[i, j].x <= end.x and start.y <= pf[i, j].y <= end.y:
            qf[i, j] = ti.Vector([0.0, 0.0, 0.0])
        else:
            qf[i, j] = ti.Vector([1.0, 1.0, 1.0])


# Smoke initialization functions


@ti.kernel
def sphere_func(qf: ti.template(), pf: ti.template(), center: ti.template(), radius: float):
    for i, j in qf:
        r = (pf[i, j] - center).norm()
        if r <= radius:
            # col = 1.0 - r / radius
            col = 1.0
            qf[i, j] += ti.Vector([col, col, col])


@ti.kernel
def sphere_func_with_time(qf: ti.template(), pf: ti.template(), col: ti.template(), center: ti.template(), radius: float, time_step: int):
    for i, j in ti.ndrange(qf.shape[1], qf.shape[2]):
        r = (pf[i, j] - center).norm()
        if r <= radius:
            qf[time_step, i, j] += col


@ti.kernel
def two_sphere_func(qf: ti.template(), pf: ti.template(), center1: ti.template(), center2: ti.template(), radius: float):
    for i, j in qf:
        r1 = (pf[i, j] - center1).norm()
        r2 = (pf[i, j] - center2).norm()
        if r1 <= radius or r2 <= radius:
            # col = 1.0 - r / radius
            col = 1.0
            qf[i, j] += ti.Vector([col, col, col])


@ti.kernel
def ellipse_func(qf: ti.template(), pf: ti.template(), center: ti.template(), radius_x: float, radius_y: float):
    for i, j in qf:
        d = pf[i, j] - center
        if (d.x / radius_x) ** 2 + (d.y / radius_y) ** 2 <= 1:
            # col = 1.0 - (d.x / radius_x) ** 2 - (d.y / radius_y) ** 2
            col = 1.0
            qf[i, j] += ti.Vector([col, col, col])


@ti.kernel
def square_func_with_time(qf: ti.template(), pf: ti.template(), col: ti.template(), center: ti.template(), size: ti.template(), time_step: int):
    for I in ti.grouped(pf):
        d = pf[I] - center
        if ti.abs(d.x) <= size.x / 2 and ti.abs(d.y) <= size.y / 2:
            qf[time_step, I[0], I[1]] = col


def load_smoke_from_image(qf, img_path):
    """
    Load an image and adapt it to match the shape of qf.
    The image will be resized to (res_y, res_x) automatically.

    Args:
        qf: Taichi field with shape (res_x, res_y, 3) or (res_x, res_y)
        img_path: str, path to the image
    """
    res_x, res_y = qf.shape[0], qf.shape[1]

    # Load image
    img = Image.open(img_path).convert("RGB")

    # Resize image to match qf resolution
    img = img.resize((res_x, res_y), Image.BILINEAR)

    # Convert to numpy and normalize [0,1]
    img_npy = np.asarray(img).astype(np.float32) / 255.0  # shape: (res_x, res_y, 3)
    qf.from_numpy(img_npy)


def load_smoke_from_numpy3D(qf, npy_path):
    """
    Load a 3D numpy array and adapt it to match the shape of qf.
    The array will be resized to qf's resolution automatically.

    Args:
        qf: Taichi field with shape (res_z, res_y, res_x, 3) or (res_z, res_y, res_x)
        npy_path: str, path to the numpy file (.npy)
    """
    res_z, res_y, res_x = qf.shape[0], qf.shape[1], qf.shape[2]

    # Load numpy array
    data = np.load(npy_path)  # shape: (D, H, W, 3) or (D, H, W)
    original_shape = data.shape

    # Determine zoom factors for each axis
    if data.ndim == 4:  # RGB
        zoom_factors = (res_z / original_shape[0], res_y / original_shape[1], res_x / original_shape[2], 1.0)
    else:  # scalar
        zoom_factors = (res_z / original_shape[0], res_y / original_shape[1], res_x / original_shape[2])

    # Resample using scipy.ndimage.zoom (trilinear interpolation)
    data_resampled = zoom(data, zoom_factors, order=1)  # order=1 -> linear

    # Convert to Taichi field
    qf.from_numpy(data_resampled.astype(np.float32))


def resample_field(field: np.ndarray, target_shape: tuple, order: int = 3) -> np.ndarray:
    """
    field: origin field (H,W,C) or (H,W,D,C)
    target_shape: desired spatial shape (H,W) or (H,W,D)
    order: interpolation order for scipy.ndimage.zoom
    """
    ndim = field.ndim
    assert ndim in (3, 4), "Field must be (H,W,C) or (H,W,D,C)"

    # separate spatial dims vs channel dim
    spatial_shape = field.shape[:-1]  # H,W or H,W,D
    C = field.shape[-1]

    # compute zoom factors for spatial dims only
    zoom_factors = [t / s for t, s in zip(target_shape, spatial_shape)]
    zoom_factors.append(1)  # channel dimension not scaled

    field_new = zoom(field, zoom_factors, order=order)
    return field_new


@ti.kernel
def init_grid_u_from_coarse2D(field: ti.template(), coarse_field: ti.template(), dx: float, coarse_dx: float):
    """
    2D version of init_grid_u_from_coarse3D

    field grid locations: (I + 0.5) * dx
    coarse_field grid locations: I * coarse_dx
    """
    for I in ti.grouped(field):
        # convert to coarse-grid floating coordinate
        I_float = (I + 0.5) * dx / coarse_dx

        coarse_I = ti.floor(I_float).cast(int)
        d_I = I_float - coarse_I

        # bilinear interpolation accumulator
        res = ti.Vector([0.0, 0.0])

        for offset_i in ti.static(range(2)):
            for offset_j in ti.static(range(2)):
                wx = 1.0 - ti.abs(d_I.x - offset_i)
                wy = 1.0 - ti.abs(d_I.y - offset_j)
                weight = wx * wy

                res += weight * coarse_field[coarse_I + ti.Vector([offset_i, offset_j])]

        field[I] = res


@ti.kernel
def init_grid_u_from_coarse3D(field: ti.template(), coarse_field: ti.template(), dx: float, coarse_dx: float):
    """
    field grid locations: (I + 0.5) * dx
    coarse_field grid locations: I * coarse_dx
    """
    for I in ti.grouped(field):
        I_float = (I + 0.5) * dx / coarse_dx
        coarse_I = ti.floor(I_float).cast(int)
        d_I = I_float - coarse_I
        # linear interpolation
        res = ti.Vector([0.0, 0.0, 0.0])
        for offset_i in ti.static(range(2)):
            for offset_j in ti.static(range(2)):
                for offset_k in ti.static(range(2)):
                    wx = 1.0 - ti.abs(d_I.x - offset_i)
                    wy = 1.0 - ti.abs(d_I.y - offset_j)
                    wz = 1.0 - ti.abs(d_I.z - offset_k)
                    weight = wx * wy * wz
                    res += weight * coarse_field[coarse_I + ti.Vector([offset_i, offset_j, offset_k])]

        field[I] = res


@ti.func
def cubic_weight(x: float):
    a = -0.5  # Catmull–Rom spline
    x = ti.abs(x)
    w = 0.0
    if x < 1.0:
        w = (a + 2.0) * x**3 - (a + 3.0) * x**2 + 1.0
    elif x < 2.0:
        w = a * x**3 - 5.0 * a * x**2 + 8.0 * a * x - 4.0 * a
    return w


@ti.kernel
def init_grid_u_from_coarse2D_cubic(
    field: ti.template(),
    coarse_field: ti.template(),
    dx: float,
    coarse_dx: float,
):
    """
    Bicubic interpolation from coarse grid to fine grid (2D)

    field grid locations: (I + 0.5) * dx
    coarse_field grid locations: I * coarse_dx
    """
    for I in ti.grouped(field):
        # fine -> coarse continuous coordinate
        I_float = (I + 0.5) * dx / coarse_dx

        base = ti.floor(I_float).cast(int)
        frac = I_float - base

        res = ti.Vector([0.0, 0.0])

        # 4x4 stencil
        for i in ti.static(range(-1, 3)):
            wx = cubic_weight(frac.x - i)
            for j in ti.static(range(-1, 3)):
                wy = cubic_weight(frac.y - j)
                w = wx * wy
                res += w * taichi_utils.sample2D(coarse_field, base[0] + i, base[1] + j)

        field[I] = res


@ti.kernel
def init_grid_u_from_coarse3D_cubic(
    field: ti.template(),
    coarse_field: ti.template(),
    dx: float,
    coarse_dx: float,
):
    """
    Tricubic interpolation from coarse grid to fine grid (3D)

    field grid locations: (I + 0.5) * dx
    coarse_field grid locations: I * coarse_dx
    """
    for I in ti.grouped(field):
        # fine -> coarse continuous coordinate
        I_float = (I + 0.5) * dx / coarse_dx

        base = ti.floor(I_float).cast(int)
        frac = I_float - base

        res = ti.Vector([0.0, 0.0, 0.0])

        # 4x4x4 tricubic stencil
        for i in ti.static(range(-1, 3)):
            wx = cubic_weight(frac.x - i)
            for j in ti.static(range(-1, 3)):
                wy = cubic_weight(frac.y - j)
                for k in ti.static(range(-1, 3)):
                    wz = cubic_weight(frac.z - k)
                    w = wx * wy * wz
                    res += w * taichi_utils.sample3D(coarse_field, base[0] + i, base[1] + j, base[2] + k)

        field[I] = res


# Velocity initialization functions
@ti.kernel
def constant_vel_func2D(vf: ti.template(), value: ti.template()):
    for I in ti.grouped(vf):
        vf[I] = ti.Vector([value[0], value[1]])


@ti.kernel
def constant_vel_func3D(vf: ti.template(), value: ti.template()):
    for I in ti.grouped(vf):
        vf[I] = ti.Vector([value[0], value[1], value[2]])


@ti.kernel
def leapfrog_vel_func(vf: ti.template(), pf: ti.template(), control: ti.template(), control_num: ti.template()):
    """
    Each vortex core is defined as 4-dim vector:
    cs: [x, y].
    ws: [angular velocity].
    ds: [decay rate].

    Input control is a 4K-dim vector, where K is the number of vortex cores.
    """
    for i, j in vf:
        # transform control to vector
        sum = ti.Vector([0.0, 0.0])
        for k in ti.static(range(control_num)):  # static range
            cs = ti.Vector([control[k * 4], control[k * 4 + 1]])
            ws = control[k * 4 + 2]
            ds = ti.exp(control[k * 4 + 3])

            p = pf[i, j] - cs
            r = ti.sqrt(p.x * p.x + p.y * p.y)
            addition = angular_vel_func(r, ds, -0.01) * ws * ti.Vector([-p.y, p.x])
            sum += addition

        vf[i, j] = sum


@ti.kernel
def leapfrog_vel_func_modified(
    vf: ti.template(), pf: ti.template(), control: ti.template(), constant_control: ti.template(), control_num: ti.template()
):
    """
    Each vortex core is defined as 4-dim vector:
    cs: [x, y].
    ws: [angular velocity].
    ds: [decay rate].

    Input control is a 4K-dim vector, where K is the number of vortex cores.
    """
    for i, j in vf:
        # transform control to vector
        sum = ti.Vector([0.0, 0.0])
        for k in ti.static(range(control_num)):  # static range
            cs = ti.Vector([control[k * 4], control[k * 4 + 1]])

            # ? use both learned control and constant control
            ws = constant_control[k * 4 + 2]
            ds = ti.exp(constant_control[k * 4 + 3])

            p = pf[i, j] - cs
            r = ti.sqrt(p.x * p.x + p.y * p.y)
            addition = angular_vel_func(r, ds, -0.01) * ws * ti.Vector([-p.y, p.x])
            sum += addition

        vf[i, j] = sum


def generate_random_vortices_list(
    num_vortices: int,
    pos_range=(0.1, 0.9),
    strength_abs_range=(0.2, 0.6),
    radius_range=(-4.0, -2.0),
    seed=None,
):
    if seed is not None:
        np.random.seed(seed)

    params = np.zeros((num_vortices, 4), dtype=np.float32)

    # center positions
    params[:, 0:2] = np.random.uniform(pos_range[0], pos_range[1], size=(num_vortices, 2))

    # strength (random sign)
    strength_abs = np.random.uniform(strength_abs_range[0], strength_abs_range[1], size=(num_vortices,))
    strength_sign = np.random.choice([-1.0, 1.0], size=(num_vortices,))
    params[:, 2] = strength_abs * strength_sign

    # radius
    params[:, 3] = np.random.uniform(radius_range[0], radius_range[1], size=(num_vortices,))

    return params.reshape(-1)


def generate_8x8_vortex_lattice():
    neg_idx = {
        (0, 0),
        (1, 1),
        (2, 2),
        (3, 3),
    }

    data = []

    for i in range(4):
        for j in range(4):
            x = (i + 1) / 5.0
            y = (j + 1) / 5.0

            strength = -0.5 if (i, j) in neg_idx else 0.5
            radius = -3.912

            data.extend([x, y, strength, radius])

    return np.array(data, dtype=np.float32)


@ti.kernel
def single_vortex_vel_func(vf: ti.template(), pf: ti.template()):
    for i, j in vf:
        p = pf[i, j]
        vx = 2 * ti.sin(ti.math.pi * p.x) * ti.sin(ti.math.pi * p.x) * ti.sin(ti.math.pi * p.y) * ti.cos(ti.math.pi * p.y)
        vy = -2 * ti.sin(ti.math.pi * p.x) * ti.cos(ti.math.pi * p.x) * ti.sin(ti.math.pi * p.y) * ti.sin(ti.math.pi * p.y)
        vf[i, j] = [vx, vy]


@ti.kernel
def leveque_sphere_level_set_func(x: ti.template(), phi: ti.template(), grad_phi: ti.template()):
    center = ti.Vector([0.5, 0.75])
    radius = 0.15
    for I in ti.grouped(x):
        r = x[I] - center
        _phi = r.norm() - radius
        phi[I] = _phi
        grad_phi[I] = r.normalized()


@ti.kernel
def add_vortex_ring(
    vf: ti.template(),
    pf: ti.template(),
    w: float,
    rad: float,
    delta: float,
    c: ti.types.vector(3, float),
    unit_x: ti.types.vector(3, float),
    unit_y: ti.types.vector(3, float),
    num_samples: int,
):
    curve_length = (2 * ti.math.pi * rad) / num_samples  # each sample point controls part of the curve
    for i, j, k in vf:
        for l in range(num_samples):
            theta = l / num_samples * 2 * (ti.math.pi)
            p_sampled = rad * (ti.cos(theta) * unit_x + ti.sin(theta) * unit_y) + c  # position of the sample point
            p_diff = pf[i, j, k] - p_sampled
            r = p_diff.norm()
            w_vector = w * (-ti.sin(theta) * unit_x + ti.cos(theta) * unit_y)
            vf[i, j, k] += curve_length * (-1 / (4 * ti.math.pi * r**3) * (1 - ti.exp(-((r / delta) ** 3)))) * p_diff.cross(w_vector)


# Level set initialization functions


@ti.func
def distance_of_aabb(x, x0, x1):
    phi = ti.cast(0, float)
    if all(x > x0) and all(x < x1):  # (inside)
        phi = (ti.max(x0 - x, x - x1)).max()
    else:  # (outside)
        # Find the closest point (p,q,r) on the surface of the box
        p = ti.zero(x)
        for k in ti.static(range(x.n)):
            if x[k] < x0[k]:
                p[k] = x0[k]
            elif x[k] > x1[k]:
                p[k] = x1[k]
            else:
                p[k] = x[k]
        phi = (x - p).norm()

    return phi


@ti.kernel
def cubic_droplet_level_set_func(x: ti.template(), phi: ti.template(), cell_type: ti.template()):
    x_min = ti.Vector([0.25, 0.25])
    x_max = ti.Vector([0.75, 0.75])

    # one_vec=ti.Vector([1.]*dim)

    # xx_min=one_vec*x_min
    # xx_max=one_vec*x_max

    for I in ti.grouped(x):
        if all(x[I] >= x_min) and all(x[I] < x_max):
            cell_type[I] = level_set_utils.FLUID
        else:
            cell_type[I] = level_set_utils.AIR

        phi[I] = distance_of_aabb(x[I], x_min, x_max)


@ti.kernel
def spherical_droplet_level_set_func(x: ti.template(), phi: ti.template(), cell_type: ti.template()):

    center = ti.Vector([0.5, 0.5])
    radius = 0.25

    for I in ti.grouped(x):
        d = (x[I] - center).norm() - radius

        if d < 0:
            cell_type[I] = level_set_utils.FLUID
        else:
            cell_type[I] = level_set_utils.AIR

        phi[I] = d


@ti.kernel
def droplet_bridge_level_set_func(x: ti.template(), phi: ti.template(), cell_type: ti.template()):

    center0 = ti.Vector([0.275, 0.5])
    center1 = ti.Vector([0.725, 0.5])
    radius = 0.175

    half_thick = 0.08

    # one_vec=ti.Vector([1.]*dim)

    # xx_min=one_vec*x_min
    # xx_max=one_vec*x_max

    for I in ti.grouped(x):
        d0 = (x[I] - center0).norm() - radius
        d1 = (x[I] - center1).norm() - radius
        d2 = ti.abs(x[I][1] - 0.5) - half_thick
        if x[I][0] < center0[0] or x[I][0] > center1[0]:
            d2 = 1e2

        if d0 < 0 or d1 < 0 or d2 < 0:
            cell_type[I] = level_set_utils.FLUID
        else:
            cell_type[I] = level_set_utils.AIR

        phi[I] = min(min(d0, d1), d2)


@ti.kernel
def capsule_droplet_level_set_func(x: ti.template(), phi: ti.template(), cell_type: ti.template()):
    head = ti.Vector([0.4, 0.5])
    tail = ti.Vector([0.6, 0.5])
    radius = 0.2

    vt = (tail - head).normalized()
    ll = (tail - head).norm()

    for I in ti.grouped(x):
        rel = x[I] - head
        lt = rel.dot(vt)
        n = rel - lt * vt
        vn = n.normalized()
        ln = n.norm()

        if lt < 0:
            phi[I] = (x[I] - head).norm() - radius
        elif lt <= ll:
            phi[I] = ln - radius
        else:
            phi[I] = (x[I] - tail).norm() - radius

        if phi[I] <= 0:
            cell_type[I] = level_set_utils.FLUID
        else:
            cell_type[I] = level_set_utils.AIR
