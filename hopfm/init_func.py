import taichi as ti
import level_set_utils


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


@ti.kernel
def sphere_func(qf: ti.template(), pf: ti.template(), center: ti.template(), radius: float):
    for i, j in qf:
        r = (pf[i, j] - center).norm()
        if r <= radius:
            # col = 1.0 - r / radius
            col = 1.0
            qf[i, j] = ti.Vector([col, col, col])
        else:
            qf[i, j] = ti.Vector([0.0, 0.0, 0.0])


@ti.kernel
def two_sphere_func(qf: ti.template(), pf: ti.template(), center1: ti.template(), center2: ti.template(), radius: float):
    for i, j in qf:
        r1 = (pf[i, j] - center1).norm()
        r2 = (pf[i, j] - center2).norm()
        if r1 <= radius or r2 <= radius:
            # col = 1.0 - r / radius
            col = 1.0
            qf[i, j] = ti.Vector([col, col, col])
        else:
            qf[i, j] = ti.Vector([0.0, 0.0, 0.0])


@ti.kernel
def ellipse_func(qf: ti.template(), pf: ti.template(), center: ti.template(), radius_x: float, radius_y: float):
    for i, j in qf:
        d = pf[i, j] - center
        if (d.x / radius_x) ** 2 + (d.y / radius_y) ** 2 <= 1:
            # col = 1.0 - (d.x / radius_x) ** 2 - (d.y / radius_y) ** 2
            col = 1.0
            qf[i, j] = ti.Vector([col, col, col])
        else:
            qf[i, j] = ti.Vector([0.0, 0.0, 0.0])


@ti.kernel
def square_func(qf: ti.template(), pf: ti.template(), center: ti.template(), size_x: float, size_y: float):
    for i, j in qf:
        d = pf[i, j] - center
        if -size_x / 2 <= d.x <= size_x / 2 and -size_y / 2 <= d.y <= size_y / 2:
            # col = 1.0 - d.norm() / size
            col = 1.0
            qf[i, j] = ti.Vector([col, col, col])
        else:
            qf[i, j] = ti.Vector([0.0, 0.0, 0.0])


@ti.kernel
def zero_vel_func(vf: ti.template()):
    for i, j in vf:
        vf[i, j] = ti.Vector([0.0, 0.0])


@ti.kernel
def boundary_vel_func(
    vf: ti.template(),
    mask: ti.template(),
    pf: ti.template(),
    bc: ti.template(),
    soft_size: float,
):
    # ! only support standard rectangle resolution
    # for i, j in vf:
    #     interp_velx = 0.0
    #     interp_vely = 0.0
    #     if pf[i, j].x < soft_size:
    #         interp_velx = bc.data[0][0, j] * (1 - pf[i, j].x / soft_size)
    #     if pf[i, j].x > 1 - soft_size:
    #         interp_velx = bc.data[0][1, j] * (1 - (1 - pf[i, j].x) / soft_size)
    #     if pf[i, j].y < soft_size:
    #         interp_vely = bc.data[1][i, 0] * (1 - pf[i, j].y / soft_size)
    #     if pf[i, j].y > 1 - soft_size:
    #         interp_vely = bc.data[1][i, 0] * (1 - (1 - pf[i, j].y) / soft_size)
    #     vf[i, j] = ti.Vector([interp_velx, interp_vely])
    for i, j in vf:
        interp_velx = 0.0
        interp_vely = 0.0
        maskx = 0.0
        masky = 0.0
        if pf[i, j].x < soft_size:
            maskx = 1 - pf[i, j].x / soft_size
            interp_velx = bc.data[0][0, j]
        if pf[i, j].x > 1 - soft_size:
            maskx = 1 - (1 - pf[i, j].x) / soft_size
            interp_velx = bc.data[0][1, j]

        # ! temporary
        # if pf[i, j].y < soft_size:
        #     masky = 1 - pf[i, j].y / soft_size
        #     interp_vely = bc.data[1][i, 0]
        # if pf[i, j].y > 1 - soft_size:
        #     masky = 1 - (1 - pf[i, j].y) / soft_size
        #     interp_vely = bc.data[1][i, 0]
        vf[i, j] = ti.Vector([interp_velx, interp_vely])
        mask[i, j] = ti.Vector([maskx, masky])


@ti.kernel
def leapfrog_vel_func(vf: ti.template(), pf: ti.template()):
    c1 = ti.Vector([0.25, 0.62])
    c2 = ti.Vector([0.25, 0.38])
    c3 = ti.Vector([0.25, 0.74])
    c4 = ti.Vector([0.25, 0.26])
    cs = [c1, c2, c3, c4]
    w1 = -0.5
    w2 = 0.5
    w3 = -0.5
    w4 = 0.5
    for i, j in vf:
        # c1
        p = pf[i, j] - c1
        r = ti.sqrt(p.x * p.x + p.y * p.y)
        addition = angular_vel_func(r, 0.02, -0.01) * w1 * ti.Vector([-p.y, p.x])
        vf[i, j] = addition
        # c2
        p = pf[i, j] - c2
        r = ti.sqrt(p.x * p.x + p.y * p.y)
        addition = angular_vel_func(r, 0.02, -0.01) * w2 * ti.Vector([-p.y, p.x])
        vf[i, j] += addition
        # c3
        p = pf[i, j] - c3
        r = ti.sqrt(p.x * p.x + p.y * p.y)
        addition = angular_vel_func(r, 0.02, -0.01) * w3 * ti.Vector([-p.y, p.x])
        vf[i, j] += addition
        # c4
        p = pf[i, j] - c4
        r = ti.sqrt(p.x * p.x + p.y * p.y)
        addition = angular_vel_func(r, 0.02, -0.01) * w4 * ti.Vector([-p.y, p.x])
        vf[i, j] += addition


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
