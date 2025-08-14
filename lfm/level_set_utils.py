import taichi as ti

# import taichi_glsl as ts
import numpy as np

FLUID = 0
AIR = 1
SOLID = 2


@ti.func
def estimate_cell_coverage(phi00, phi01, phi10, phi11):
    """
    input: four corners' SDF of a cell
    output: the object coverage of the cell (SDF < 0 area)
    """
    inside = [phi00 <= 0, phi01 <= 0, phi10 <= 0, phi11 <= 0]
    num_inside = int(inside[0]) + int(inside[1]) + int(inside[2]) + int(inside[3])

    # Case 1: all outside
    area = 0.0

    # Case 2: all inside
    if num_inside == 4:
        area = 1.0

    # Case 3: one point inside
    if num_inside == 1:
        if phi00 <= 0:
            t_x = phi00 / (phi00 - phi10)
            t_y = phi00 / (phi00 - phi01)
            area = 0.5 * t_x * t_y
        elif phi01 <= 0:
            t_x = phi01 / (phi01 - phi11)
            t_y = phi01 / (phi01 - phi00)
            area = 0.5 * t_x * t_y
        elif phi10 <= 0:
            t_x = phi10 / (phi10 - phi00)
            t_y = phi10 / (phi10 - phi11)
            area = 0.5 * t_x * t_y
        else:  # phi11 <= 0
            t_x = phi11 / (phi11 - phi01)
            t_y = phi11 / (phi11 - phi10)
            area = 0.5 * t_x * t_y

    # Case 4: two adjacent points inside
    if num_inside == 2:
        # diagonal points
        if (phi00 <= 0 and phi11 <= 0) or (phi01 <= 0 and phi10 <= 0):
            if phi00 <= 0 and phi11 <= 0:
                t0 = phi00 / (phi00 - phi01)  # phi00 -> phi01
                t1 = phi00 / (phi00 - phi10)  # phi00 -> phi10
                area = 0.5 * (t0 + t1)
            else:
                t0 = phi01 / (phi01 - phi00)  # phi01 -> phi00
                t1 = phi01 / (phi01 - phi11)  # phi01 -> phi11
                area = 0.5 * (t0 + t1)
        else:
            # 相邻两点在内部 (矩形切割)
            if phi00 <= 0 and phi01 <= 0:
                t0 = phi00 / (phi00 - phi10)  # phi00 -> phi10
                t1 = phi01 / (phi01 - phi11)  # phi01 -> phi11
                area = 0.5 * (t0 + t1)
            elif phi00 <= 0 and phi10 <= 0:
                t0 = phi00 / (phi00 - phi01)  # phi00 -> phi01
                t1 = phi10 / (phi10 - phi11)  # phi10 -> phi11
                area = 0.5 * (t0 + t1)
            elif phi01 <= 0 and phi11 <= 0:
                t0 = phi01 / (phi01 - phi00)  # phi01 -> phi00
                t1 = phi11 / (phi11 - phi10)  # phi11 -> phi10
                area = 0.5 * (t0 + t1)
            else:  # phi10 <= 0 and phi11 <= 0
                t0 = phi10 / (phi10 - phi00)  # phi10 -> phi00
                t1 = phi11 / (phi11 - phi01)  # phi11 -> phi01
                area = 0.5 * (t0 + t1)

    # Case 5: three points inside
    if num_inside == 3:
        if phi00 > 0:
            t_x = phi00 / (phi00 - phi10)
            t_y = phi00 / (phi00 - phi01)
            area = 1.0 - 0.5 * t_x * t_y
        elif phi01 > 0:
            t_x = phi01 / (phi01 - phi11)
            t_y = phi01 / (phi01 - phi00)
            area = 1.0 - 0.5 * t_x * t_y
        elif phi10 > 0:
            t_x = phi10 / (phi10 - phi00)
            t_y = phi10 / (phi10 - phi11)
            area = 1.0 - 0.5 * t_x * t_y
        else:  # phi11 > 0
            t_x = phi11 / (phi11 - phi01)
            t_y = phi11 / (phi11 - phi10)
            area = 1.0 - 0.5 * t_x * t_y

    return area


@ti.pyfunc
def clamp(x, a, b):
    return max(a, min(b, x))


@ti.func
def sample2D(data, pos):
    tot = data.shape
    # static unfold for efficiency
    if ti.static(len(data.shape) == 2):
        i, j = ti.math.clamp(int(pos[0]), 0, tot[0] - 1), ti.math.clamp(int(pos[1]), 0, tot[1] - 1)
        ip, jp = ti.math.clamp(i + 1, 0, tot[0] - 1), ti.math.clamp(j + 1, 0, tot[1] - 1)
        s, t = ti.math.clamp(pos[0] - i, 0.0, 1.0), ti.math.clamp(pos[1] - j, 0.0, 1.0)
        return (data[i, j] * (1 - s) + data[ip, j] * s) * (1 - t) + (data[i, jp] * (1 - s) + data[ip, jp] * s) * t

    else:
        i, j, k = ti.math.clamp(int(pos[0]), 0, tot[0] - 1), ti.math.clamp(int(pos[1]), 0, tot[1] - 1), ti.math.clamp(int(pos[2]), 0, tot[2] - 1)
        ip, jp, kp = ti.math.clamp(i + 1, 0, tot[0] - 1), ti.math.clamp(j + 1, 0, tot[1] - 1), ti.math.clamp(k + 1, 0, tot[2] - 1)
        s, t, u = ti.math.clamp(pos[0] - i, 0.0, 1.0), ti.math.clamp(pos[1] - j, 0.0, 1.0), ti.math.clamp(pos[2] - k, 0.0, 1.0)
        return ((data[i, j, k] * (1 - s) + data[ip, j, k] * s) * (1 - t) + (data[i, jp, k] * (1 - s) + data[ip, jp, k] * s) * t) * (1 - u) + (
            (data[i, j, kp] * (1 - s) + data[ip, j, kp] * s) * (1 - t) + (data[i, jp, kp] * (1 - s) + data[ip, jp, kp] * s) * t
        ) * u


@ti.func
def splat(data, weights, v, pos, cp):
    tot = data.shape
    dim = len(tot)

    I0 = ti.Vector.zero(int, len(tot))
    I1 = ti.Vector.zero(int, len(tot))
    w = ti.zero(pos)

    for k in ti.static(range(len(tot))):
        I0[k] = ti.math.clamp(int(pos[k]), 0, tot[k] - 1)
        I1[k] = ti.math.clamp(I0[k] + 1, 0, tot[k] - 1)
        w[k] = ti.math.clamp(pos[k] - I0[k], 0.0, 1.0)

    for u in ti.static(ti.grouped(ti.ndrange(*((0, 2),) * len(tot)))):
        dpos = ti.zero(pos)
        I = ti.Vector.zero(int, len(tot))
        W = 1.0
        for k in ti.static(range(len(tot))):
            dpos[k] = (pos[k] - I0[k]) if u[k] == 0 else (pos[k] - I1[k])
            I[k] = I0[k] if u[k] == 0 else I1[k]
            W *= (1 - w[k]) if u[k] == 0 else w[k]
        data[I] += (v + cp.dot(dpos)) * W
        weights[I] += W


@ti.func
def dist_to_seg(ax_, ay_, bx_, by_, px_, py_):
    abx = bx_ - ax_
    aby = by_ - ay_
    denom = ti.max(abx * abx + aby * aby, 1e-12)

    apx = px_ - ax_
    apy = py_ - ay_
    t = (apx * abx + apy * aby) / denom

    t = ti.min(1.0, ti.max(0.0, t))

    cx = ax_ + t * abx
    cy = ay_ + t * aby
    dx_ = px_ - cx
    dy_ = py_ - cy

    dist_sq = dx_ * dx_ + dy_ * dy_
    return ti.sqrt(ti.max(dist_sq, 0.0))


@ti.kernel
def copy(src: ti.template(), dst: ti.template()):
    for I in ti.grouped(src):
        dst[I] = src[I]


@ti.func
def hermite_interp_f(theta):
    return 2 * theta * theta * theta - 3 * theta * theta + 1


@ti.func
def hermite_interp_g(theta):
    return theta * theta * theta - 2 * theta * theta + theta


@ti.func
def hermite_interp(data, grad_phi, grad_grad_phi, pos):
    tot = data.shape
    # static unfold for efficiency
    if ti.static(len(data.shape) == 2):
        i, j = ti.math.clamp(int(pos[0]), 0, tot[0] - 1), ti.math.clamp(int(pos[1]), 0, tot[1] - 1)
        ip, jp = ti.math.clamp(i + 1, 0, tot[0] - 1), ti.math.clamp(j + 1, 0, tot[1] - 1)
        s, t = ti.math.clamp(pos[0] - i, 0.0, 1.0), ti.math.clamp(pos[1] - j, 0.0, 1.0)
        # return hermite_interp_f(s) * hermite_interp_f(t) * data[i, j] + \
        #     hermite_interp_f(s) * hermite_interp_g(t) * grad_phi[i, j][1] + \
        #     hermite_interp_g(s) * hermite_interp_f(t) * grad_phi[i, j][0] + \
        #     hermite_interp_f(s) * hermite_interp_f(1 - t) * data[i, jp] + \
        #     hermite_interp_f(s) * hermite_interp_g(1 - t) * grad_phi[i, jp][1] * (-1) + \
        #     hermite_interp_g(s) * hermite_interp_f(1 - t) * grad_phi[i, jp][0] + \
        #     hermite_interp_f(1 - s) * hermite_interp_f(t) * data[ip, j] + \
        #     hermite_interp_f(1 - s) * hermite_interp_g(t) * grad_phi[ip, j][1] + \
        #     hermite_interp_g(1 - s) * hermite_interp_f(t) * grad_phi[ip, j][0] * (-1) + \
        #     hermite_interp_f(1 - s) * hermite_interp_f(1 - t) * data[ip, jp] + \
        #     hermite_interp_f(1 - s) * hermite_interp_g(1 - t) * grad_phi[ip, jp][1] * (-1) + \
        #     hermite_interp_g(1 - s) * hermite_interp_f(1 - t) * grad_phi[ip, jp][0] * (-1)

        # return hermite_interp_f(s) * hermite_interp_f(t) * data[i, j] + \
        #     hermite_interp_f(s) * hermite_interp_g(t) * grad_phi[i, j][1] + \
        #     hermite_interp_g(s) * hermite_interp_f(t) * grad_phi[i, j][0] + \
        #     hermite_interp_g(s) * hermite_interp_g(t) * grad_grad_phi[i, j] + \
        #     hermite_interp_f(s) * hermite_interp_f(1 - t) * data[i, jp] + \
        #     hermite_interp_f(s) * hermite_interp_g(1 - t) * grad_phi[i, jp][1] * (-1) + \
        #     hermite_interp_g(s) * hermite_interp_f(1 - t) * grad_phi[i, jp][0] + \
        #     hermite_interp_g(s) * hermite_interp_g(1 - t) * grad_grad_phi[i, jp] * (-1) + \
        #     hermite_interp_f(1 - s) * hermite_interp_f(t) * data[ip, j] + \
        #     hermite_interp_f(1 - s) * hermite_interp_g(t) * grad_phi[ip, j][1] + \
        #     hermite_interp_g(1 - s) * hermite_interp_f(t) * grad_phi[ip, j][0] * (-1) + \
        #     hermite_interp_g(1 - s) * hermite_interp_g(t) * grad_grad_phi[ip, j] * (-1) + \
        #     hermite_interp_f(1 - s) * hermite_interp_f(1 - t) * data[ip, jp] + \
        #     hermite_interp_f(1 - s) * hermite_interp_g(1 - t) * grad_phi[ip, jp][1] * (-1) + \
        #     hermite_interp_g(1 - s) * hermite_interp_f(1 - t) * grad_phi[ip, jp][0] * (-1) + \
        #     hermite_interp_g(1 - s) * hermite_interp_g(1 - t) * grad_grad_phi[ip, jp]

        return (
            hermite_interp_f(s) * hermite_interp_f(t) * data[i, j]
            + hermite_interp_f(s) * hermite_interp_f(1 - t) * data[i, jp]
            + hermite_interp_f(1 - s) * hermite_interp_f(t) * data[ip, j]
            + hermite_interp_f(1 - s) * hermite_interp_f(1 - t) * data[ip, jp]
        )
    else:
        pass

        # hermite_interp_f(s) * hermite_interp_f(t) * data[i, j] + \
        # hermite_interp_f(s) * hermite_interp_f(1 - t) * data[i, jp] + \
        # hermite_interp_f(1 - s) * hermite_interp_f(t) * data[ip, j] + \
        # hermite_interp_f(1 - s) * hermite_interp_f(1 - t) * data[ip, jp]
