from taichi_utils import *
import level_set_utils


@ti.data_oriented
class GridInterpolator:
    # linear intp kernel
    @ti.func
    def N_1(self, x):
        return 1.0 - ti.abs(x)

    @ti.func
    def dN_1(self, x):
        result = -1.0
        if x < 0.0:
            result = 1.0
        return result

    # polynomial intp kernel: spline interpolation
    @ti.func
    def N_2(self, x):
        result = 0.0
        abs_x = ti.abs(x)
        if abs_x < 0.5:
            result = 3.0 / 4.0 - abs_x**2
        elif abs_x < 1.5:
            result = 0.5 * (3.0 / 2.0 - abs_x) ** 2
        return result

    @ti.func
    def dN_2(self, x):
        result = 0.0
        abs_x = ti.abs(x)
        if abs_x < 0.5:
            result = -2 * abs_x
        elif abs_x < 1.5:
            result = 0.5 * (2 * abs_x - 3)
        if x < 0.0:  # if x < 0 then abs_x is -1 * x
            result *= -1
        return result

    @ti.func
    def d2N_2(self, x):
        result = 0.0
        abs_x = ti.abs(x)
        if abs_x < 0.5:
            result = -2
        elif abs_x < 1.5:
            result = 1
        return result

    # cubic intp kernel
    @ti.func
    def N_3(self, x):
        result = 0.0
        abs_x = ti.abs(x)
        if abs_x < 1.0:
            result = 0.5 * abs_x**3 - abs_x**2 + 2.0 / 3.0
        elif abs_x < 2.0:
            result = 1.0 / 6.0 * (2.0 - abs_x) ** 3
        return result

    @ti.func
    def dN_3(self, x):
        result = 0.0
        # abs_x = ti.abs(x)
        if x < -2:
            pass
        elif x < -1:  # [-2,-1]
            result = 0.5 * (2 + x) ** 2
        elif x < 0:  # [-1,0]
            result = -1.5 * x**2 - 2 * x
        elif x < 1.0:  # [0,1]
            result = 1.5 * x**2 - 2 * x
        elif x < 2.0:  # [1,2]
            result = -0.5 * (2 - x) ** 2
        return result

    @ti.func
    def d2N_3(self, x):
        result = 0.0
        if x < -2:
            pass
        elif x < -1:  # [-2,-1]
            result = 2 + x
        elif x < 0:  # [-1,0]
            result = -3 * x - 2
        elif x < 1.0:  # [0,1]
            result = 3 * x - 2
        elif x < 2.0:  # [1,2]
            result = 2 - x
        return result

    @ti.func
    def interp_macu_2_grad2D(self, vf, alpha, p, time_step, BL_x=0.5, BL_y=0.5):
        """
        vf: velocity field, (time_step, u_dim, v_dim)
        p: particle position, (x, y)
        alpha: fluid permeability, (u_dim, v_dim)
        return Interpolated value and gradient
        """
        u_dim, v_dim = vf.shape[1], vf.shape[2]  # since the zero-th dimension is time

        inv_dx = 1.0 / self.dx
        u, v = p * inv_dx
        u = u - BL_x
        v = v - BL_y

        s = ti.max(eps, ti.min(u, u_dim - self.intp_order + 1 - eps))
        t = ti.max(eps, ti.min(v, v_dim - self.intp_order + 1 - eps))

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
        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                value = sample2D_with_time(vf, iu + i, iv + j, time_step) * sample2D(alpha, iu + i, iv + j)
                partial_x += inv_dx * value * dw_x[i] * w_y[j]
                partial_y += inv_dx * value * w_x[i] * dw_y[j]
                interped += value * w_x[i] * w_y[j]

        return interped, ti.Vector([partial_x, partial_y])

    @ti.func
    def interp_macu_2_grad2D_adjoint(self, interped_adj, partial_adj, vf, alpha, p, time_step, BL_x=0.5, BL_y=0.5):
        """
        Input: interped.adj, [partial_x.adj, partial_y.adj], original input and output
        Output: vf.adj(accumulated), alpha.adj(acumulated), p.adj(return)
        """
        u_dim, v_dim = vf.shape[1], vf.shape[2]  # since the zero-th dimension is time

        inv_dx = 1.0 / self.dx
        u, v = p * inv_dx
        u = u - BL_x
        v = v - BL_y

        u_upper, v_upper = u_dim - self.intp_order + 1 - eps, v_dim - self.intp_order + 1 - eps
        s = ti.max(eps, ti.min(u, u_upper))
        t = ti.max(eps, ti.min(v, v_upper))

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
        d2w_x = ti.Vector(
            [
                2.0 - ds,
                3.0 * ds - 5,
                -3.0 * ds + 4,
                ds - 1.0,
            ]
        )
        d2w_y = ti.Vector(
            [
                2.0 - dt,
                3.0 * dt - 5,
                -3.0 * dt + 4,
                dt - 1.0,
            ]
        )

        p_adj = ti.Vector([0.0, 0.0])

        # loop over 16 indices
        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                ii = ti.max(0, ti.min(int(iu + i), u_dim - 1))
                jj = ti.max(0, ti.min(int(iv + j), v_dim - 1))

                # auxiliary variables
                value = alpha[ii, jj] * vf[time_step, ii, jj]
                w_xy, w_dxdy = w_x[i] * w_y[j], dw_x[i] * dw_y[j]
                w_dxy, w_xdy = dw_x[i] * w_y[j], w_x[i] * dw_y[j]
                w_d2xy, w_xd2y = d2w_x[i] * w_y[j], w_x[i] * d2w_y[j]

                # interped.adj -> vf.adj, alpha.adj, p.adj
                vf.grad[time_step, ii, jj] += interped_adj * alpha[ii, jj] * w_xy
                alpha.grad[ii, jj] += interped_adj * vf[time_step, ii, jj] * w_xy
                p_adj += interped_adj * value * ti.Vector([w_dxy, w_xdy])

                # partial_x.adj, partial_y.adj -> vf.adj, alpha.adj, p.adj
                vf.grad[time_step, ii, jj] += (partial_adj[0] * dw_x[i] * w_y[j] + partial_adj[1] * w_x[i] * dw_y[j]) * alpha[ii, jj] * inv_dx
                alpha.grad[ii, jj] += (partial_adj[0] * dw_x[i] * w_y[j] + partial_adj[1] * w_x[i] * dw_y[j]) * vf[time_step, ii, jj] * inv_dx
                p_adj += (partial_adj[0] * ti.Vector([w_d2xy, w_dxdy]) + partial_adj[1] * ti.Vector([w_dxdy, w_xd2y])) * value * inv_dx

        # p_adj still [ds.adj, dt.adj] -> p.adj
        p_adj[0] = p_adj[0] if eps < u < u_upper else 0
        p_adj[1] = p_adj[1] if eps < v < v_upper else 0
        p_adj *= inv_dx

        return p_adj

    @ti.func
    def interp_macu_2_grad3D(self, vf, alpha, p, time_step, BL_x=0.5, BL_y=0.5, BL_z=0.5):
        """
        vf: velocity field, (time_step, u_dim, v_dim, w_dim)
        p: particle position, (x, y, z)
        alpha: fluid permeability, (u_dim, v_dim, w_dim)
        return Interpolated value and gradient
        """
        u_dim, v_dim, w_dim = vf.shape[1], vf.shape[2], vf.shape[3]  # since the zero-th dimension is time

        inv_dx = 1.0 / self.dx
        u, v, w = p * inv_dx
        u = u - BL_x
        v = v - BL_y
        w = w - BL_z

        s = ti.max(eps, ti.min(u, u_dim - self.intp_order + 1 - eps))
        t = ti.max(eps, ti.min(v, v_dim - self.intp_order + 1 - eps))
        r = ti.max(eps, ti.min(w, w_dim - self.intp_order + 1 - eps))

        # floor
        iu, iv, iw = ti.floor(s - 0.5), ti.floor(t - 0.5), ti.floor(r - 0.5)
        ds, dt, dr = s - iu, t - iv, r - iw

        # 3rd order spline(default)
        w_x = ti.Vector(
            [
                0.5 * (1.5 - ds) ** 2,
                0.75 - (1.0 - ds) ** 2,
                0.5 * (ds - 0.5) ** 2,
            ]
        )
        w_y = ti.Vector(
            [
                0.5 * (1.5 - dt) ** 2,
                0.75 - (1.0 - dt) ** 2,
                0.5 * (dt - 0.5) ** 2,
            ]
        )
        w_z = ti.Vector(
            [
                0.5 * (1.5 - dr) ** 2,
                0.75 - (1.0 - dr) ** 2,
                0.5 * (dr - 0.5) ** 2,
            ]
        )

        dw_x = ti.Vector(
            [
                (ds - 1.5),
                2.0 * (1.0 - ds),
                (ds - 0.5),
            ]
        )
        dw_y = ti.Vector(
            [
                (dt - 1.5),
                2.0 * (1.0 - dt),
                (dt - 0.5),
            ]
        )
        dw_z = ti.Vector(
            [
                (dr - 1.5),
                2.0 * (1.0 - dr),
                (dr - 0.5),
            ]
        )

        partial_x = 0.0
        partial_y = 0.0
        partial_z = 0.0
        interped = 0.0

        # loop over 16 indices
        for i in ti.static(range(self.shape_min, self.shape_max)):
            for j in ti.static(range(self.shape_min, self.shape_max)):
                for k in ti.static(range(self.shape_min, self.shape_max)):
                    value = sample3D_with_time(vf, iu + i, iv + j, iw + k, time_step) * sample3D(alpha, iu + i, iv + j, iw + k)
                    partial_x += inv_dx * value * dw_x[i] * w_y[j] * w_z[k]
                    partial_y += inv_dx * value * w_x[i] * dw_y[j] * w_z[k]
                    partial_z += inv_dx * value * w_x[i] * w_y[j] * dw_z[k]
                    interped += value * w_x[i] * w_y[j] * w_z[k]

        return interped, ti.Vector([partial_x, partial_y, partial_z])

    @ti.func
    def interp_P2G2D(self, vf, p, m, grad_m, p2g_w, time_step, BL_x=0.5, BL_y=0.5, D_idx=0):
        """
        vf: velocity field, (time_step, u_dim, v_dim)
        p: particle position, (x, y)
        m: particle momentum, scalar
        grad_m: gradient of particle momentum, scalar
        w: P2G weight, (time_step, u_dim, v_dim)
        """
        inv_dx = 1.0 / self.dx
        u_dim, v_dim = vf.shape[1], vf.shape[2]  # since the zero-th dimension is time

        u, v = p * inv_dx
        u = u - BL_x
        v = v - BL_y

        # floor
        iu, iv = ti.floor(u - 1.0), ti.floor(v - 1.0)
        ds, dt = u - iu, v - iv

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

        # loop over 16 indices
        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                ii, jj = int(iu + i + eps), int(iv + j + eps)
                if 0 <= ii < u_dim and 0 <= jj < v_dim:
                    weight = w_x[i] * w_y[j]
                    dpos = ti.Vector([ii - u, jj - v]) * self.dx
                    delta = grad_m[D_idx, :].dot(dpos)

                    p2g_w[time_step, ii, jj] += weight
                    if self.use_APIC:
                        vf[time_step, ii, jj] += (m[D_idx] + delta) * weight
                    else:
                        vf[time_step, ii, jj] += (m[D_idx]) * weight

    @ti.func
    def interp_P2G2D_adjoint(self, vf, p, m, grad_m, p2g_w, time_step, BL_x=0.5, BL_y=0.5, D_idx=0):
        """
        Input: vf.adj, p2g_w.adj, original input and output
        Output: p.adj(returned), m.adj(returned), grad_m.adj(returned)
        """
        inv_dx = 1.0 / self.dx
        u_dim, v_dim = vf.shape[1], vf.shape[2]  # since the zero-th dimension is time

        u, v = p * inv_dx
        u = u - BL_x
        v = v - BL_y

        # floor
        iu, iv = ti.floor(u - 1.0), ti.floor(v - 1.0)
        ds, dt = u - iu, v - iv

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

        p_adj = ti.Vector([0.0, 0.0])
        m_adj, grad_m_adj = 0.0, ti.Vector([0.0, 0.0])

        # loop over 16 indices
        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                ii, jj = int(iu + i + eps), int(iv + j + eps)
                if 0 <= ii < u_dim and 0 <= jj < v_dim:
                    w_xy = w_x[i] * w_y[j]
                    w_dxy, w_xdy = dw_x[i] * w_y[j], w_x[i] * dw_y[j]
                    dpos = ti.Vector([ii - u, jj - v]) * self.dx

                    # p2g_w.adj -> p.adj
                    p_adj += p2g_w.grad[time_step, ii, jj] * ti.Vector([w_dxy, w_xdy]) * inv_dx

                    # vf.adj -> m.adj, grad_m.adj, p.adj
                    m_adj += vf.grad[time_step, ii, jj] * w_xy
                    if self.use_APIC:
                        grad_m_adj += vf.grad[time_step, ii, jj] * w_xy * dpos
                        p_adj += (
                            vf.grad[time_step, ii, jj] * ti.Vector([w_dxy, w_xdy]) * (m[D_idx] + grad_m[D_idx, :].dot(dpos)) * inv_dx
                            - vf.grad[time_step, ii, jj] * w_xy * grad_m[D_idx, :]
                        )
                    else:
                        p_adj += vf.grad[time_step, ii, jj] * ti.Vector([w_dxy, w_xdy]) * m[D_idx] * inv_dx

        return p_adj, m_adj, grad_m_adj

    @ti.func
    def interp_P2G3D(self, vf, p, m, grad_m, p2g_w, time_step, BL_x=0.5, BL_y=0.5, BL_z=0.5, D_idx=0):
        """
        vf: velocity field, (time_step, u_dim, v_dim, w_dim)
        p: particle position, (x, y, z)
        m: particle momentum, scalar
        grad_m: gradient of particle momentum, scalar
        w: P2G weight, (time_step, u_dim, v_dim, w_dim)
        """
        u_dim, v_dim, w_dim = vf.shape[1], vf.shape[2], vf.shape[3]  # since the zero-th dimension is time

        u, v, w = p / self.dx
        u = u - BL_x
        v = v - BL_y
        w = w - BL_z

        # floor
        iu, iv, iw = ti.floor(u - 0.5), ti.floor(v - 0.5), ti.floor(w - 0.5)
        ds, dt, dr = u - iu, v - iv, w - iw

        w_x = ti.Vector(
            [
                0.5 * (1.5 - ds) ** 2,
                0.75 - (1.0 - ds) ** 2,
                0.5 * (ds - 0.5) ** 2,
            ]
        )
        w_y = ti.Vector(
            [
                0.5 * (1.5 - dt) ** 2,
                0.75 - (1.0 - dt) ** 2,
                0.5 * (dt - 0.5) ** 2,
            ]
        )
        w_z = ti.Vector(
            [
                0.5 * (1.5 - dr) ** 2,
                0.75 - (1.0 - dr) ** 2,
                0.5 * (dr - 0.5) ** 2,
            ]
        )

        # loop over 16 indices
        for i in ti.static(range(self.shape_min, self.shape_max)):
            for j in ti.static(range(self.shape_min, self.shape_max)):
                for k in ti.static(range(self.shape_min, self.shape_max)):
                    ii, jj, kk = int(iu + i + eps), int(iv + j + eps), int(iw + k + eps)
                    if 0 <= ii < u_dim and 0 <= jj < v_dim and 0 <= kk < w_dim:
                        weight = w_x[i] * w_y[j] * w_z[k]
                        dpos = ti.Vector([ii - u, jj - v, kk - w]) * self.dx
                        delta = grad_m[D_idx, :].dot(dpos)

                        p2g_w[time_step, ii, jj, kk] += weight
                        if self.use_APIC:
                            vf[time_step, ii, jj, kk] += (m[D_idx] + delta) * weight
                        else:
                            vf[time_step, ii, jj, kk] += (m[D_idx]) * weight

    @ti.func
    def interp_ctr2D(self, ctr_X, p, output_i, output_j, time_step, BL_x=0.5, BL_y=0.5):
        u_dim, v_dim = ctr_X.shape[1], ctr_X.shape[2]

        inv_dx = 1.0 / self.dx
        u, v = p * inv_dx
        u = u - BL_x
        v = v - BL_y

        s = ti.max(eps, ti.min(u, u_dim - 2 - eps))
        t = ti.max(eps, ti.min(v, v_dim - 2 - eps))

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

        interp_res = ti.Vector([0.0, 0.0, 0.0])
        weight = 0.0
        for i in ti.static(range(self.shape_min, self.shape_max)):
            for j in ti.static(range(self.shape_min, self.shape_max)):
                if sample2D(self.cell_type, iu + i, iv + j) == level_set_utils.FLUID:
                    value = sample2D_with_time(ctr_X, iu + i, iv + j, time_step)
                    interp_res += value * w_x[i] * w_y[j]
                    weight += w_x[i] * w_y[j]

        ctr_X[time_step + 1, output_i, output_j] = interp_res / (weight + eps)

    @ti.func
    def interp_u_MAC_grad2D(self, u_x, u_y, p, time_step):
        u_x_p, grad_u_x_p = self.interp_macu_2_grad2D(u_x, self.mac_alpha[0].data[0], p, time_step, BL_x=0.0, BL_y=0.5)
        u_y_p, grad_u_y_p = self.interp_macu_2_grad2D(u_y, self.mac_alpha[0].data[1], p, time_step, BL_x=0.5, BL_y=0.0)
        return ti.Vector([u_x_p, u_y_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p])

    @ti.func
    def interp_u_MAC_grad2D_adjoint(self, u_p_adj, grad_u_p_adj, u_x, u_y, p, time_step):
        """
        Input: u_x_p.adj, u_y_p.adj, [grad_u_x_p.adj, grad_u_y_p.adj], original input and output
        Output: u_x.adj(accumulated), u_y.adj(acumulated), p.adj(return)
        """
        p_adj = ti.Vector([0.0, 0.0])
        p_adj += self.interp_macu_2_grad2D_adjoint(u_p_adj[0], grad_u_p_adj[0, :], u_x, self.mac_alpha[0].data[0], p, time_step, BL_x=0.0, BL_y=0.5)
        p_adj += self.interp_macu_2_grad2D_adjoint(u_p_adj[1], grad_u_p_adj[1, :], u_y, self.mac_alpha[0].data[1], p, time_step, BL_x=0.5, BL_y=0.0)
        return p_adj

    @ti.func
    def interp_u_MAC_grad3D(self, u_x, u_y, u_z, p, time_step):
        u_x_p, grad_u_x_p = self.interp_macu_2_grad3D(u_x, self.mac_alpha[0].data[0], p, time_step, BL_x=0.0, BL_y=0.5, BL_z=0.5)
        u_y_p, grad_u_y_p = self.interp_macu_2_grad3D(u_y, self.mac_alpha[0].data[1], p, time_step, BL_x=0.5, BL_y=0.0, BL_z=0.5)
        u_z_p, grad_u_z_p = self.interp_macu_2_grad3D(u_z, self.mac_alpha[0].data[2], p, time_step, BL_x=0.5, BL_y=0.5, BL_z=0.0)
        return ti.Vector([u_x_p, u_y_p, u_z_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p, grad_u_z_p])

    def __init__(self, dim, dx, mac_alpha, cell_type, use_APIC):
        self.dim = dim
        self.dx = dx
        self.mac_alpha = mac_alpha
        self.cell_type = cell_type
        self.use_APIC = use_APIC

        if ti.static(self.dim == 2):
            self.intp_order = 3
            self.shape_min = 0
            self.shape_max = 4
            self.interp_u_MAC_grad = self.interp_u_MAC_grad2D
            self.interp_P2G = self.interp_P2G2D
        elif ti.static(self.dim == 3):
            self.intp_order = 2
            self.shape_min = 0
            self.shape_max = 3
            self.interp_u_MAC_grad = self.interp_u_MAC_grad3D
            self.interp_P2G = self.interp_P2G3D

        print("intp", self.dim, self.shape_min, self.shape_max, self.intp_order)
