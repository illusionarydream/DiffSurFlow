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
    def interp_macu_2_grad2D(self, vf, p, time_step, BL_x=0.5, BL_y=0.5):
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
        # ! autodiff should use ti.static to avoid dynamic allocation
        for i in ti.static(range(self.shape_min, self.shape_max)):
            for j in ti.static(range(self.shape_min, self.shape_max)):
                value = sample2D_with_time(vf, iu + i, iv + j, time_step)
                partial_x += inv_dx * value * dw_x[i] * w_y[j]
                partial_y += inv_dx * value * w_x[i] * dw_y[j]
                interped += value * w_x[i] * w_y[j]

        return interped, ti.Vector([partial_x, partial_y])

    @ti.func
    def interp_macu_2_grad2D_adjoint(self, interped_adj, partial_adj, vf, p, time_step, BL_x=0.5, BL_y=0.5, use_update_vf=True):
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
                # ii = ti.max(0, ti.min(int(iu + i), u_dim - 1))
                # jj = ti.max(0, ti.min(int(iv + j), v_dim - 1))

                ii, jj = int(iu + i), int(iv + j)
                if 1 <= ii < u_dim - 1 and 1 <= jj < v_dim - 1:  # ! boundary stablility trick, which may cause inaccuraccy gradient in boundary
                    # auxiliary variables
                    value = vf[time_step, ii, jj]
                    w_xy, w_dxdy = w_x[i] * w_y[j], dw_x[i] * dw_y[j]
                    w_dxy, w_xdy = dw_x[i] * w_y[j], w_x[i] * dw_y[j]
                    w_d2xy, w_xd2y = d2w_x[i] * w_y[j], w_x[i] * d2w_y[j]

                    # interped.adj -> vf.adj, alpha.adj, p.adj
                    if use_update_vf:
                        vf.grad[time_step, ii, jj] += interped_adj * w_xy
                    p_adj += interped_adj * value * ti.Vector([w_dxy, w_xdy])

                    # partial_x.adj, partial_y.adj -> vf.adj, alpha.adj, p.adj
                    if use_update_vf:
                        vf.grad[time_step, ii, jj] += (partial_adj[0] * w_dxy + partial_adj[1] * w_xdy) * inv_dx
                    p_adj += (partial_adj[0] * ti.Vector([w_d2xy, w_dxdy]) + partial_adj[1] * ti.Vector([w_dxdy, w_xd2y])) * value * inv_dx

        # p_adj still [ds.adj, dt.adj] -> p.adj
        p_adj[0] = p_adj[0] if eps < u < u_upper else 0
        p_adj[1] = p_adj[1] if eps < v < v_upper else 0
        p_adj *= inv_dx

        return p_adj

    @ti.func
    def interp_macu_3_grad3D(self, vf, p, alpha, time_step, BL_x=0.5, BL_y=0.5, BL_z=0.5):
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
        iu, iv, iw = ti.floor(s - 1.0), ti.floor(t - 1.0), ti.floor(r - 1.0)
        ds, dt, dr = s - iu, t - iv, r - iw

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
        w_z = ti.Vector(
            [
                1.0 / 6.0 * (2.0 - dr) ** 3,
                2.0 / 3.0 - (dr - 1.0) ** 2 + 0.5 * (dr - 1.0) ** 3,
                2.0 / 3.0 - (dr - 2.0) ** 2 - 0.5 * (dr - 2.0) ** 3,
                1.0 / 6.0 * (dr - 1.0) ** 3,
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
        dw_z = ti.Vector(
            [
                -0.5 * (2.0 - dr) ** 2,
                1.5 * (dr - 1.0) ** 2 - 2.0 * (dr - 1.0),
                -1.5 * (dr - 2.0) ** 2 - 2.0 * (dr - 2.0),
                0.5 * (dr - 1.0) ** 2,
            ]
        )

        partial_x = 0.0
        partial_y = 0.0
        partial_z = 0.0
        interped = 0.0
        alpha_sum = 0.0
        threshold = 1.0

        # loop over 16 indices
        # for i in ti.static(range(self.shape_min, self.shape_max)):
        #     for j in ti.static(range(self.shape_min, self.shape_max)):
        #         for k in ti.static(range(self.shape_min, self.shape_max)):
        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                for k in range(self.shape_min, self.shape_max):
                    ii, jj, kk = iu + i, iv + j, iw + k
                    # ? debug: avoid boundary unstability
                    # alpha_value = sample3D(alpha, ii, jj, kk) if 0 < ii < u_dim - 1 and 0 < jj < v_dim - 1 and 0 < kk < w_dim - 1 else 1.0
                    alpha_value = sample3D(alpha, ii, jj, kk)
                    value = sample3D_with_time(vf, ii, jj, kk, time_step) * alpha_value
                    alpha_sum += alpha_value * w_x[i] * w_y[j] * w_z[k]

                    # value = sample3D_with_time(vf, iu + i, iv + j, iw + k, time_step)

                    partial_x += inv_dx * value * dw_x[i] * w_y[j] * w_z[k]
                    partial_y += inv_dx * value * w_x[i] * dw_y[j] * w_z[k]
                    partial_z += inv_dx * value * w_x[i] * w_y[j] * dw_z[k]
                    interped += value * w_x[i] * w_y[j] * w_z[k]

        # interped /= ti.max(alpha_sum, threshold)

        # for i in range(self.shape_min, self.shape_max):
        #     for j in range(self.shape_min, self.shape_max):
        #         for k in range(self.shape_min, self.shape_max):
        #             value = sample3D_with_time(vf, iu + i, iv + j, iw + k, time_step) * sample3D(alpha, iu + i, iv + j, iw + k)

        #             partial_x += inv_dx * (value - interped) * dw_x[i] * w_y[j] * w_z[k]
        #             partial_y += inv_dx * (value - interped) * w_x[i] * dw_y[j] * w_z[k]
        #             partial_z += inv_dx * (value - interped) * w_x[i] * w_y[j] * dw_z[k]

        # partial_x /= ti.max(alpha_sum, threshold)
        # partial_y /= ti.max(alpha_sum, threshold)
        # partial_z /= ti.max(alpha_sum, threshold)

        return interped, ti.Vector([partial_x, partial_y, partial_z])

    @ti.func
    def interp_macu_3_grad_mls3D(self, vf, p, alpha, time_step, BL_x=0.5, BL_y=0.5, BL_z=0.5, support_radius=2.0):
        """
        vf: velocity field, (time_step, u_dim, v_dim, w_dim)
        p: particle position, (x, y, z)
        alpha: permeability field, (u_dim, v_dim, w_dim)
        return: interpolated value and gradient
        """
        u_dim, v_dim, w_dim = vf.shape[1], vf.shape[2], vf.shape[3]
        inv_dx = 1.0 / self.dx
        px, py, pz = p * inv_dx  # convert to grid space
        px -= BL_x
        py -= BL_y
        pz -= BL_z

        # determine integer bounds for local neighborhood
        i_min = ti.max(0, int(ti.floor(px - support_radius)))
        j_min = ti.max(0, int(ti.floor(py - support_radius)))
        k_min = ti.max(0, int(ti.floor(pz - support_radius)))
        i_max = ti.min(u_dim - 1, int(ti.ceil(px + support_radius)))
        j_max = ti.min(v_dim - 1, int(ti.ceil(py + support_radius)))
        k_max = ti.min(w_dim - 1, int(ti.ceil(pz + support_radius)))

        # --- initialize MLS sums ---
        A = ti.Matrix.zero(ti.f32, 4, 4)  # for linear MLS: [1, x, y, z]
        b = ti.Vector.zero(ti.f32, 4)
        # optional: for gradient, store derivative basis
        # basis = [1, dx, dy, dz] as columns

        # loop over neighborhood
        for i in range(i_min, i_max + 1):
            for j in range(j_min, j_max + 1):
                for k in range(k_min, k_max + 1):
                    xi, yj, zk = i, j, k
                    dx = px - xi
                    dy = py - yj
                    dz = pz - zk
                    alpha_val = sample3D(alpha, i, j, k)
                    # r = ti.sqrt(dx**2 + dy**2 + dz**2)
                    # w = ti.exp(-((r / support_radius) ** 2))  # Gaussian weight
                    w = self.N_3(dx) * self.N_3(dy) * self.N_3(dz) * alpha_val

                    # sample value with alpha
                    f_val = sample3D_with_time(vf, i, j, k, time_step)

                    # linear basis: [1, dx, dy, dz]^T
                    p_vec = ti.Vector([1.0, dx, dy, dz])
                    A += w * p_vec.outer_product(p_vec)
                    b += w * f_val * p_vec

        # solve MLS coefficients
        a = ti.Vector.zero(ti.f32, 4)

        # enhance numerical stability
        A = A + eps * ti.Matrix.identity(ti.f32, 4)
        A_inv = A.inverse()
        a = A_inv @ b

        # --- interpolated value ---
        f_interp = a[0] + a[1] * 0 + a[2] * 0 + a[3] * 0  # at dx=dy=dz=0

        # --- gradient ---
        grad = ti.Vector([a[1] * inv_dx, a[2] * inv_dx, a[3] * inv_dx])

        return f_interp, grad

    @ti.func
    def interp_macu_3_grad3D_adjoint(
        self, interped_adj, partial_adj, vf, p, alpha, time_step, BL_x=0.5, BL_y=0.5, BL_z=0.5, use_update_vf=True, use_update_alpha=True
    ):
        """
        3D MAC grid adjoint for B-spline interpolation.
        Input: interped.adj, [partial_x.adj, partial_y.adj, partial_z.adj], original input/output
        Output: vf.adj(accumulated), alpha.adj(accumulated), p.adj(return)
        """
        u_dim, v_dim, w_dim = vf.shape[1], vf.shape[2], vf.shape[3]

        inv_dx = 1.0 / self.dx
        u, v, w = p * inv_dx
        u -= BL_x
        v -= BL_y
        w -= BL_z

        u_upper = u_dim - self.intp_order + 1 - eps
        v_upper = v_dim - self.intp_order + 1 - eps
        w_upper = w_dim - self.intp_order + 1 - eps

        s = ti.max(eps, ti.min(u, u_upper))
        t = ti.max(eps, ti.min(v, v_upper))
        r = ti.max(eps, ti.min(w, w_upper))

        iu, iv, iw = ti.floor(s - 1.0), ti.floor(t - 1.0), ti.floor(r - 1.0)
        ds, dt, dr = s - iu, t - iv, r - iw

        # 3rd-order B-spline weights
        w_x = ti.Vector(
            [
                1 / 6 * (2 - ds) ** 3,
                2 / 3 - (ds - 1) ** 2 + 0.5 * (ds - 1) ** 3,
                2 / 3 - (ds - 2) ** 2 - 0.5 * (ds - 2) ** 3,
                1 / 6 * (ds - 1) ** 3,
            ]
        )
        w_y = ti.Vector(
            [
                1 / 6 * (2 - dt) ** 3,
                2 / 3 - (dt - 1) ** 2 + 0.5 * (dt - 1) ** 3,
                2 / 3 - (dt - 2) ** 2 - 0.5 * (dt - 2) ** 3,
                1 / 6 * (dt - 1) ** 3,
            ]
        )
        w_z = ti.Vector(
            [
                1.0 / 6 * (2 - dr) ** 3,
                2 / 3 - (dr - 1) ** 2 + 0.5 * (dr - 1) ** 3,
                2 / 3 - (dr - 2) ** 2 - 0.5 * (dr - 2) ** 3,
                1.0 / 6 * (dr - 1) ** 3,
            ]
        )

        dw_x = ti.Vector(
            [
                -0.5 * (2 - ds) ** 2,
                1.5 * (ds - 1) ** 2 - 2 * (ds - 1),
                -1.5 * (ds - 2) ** 2 - 2 * (ds - 2),
                0.5 * (ds - 1) ** 2,
            ]
        )
        dw_y = ti.Vector(
            [
                -0.5 * (2 - dt) ** 2,
                1.5 * (dt - 1) ** 2 - 2 * (dt - 1),
                -1.5 * (dt - 2) ** 2 - 2 * (dt - 2),
                0.5 * (dt - 1) ** 2,
            ]
        )
        dw_z = ti.Vector(
            [
                -0.5 * (2 - dr) ** 2,
                1.5 * (dr - 1) ** 2 - 2 * (dr - 1),
                -1.5 * (dr - 2) ** 2 - 2 * (dr - 2),
                0.5 * (dr - 1) ** 2,
            ]
        )

        d2w_x = ti.Vector([2 - ds, 3 * ds - 5, -3 * ds + 4, ds - 1])
        d2w_y = ti.Vector([2 - dt, 3 * dt - 5, -3 * dt + 4, dt - 1])
        d2w_z = ti.Vector([2 - dr, 3 * dr - 5, -3 * dr + 4, dr - 1])

        p_adj = ti.Vector([0.0, 0.0, 0.0])

        # Loop over 4x4x4 neighboring nodes
        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                for k in range(self.shape_min, self.shape_max):
                    # ii = ti.max(0, ti.min(int(iu + i), u_dim - 1))
                    # jj = ti.max(0, ti.min(int(iv + j), v_dim - 1))
                    # kk = ti.max(0, ti.min(int(iw + k), w_dim - 1))

                    ii, jj, kk = int(iu + i), int(iv + j), int(iw + k)
                    if 0 <= ii < u_dim and 0 <= jj < v_dim and 0 <= kk < w_dim:
                        alpha_value = alpha[ii, jj, kk]
                        value = vf[time_step, ii, jj, kk]
                        w_xyz = w_x[i] * w_y[j] * w_z[k]
                        w_dxyz, w_xdyz, w_xydz = (
                            dw_x[i] * w_y[j] * w_z[k],
                            w_x[i] * dw_y[j] * w_z[k],
                            w_x[i] * w_y[j] * dw_z[k],
                        )
                        w_xdydz, w_dxydz, w_dxdyz = (
                            w_x[i] * dw_y[j] * dw_z[k],
                            dw_x[i] * w_y[j] * dw_z[k],
                            dw_x[i] * dw_y[j] * w_z[k],
                        )
                        w_d2xyz, w_xd2yz, w_xyd2z = (
                            d2w_x[i] * w_y[j] * w_z[k],
                            w_x[i] * d2w_y[j] * w_z[k],
                            w_x[i] * w_y[j] * d2w_z[k],
                        )

                        # vf and alpha gradients
                        if use_update_vf:
                            vf.grad[time_step, ii, jj, kk] += interped_adj * alpha_value * w_xyz
                        if use_update_alpha:
                            alpha.grad[ii, jj, kk] += interped_adj * value * w_xyz

                        # position gradient
                        p_adj += interped_adj * value * alpha_value * ti.Vector([w_dxyz, w_xdyz, w_xydz])

                        # partial adj gradients
                        if use_update_vf:
                            vf.grad[time_step, ii, jj, kk] += (
                                (partial_adj[0] * w_dxyz + partial_adj[1] * w_xdyz + partial_adj[2] * w_xydz) * alpha_value * inv_dx
                            )
                        if use_update_alpha:
                            alpha.grad[ii, jj, kk] += (partial_adj[0] * w_dxyz + partial_adj[1] * w_xdyz + partial_adj[2] * w_xydz) * value * inv_dx

                        # p_adj from partials
                        p_adj += (
                            (
                                partial_adj[0] * ti.Vector([w_d2xyz, w_dxdyz, w_dxydz])
                                + partial_adj[1] * ti.Vector([w_dxdyz, w_xd2yz, w_xdydz])
                                + partial_adj[2] * ti.Vector([w_dxydz, w_xdydz, w_xyd2z])
                            )
                            * value
                            * alpha_value
                            * inv_dx
                        )

        # clamp p_adj at boundaries
        p_adj[0] = p_adj[0] if eps < u < u_upper else 0
        p_adj[1] = p_adj[1] if eps < v < v_upper else 0
        p_adj[2] = p_adj[2] if eps < w < w_upper else 0
        p_adj *= inv_dx

        return p_adj

    @ti.func
    def interp_mac_P2G2D(self, vf, p, m, grad_m, p2g_w, time_step, time_step_p2g, BL_x=0.5, BL_y=0.5, D_idx=0):
        """
        vf: velocity field, (time_step, u_dim, v_dim)
        p: particle position, (x, y)
        m: particle momentum, vector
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

                    p2g_w[time_step_p2g, ii, jj] += weight
                    vf[time_step, ii, jj] += (m[D_idx] + delta) * weight

    @ti.func
    def interp_mac_P2G2D_adjoint(self, vf, p, m, grad_m, p2g_w, time_step, BL_x=0.5, BL_y=0.5, D_idx=0):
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
    def interp_ctr2D(self, ctr_X, p, time_step, BL_x=0.5, BL_y=0.5):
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
        for i in ti.static(range(self.shape_min, self.shape_max)):
            for j in ti.static(range(self.shape_min, self.shape_max)):
                if sample2D(self.cell_type, iu + i, iv + j) == level_set_utils.FLUID:
                    value = sample2D_with_time(ctr_X, iu + i, iv + j, time_step)
                    interp_res += value * w_x[i] * w_y[j]

        return interp_res

    @ti.func
    def interp_ctr2D_adjoint(self, interped_adj, ctr_X, p, time_step, BL_x=0.5, BL_y=0.5, use_update_ctr=True):
        u_dim, v_dim = ctr_X.shape[1], ctr_X.shape[2]

        inv_dx = 1.0 / self.dx
        u, v = p * inv_dx
        u = u - BL_x
        v = v - BL_y

        u_upper, v_upper = u_dim - self.intp_order + 1 - eps, v_dim - self.intp_order + 1 - eps
        s = ti.max(eps, ti.min(u, u_upper))
        t = ti.max(eps, ti.min(v, v_upper))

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

        p_adj = ti.Vector([0.0, 0.0])

        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                ii, jj = int(iu + i), int(iv + j)
                if (
                    1 <= ii < u_dim - 1 and 1 <= jj < v_dim - 1 and self.cell_type[ii, jj] == level_set_utils.FLUID
                ):  # ! boundary stablility trick, which may cause inaccuraccy gradient in boundary
                    value = ctr_X[time_step, ii, jj]
                    w_xy = w_x[i] * w_y[j]
                    w_dxy, w_xdy = dw_x[i] * w_y[j], w_x[i] * dw_y[j]

                    if use_update_ctr:
                        ctr_X.grad[time_step, ii, jj] += interped_adj * w_xy
                    p_adj += interped_adj * value * ti.Vector([w_dxy, w_xdy])

        # p_adj still [ds.adj, dt.adj] -> p.adj
        p_adj[0] = p_adj[0] if eps < u < u_upper else 0
        p_adj[1] = p_adj[1] if eps < v < v_upper else 0
        p_adj *= inv_dx

        return p_adj

    @ti.func
    def interp_ctr3D(self, ctr_X, p, time_step, BL_x=0.5, BL_y=0.5, BL_z=0.5):
        u_dim, v_dim, w_dim = ctr_X.shape[1], ctr_X.shape[2], ctr_X.shape[3]

        inv_dx = 1.0 / self.dx
        u, v, w = p * inv_dx
        u = u - BL_x
        v = v - BL_y
        w = w - BL_z

        s = ti.max(eps, ti.min(u, u_dim - 2 - eps))
        t = ti.max(eps, ti.min(v, v_dim - 2 - eps))
        r = ti.max(eps, ti.min(w, w_dim - 2 - eps))

        iu, iv, iw = ti.floor(s - 1.0), ti.floor(t - 1.0), ti.floor(r - 1.0)
        ds, dt, dr = s - iu, t - iv, r - iw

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
        w_z = ti.Vector(
            [
                1.0 / 6.0 * (2.0 - dr) ** 3,
                2.0 / 3.0 - (dr - 1.0) ** 2 + 0.5 * (dr - 1.0) ** 3,
                2.0 / 3.0 - (dr - 2.0) ** 2 - 0.5 * (dr - 2.0) ** 3,
                1.0 / 6.0 * (dr - 1.0) ** 3,
            ]
        )
        interp_res = ti.Vector([0.0, 0.0, 0.0])
        for i in ti.static(range(self.shape_min, self.shape_max)):
            for j in ti.static(range(self.shape_min, self.shape_max)):
                for k in ti.static(range(self.shape_min, self.shape_max)):
                    if sample3D(self.cell_type, iu + i, iv + j, iw + k) == level_set_utils.FLUID:
                        value = sample3D_with_time(ctr_X, iu + i, iv + j, iw + k, time_step)
                        interp_res += value * w_x[i] * w_y[j] * w_z[k]
        return interp_res

    @ti.func
    def interp_ctr3D_adjoint(self, interped_adj, ctr_X, p, time_step, BL_x=0.5, BL_y=0.5, BL_z=0.5, use_update_ctr=True):
        u_dim, v_dim, w_dim = ctr_X.shape[1], ctr_X.shape[2], ctr_X.shape[3]

        inv_dx = 1.0 / self.dx
        u, v, w = p * inv_dx
        u = u - BL_x
        v = v - BL_y
        w = w - BL_z

        u_upper, v_upper, w_upper = u_dim - self.intp_order + 1 - eps, v_dim - self.intp_order + 1 - eps, w_dim - self.intp_order + 1 - eps
        s = ti.max(eps, ti.min(u, u_upper))
        t = ti.max(eps, ti.min(v, v_upper))
        r = ti.max(eps, ti.min(w, w_upper))

        iu, iv, iw = ti.floor(s - 1.0), ti.floor(t - 1.0), ti.floor(r - 1.0)
        ds, dt, dr = s - iu, t - iv, r - iw

        # 3rd order spline(default)
        w_x = ti.Vector(
            [
                1 / 6 * (2 - ds) ** 3,
                2 / 3 - (ds - 1) ** 2 + 0.5 * (ds - 1) ** 3,
                2 / 3 - (ds - 2) ** 2 - 0.5 * (ds - 2) ** 3,
                1 / 6 * (ds - 1) ** 3,
            ]
        )
        w_y = ti.Vector(
            [
                1 / 6 * (2 - dt) ** 3,
                2 / 3 - (dt - 1) ** 2 + 0.5 * (dt - 1) ** 3,
                2 / 3 - (dt - 2) ** 2 - 0.5 * (dt - 2) ** 3,
                1 / 6 * (dt - 1) ** 3,
            ]
        )
        w_z = ti.Vector(
            [
                1.0 / 6 * (2 - dr) ** 3,
                2 / 3 - (dr - 1) ** 2 + 0.5 * (dr - 1) ** 3,
                2 / 3 - (dr - 2) ** 2 - 0.5 * (dr - 2) ** 3,
                1.0 / 6 * (dr - 1) ** 3,
            ]
        )

        dw_x = ti.Vector(
            [
                -0.5 * (2 - ds) ** 2,
                1.5 * (ds - 1) ** 2 - 2 * (ds - 1),
                -1.5 * (ds - 2) ** 2 - 2 * (ds - 2),
                0.5 * (ds - 1) ** 2,
            ]
        )
        dw_y = ti.Vector(
            [
                -0.5 * (2 - dt) ** 2,
                1.5 * (dt - 1) ** 2 - 2 * (dt - 1),
                -1.5 * (dt - 2) ** 2 - 2 * (dt - 2),
                0.5 * (dt - 1) ** 2,
            ]
        )
        dw_z = ti.Vector(
            [
                -0.5 * (2 - dr) ** 2,
                1.5 * (dr - 1) ** 2 - 2 * (dr - 1),
                -1.5 * (dr - 2) ** 2 - 2 * (dr - 2),
                0.5 * (dr - 1) ** 2,
            ]
        )

        p_adj = ti.Vector([0.0, 0.0, 0.0])

        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                for k in range(self.shape_min, self.shape_max):
                    ii, jj, kk = int(iu + i), int(iv + j), int(iw + k)
                    if 0 <= ii < u_dim and 0 <= jj < v_dim and 0 <= kk < w_dim and self.cell_type[ii, jj, kk] == level_set_utils.FLUID:
                        value = ctr_X[time_step, ii, jj, kk]
                        w_xyz = w_x[i] * w_y[j] * w_z[k]
                        w_dxyz, w_xdyz, w_xydz = (
                            dw_x[i] * w_y[j] * w_z[k],
                            w_x[i] * dw_y[j] * w_z[k],
                            w_x[i] * w_y[j] * dw_z[k],
                        )
                        if use_update_ctr:
                            ctr_X.grad[time_step, ii, jj, kk] += interped_adj * w_xyz
                        p_adj += interped_adj * value * ti.Vector([w_dxyz, w_xdyz, w_xydz])

        # p_adj still [ds.adj, dt.adj] -> p.adj
        p_adj[0] = p_adj[0] if eps < u < u_upper else 0
        p_adj[1] = p_adj[1] if eps < v < v_upper else 0
        p_adj[2] = p_adj[2] if eps < w < w_upper else 0
        p_adj *= inv_dx

        return p_adj

    @ti.func
    def interp_u_MAC_grad2D(self, u_x, u_y, p, time_step):
        u_x_p, grad_u_x_p = self.interp_macu_2_grad2D(u_x, p, time_step, BL_x=0.0, BL_y=0.5)
        u_y_p, grad_u_y_p = self.interp_macu_2_grad2D(u_y, p, time_step, BL_x=0.5, BL_y=0.0)
        return ti.Vector([u_x_p, u_y_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p])

    @ti.func
    def interp_u_MAC_grad2D_adjoint(self, u_p_adj, grad_u_p_adj, u_x, u_y, p, time_step, use_update_vf=True):
        """
        Input: u_x_p.adj, u_y_p.adj, [grad_u_x_p.adj, grad_u_y_p.adj], original input and output
        Output: u_x.adj(accumulated), u_y.adj(acumulated), p.adj(return)
        """
        p_adj = ti.Vector([0.0, 0.0])
        p_adj += self.interp_macu_2_grad2D_adjoint(u_p_adj[0], grad_u_p_adj[0, :], u_x, p, time_step, BL_x=0.0, BL_y=0.5, use_update_vf=use_update_vf)
        p_adj += self.interp_macu_2_grad2D_adjoint(u_p_adj[1], grad_u_p_adj[1, :], u_y, p, time_step, BL_x=0.5, BL_y=0.0, use_update_vf=use_update_vf)
        return p_adj

    @ti.func
    def interp_u_MAC_grad3D(self, u_x, u_y, u_z, p, time_step):
        u_x_p, grad_u_x_p = self.interp_macu_3_grad3D(u_x, p, self.mac_alpha[0].data[0], time_step, BL_x=0.0, BL_y=0.5, BL_z=0.5)
        u_y_p, grad_u_y_p = self.interp_macu_3_grad3D(u_y, p, self.mac_alpha[0].data[1], time_step, BL_x=0.5, BL_y=0.0, BL_z=0.5)
        u_z_p, grad_u_z_p = self.interp_macu_3_grad3D(u_z, p, self.mac_alpha[0].data[2], time_step, BL_x=0.5, BL_y=0.5, BL_z=0.0)
        # ? debug
        # u_x_p, grad_u_x_p = self.interp_macu_3_grad_mls3D(u_x, p, self.mac_alpha[0].data[0], time_step, BL_x=0.0, BL_y=0.5, BL_z=0.5)
        # u_y_p, grad_u_y_p = self.interp_macu_3_grad_mls3D(u_y, p, self.mac_alpha[0].data[1], time_step, BL_x=0.5, BL_y=0.0, BL_z=0.5)
        # u_z_p, grad_u_z_p = self.interp_macu_3_grad_mls3D(u_z, p, self.mac_alpha[0].data[2], time_step, BL_x=0.5, BL_y=0.5, BL_z=0.0)
        return ti.Vector([u_x_p, u_y_p, u_z_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p, grad_u_z_p])

    @ti.func
    def interp_u_MAC_grad3D_adjoint(self, u_p_adj, grad_u_p_adj, u_x, u_y, u_z, p, time_step, use_update_vf=True):
        """
        Input: u_x_p.adj, u_y_p.adj, u_z_p.adj, [grad_u_x_p.adj, grad_u_y_p.adj, grad_u_z_p.adj], original input and output
        Output: u_x.adj(accumulated), u_y.adj(acumulated), u_z.adj(accumulated), p.adj(return)
        """
        p_adj = ti.Vector([0.0, 0.0, 0.0])
        p_adj += self.interp_macu_3_grad3D_adjoint(
            u_p_adj[0], grad_u_p_adj[0, :], u_x, p, self.mac_alpha[0].data[0], time_step, BL_x=0.0, BL_y=0.5, BL_z=0.5, use_update_vf=use_update_vf
        )
        p_adj += self.interp_macu_3_grad3D_adjoint(
            u_p_adj[1], grad_u_p_adj[1, :], u_y, p, self.mac_alpha[0].data[0], time_step, BL_x=0.5, BL_y=0.0, BL_z=0.5, use_update_vf=use_update_vf
        )
        p_adj += self.interp_macu_3_grad3D_adjoint(
            u_p_adj[2], grad_u_p_adj[2, :], u_z, p, self.mac_alpha[0].data[0], time_step, BL_x=0.5, BL_y=0.5, BL_z=0.0, use_update_vf=use_update_vf
        )
        return p_adj

    def __init__(self, dim, dx, mac_alpha, cell_type):
        self.dim = dim
        self.dx = dx
        self.mac_alpha = mac_alpha
        self.cell_type = cell_type

        self.intp_order = 3
        self.shape_min = 0
        self.shape_max = 4
        if self.dim == 2:
            self.interp_u_MAC_grad = self.interp_u_MAC_grad2D
            self.interp_u_MAC_grad_adjoint = self.interp_u_MAC_grad2D_adjoint
            self.interp_ctr = self.interp_ctr2D
            self.interp_ctr_adjoint = self.interp_ctr2D_adjoint
        elif self.dim == 3:
            self.interp_u_MAC_grad = self.interp_u_MAC_grad3D
            self.interp_u_MAC_grad_adjoint = self.interp_u_MAC_grad3D_adjoint
            self.interp_ctr = self.interp_ctr3D
            self.interp_ctr_adjoint = self.interp_ctr3D_adjoint
        print("intp", self.dim, self.shape_min, self.shape_max, self.intp_order)
