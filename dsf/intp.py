from taichi_utils import *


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

        s = ti.max(eps, ti.min(u, u_dim - 1 - eps))
        t = ti.max(eps, ti.min(v, v_dim - 1 - eps))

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
    def interp_macu_2_grad2D_adjoint(
        self, interped_adj, partial_adj, vf, alpha, p, time_step, BL_x=0.5, BL_y=0.5, use_update_vf=True, use_update_alpha=True
    ):
        """
        Input: interped.adj, [partial_x.adj, partial_y.adj], original input and output
        Output: vf.adj(accumulated), alpha.adj(acumulated), p.adj(return)
        """
        u_dim, v_dim = vf.shape[1], vf.shape[2]  # since the zero-th dimension is time

        inv_dx = 1.0 / self.dx
        u, v = p * inv_dx
        u = u - BL_x
        v = v - BL_y

        u_upper, v_upper = u_dim - 1 - eps, v_dim - 1 - eps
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

                # ii, jj = int(iu + i), int(iv + j)
                # if 1 <= ii < u_dim - 1 and 1 <= jj < v_dim - 1:  # ! boundary stablility trick, which may cause inaccuraccy gradient in boundary

                # auxiliary variables
                value = vf[time_step, ii, jj]
                alpha_value = alpha[ii, jj]
                w_xy, w_dxdy = w_x[i] * w_y[j], dw_x[i] * dw_y[j]
                w_dxy, w_xdy = dw_x[i] * w_y[j], w_x[i] * dw_y[j]
                w_d2xy, w_xd2y = d2w_x[i] * w_y[j], w_x[i] * d2w_y[j]

                # interped.adj -> vf.adj, alpha.adj, p.adj
                if use_update_vf:
                    vf.grad[time_step, ii, jj] += interped_adj * alpha_value * w_xy
                if self.use_update_alpha and use_update_alpha:
                    alpha.grad[ii, jj] += interped_adj * value * w_xy
                p_adj += interped_adj * value * alpha_value * ti.Vector([w_dxy, w_xdy])

                # partial_x.adj, partial_y.adj -> vf.adj, alpha.adj, p.adj
                if use_update_vf:
                    vf.grad[time_step, ii, jj] += (partial_adj[0] * w_dxy + partial_adj[1] * w_xdy) * alpha_value * inv_dx
                if self.use_update_alpha and use_update_alpha:
                    alpha.grad[ii, jj] += (partial_adj[0] * w_dxy + partial_adj[1] * w_xdy) * value * inv_dx
                p_adj += (partial_adj[0] * ti.Vector([w_d2xy, w_dxdy]) + partial_adj[1] * ti.Vector([w_dxdy, w_xd2y])) * value * alpha_value * inv_dx

        # p_adj still [ds.adj, dt.adj] -> p.adj
        p_adj[0] = p_adj[0] if eps < u < u_upper else 0
        p_adj[1] = p_adj[1] if eps < v < v_upper else 0
        p_adj *= inv_dx

        return p_adj

    @ti.func
    def interp_macu_2_grad2D_adjoint_custom(
        self,
        interped_adj,
        partial_adj,
        vf,
        vf_adj,
        alpha,
        p,
        time_step,
        BL_x=0.5,
        BL_y=0.5,
        use_update_vf=True,
        use_update_alpha=True,
    ):
        """
        Custom-adjoint version:
        - Read primal from `vf`
        - Write adjoint to `vf_adj` (instead of `vf.grad`)
        """
        u_dim, v_dim = vf.shape[1], vf.shape[2]

        inv_dx = 1.0 / self.dx
        u, v = p * inv_dx
        u = u - BL_x
        v = v - BL_y

        u_upper, v_upper = u_dim - 1 - eps, v_dim - 1 - eps
        s = ti.max(eps, ti.min(u, u_upper))
        t = ti.max(eps, ti.min(v, v_upper))

        iu, iv = ti.floor(s - 1.0), ti.floor(t - 1.0)
        ds, dt = s - iu, t - iv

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

        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                ii = ti.max(0, ti.min(int(iu + i), u_dim - 1))
                jj = ti.max(0, ti.min(int(iv + j), v_dim - 1))

                value = vf[time_step, ii, jj]
                alpha_value = alpha[ii, jj]
                w_xy, w_dxdy = w_x[i] * w_y[j], dw_x[i] * dw_y[j]
                w_dxy, w_xdy = dw_x[i] * w_y[j], w_x[i] * dw_y[j]
                w_d2xy, w_xd2y = d2w_x[i] * w_y[j], w_x[i] * d2w_y[j]

                if use_update_vf:
                    vf_adj[time_step, ii, jj] += interped_adj * alpha_value * w_xy
                if self.use_update_alpha and use_update_alpha:
                    alpha.grad[ii, jj] += interped_adj * value * w_xy
                p_adj += interped_adj * value * alpha_value * ti.Vector([w_dxy, w_xdy])

                if use_update_vf:
                    vf_adj[time_step, ii, jj] += (partial_adj[0] * w_dxy + partial_adj[1] * w_xdy) * alpha_value * inv_dx
                if self.use_update_alpha and use_update_alpha:
                    alpha.grad[ii, jj] += (partial_adj[0] * w_dxy + partial_adj[1] * w_xdy) * value * inv_dx
                p_adj += (partial_adj[0] * ti.Vector([w_d2xy, w_dxdy]) + partial_adj[1] * ti.Vector([w_dxdy, w_xd2y])) * value * alpha_value * inv_dx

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

        s = ti.max(eps, ti.min(u, u_dim - 1 - eps))
        t = ti.max(eps, ti.min(v, v_dim - 1 - eps))
        r = ti.max(eps, ti.min(w, w_dim - 1 - eps))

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

        return interped, ti.Vector([partial_x, partial_y, partial_z])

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

        u_upper = u_dim - 1 - eps
        v_upper = v_dim - 1 - eps
        w_upper = w_dim - 1 - eps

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
                        if self.use_update_alpha and use_update_alpha:
                            alpha.grad[ii, jj, kk] += interped_adj * value * w_xyz

                        # position gradient
                        p_adj += interped_adj * value * alpha_value * ti.Vector([w_dxyz, w_xdyz, w_xydz])

                        # partial adj gradients
                        if use_update_vf:
                            vf.grad[time_step, ii, jj, kk] += (
                                (partial_adj[0] * w_dxyz + partial_adj[1] * w_xdyz + partial_adj[2] * w_xydz) * alpha_value * inv_dx
                            )
                        if self.use_update_alpha and use_update_alpha:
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
    def interp_macu_3_grad3D_adjoint_custom(
        self,
        interped_adj,
        partial_adj,
        vf,
        vf_adj,
        p,
        alpha,
        time_step,
        BL_x=0.5,
        BL_y=0.5,
        BL_z=0.5,
        use_update_vf=True,
        use_update_alpha=True,
    ):
        """
        Custom-adjoint version:
        - Read primal from `vf`
        - Write adjoint to `vf_adj` (instead of `vf.grad`)
        """
        u_dim, v_dim, w_dim = vf.shape[1], vf.shape[2], vf.shape[3]

        inv_dx = 1.0 / self.dx
        u, v, w = p * inv_dx
        u -= BL_x
        v -= BL_y
        w -= BL_z

        u_upper = u_dim - 1 - eps
        v_upper = v_dim - 1 - eps
        w_upper = w_dim - 1 - eps

        s = ti.max(eps, ti.min(u, u_upper))
        t = ti.max(eps, ti.min(v, v_upper))
        r = ti.max(eps, ti.min(w, w_upper))

        iu, iv, iw = ti.floor(s - 1.0), ti.floor(t - 1.0), ti.floor(r - 1.0)
        ds, dt, dr = s - iu, t - iv, r - iw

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

        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                for k in range(self.shape_min, self.shape_max):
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

                        if use_update_vf:
                            vf_adj[time_step, ii, jj, kk] += interped_adj * alpha_value * w_xyz
                        if self.use_update_alpha and use_update_alpha:
                            alpha.grad[ii, jj, kk] += interped_adj * value * w_xyz

                        p_adj += interped_adj * value * alpha_value * ti.Vector([w_dxyz, w_xdyz, w_xydz])

                        if use_update_vf:
                            vf_adj[time_step, ii, jj, kk] += (
                                (partial_adj[0] * w_dxyz + partial_adj[1] * w_xdyz + partial_adj[2] * w_xydz) * alpha_value * inv_dx
                            )
                        if self.use_update_alpha and use_update_alpha:
                            alpha.grad[ii, jj, kk] += (partial_adj[0] * w_dxyz + partial_adj[1] * w_xdyz + partial_adj[2] * w_xydz) * value * inv_dx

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

        p_adj[0] = p_adj[0] if eps < u < u_upper else 0
        p_adj[1] = p_adj[1] if eps < v < v_upper else 0
        p_adj[2] = p_adj[2] if eps < w < w_upper else 0
        p_adj *= inv_dx
        return p_adj

    @ti.func
    def interp_ctr2D(self, ctr_X, p, time_step, BL_x=0.5, BL_y=0.5):
        u_dim, v_dim = ctr_X.shape[1], ctr_X.shape[2]

        inv_dx = 1.0 / self.c_dx
        u, v = p * inv_dx
        u = u - BL_x
        v = v - BL_y

        s = ti.max(eps, ti.min(u, u_dim - 1 - eps))
        t = ti.max(eps, ti.min(v, v_dim - 1 - eps))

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
                value = sample2D_with_time(ctr_X, iu + i, iv + j, time_step)
                interp_res += value * w_x[i] * w_y[j]

        return interp_res

    @ti.func
    def interp_ctr2D_adjoint(self, interped_adj, ctr_X, p, time_step, BL_x=0.5, BL_y=0.5, use_update_ctr=True):
        u_dim, v_dim = ctr_X.shape[1], ctr_X.shape[2]

        inv_dx = 1.0 / self.c_dx
        u, v = p * inv_dx
        u = u - BL_x
        v = v - BL_y

        u_upper, v_upper = u_dim - 1 - eps, v_dim - 1 - eps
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
                if 1 <= ii < u_dim - 1 and 1 <= jj < v_dim - 1:
                    value = ctr_X[time_step, ii, jj]
                    w_xy = w_x[i] * w_y[j]
                    w_dxy, w_xdy = dw_x[i] * w_y[j], w_x[i] * dw_y[j]

                    if use_update_ctr:
                        ctr_X.grad[time_step, ii, jj] += interped_adj * w_xy
                    p_adj += interped_adj.dot(value) * ti.Vector([w_dxy, w_xdy])

        # p_adj still [ds.adj, dt.adj] -> p.adj
        p_adj[0] = p_adj[0] if eps < u < u_upper else 0
        p_adj[1] = p_adj[1] if eps < v < v_upper else 0
        p_adj *= inv_dx

        return p_adj

    @ti.func
    def interp_ctr2D_adjoint_scalar(
        self,
        interped_adj,
        particle_pos,
        g,
        ctr_X,
        time_step,
        BL_x=0.5,
        BL_y=0.5,
        scale=1,
        use_update_ctr=True,
    ):
        u_dim, v_dim = ctr_X.shape[1], ctr_X.shape[2]

        # grid pos
        inv_dx = 1.0 / self.c_dx
        gx, gy = g[0] + BL_x, g[1] + BL_y

        # ! calculate shape range
        shape_min = -2 - scale
        shape_max = 3 + scale

        ctr_adj_sum = ti.Vector([0.0, 0.0, 0.0])
        for i in range(shape_min, shape_max):
            for j in range(shape_min, shape_max):
                ii, jj = g[0] + i, g[1] + j  # get particle index
                if 0 <= ii < u_dim and 0 <= jj < v_dim:
                    px, py = particle_pos[ii, jj] * inv_dx
                    d_x, d_y = px - gx, py - gy
                    # check if the particle is the neighbor of the grid.
                    if ti.abs(d_x) <= 2.0 and ti.abs(d_y) <= 2.0:
                        w_x, w_y = self.N_3(d_x), self.N_3(d_y)
                        w_xy = w_x * w_y
                        if use_update_ctr:
                            ctr_adj_sum += interped_adj[ii, jj] * w_xy

        ctr_X.grad[time_step, g[0], g[1]] += ctr_adj_sum

    @ti.func
    def interp_ctr3D(self, ctr_X, p, time_step, BL_x=0.5, BL_y=0.5, BL_z=0.5):
        u_dim, v_dim, w_dim = ctr_X.shape[1], ctr_X.shape[2], ctr_X.shape[3]

        inv_dx = 1.0 / self.c_dx
        u, v, w = p * inv_dx
        u = u - BL_x
        v = v - BL_y
        w = w - BL_z

        s = ti.max(eps, ti.min(u, u_dim - 1 - eps))
        t = ti.max(eps, ti.min(v, v_dim - 1 - eps))
        r = ti.max(eps, ti.min(w, w_dim - 1 - eps))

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
                    value = sample3D_with_time(ctr_X, iu + i, iv + j, iw + k, time_step)
                    interp_res += value * w_x[i] * w_y[j] * w_z[k]
        return interp_res

    @ti.func
    def interp_ctr3D_adjoint(self, interped_adj, ctr_X, p, time_step, BL_x=0.5, BL_y=0.5, BL_z=0.5, use_update_ctr=True):
        u_dim, v_dim, w_dim = ctr_X.shape[1], ctr_X.shape[2], ctr_X.shape[3]

        inv_dx = 1.0 / self.c_dx
        u, v, w = p * inv_dx
        u = u - BL_x
        v = v - BL_y
        w = w - BL_z

        u_upper, v_upper, w_upper = u_dim - 1 - eps, v_dim - 1 - eps, w_dim - 1 - eps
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
                    if 0 <= ii < u_dim and 0 <= jj < v_dim and 0 <= kk < w_dim:
                        value = ctr_X[time_step, ii, jj, kk]
                        w_xyz = w_x[i] * w_y[j] * w_z[k]
                        w_dxyz, w_xdyz, w_xydz = (
                            dw_x[i] * w_y[j] * w_z[k],
                            w_x[i] * dw_y[j] * w_z[k],
                            w_x[i] * w_y[j] * dw_z[k],
                        )
                        if use_update_ctr:
                            ctr_X.grad[time_step, ii, jj, kk] += interped_adj * w_xyz
                        p_adj += interped_adj.dot(value) * ti.Vector([w_dxyz, w_xdyz, w_xydz])

        # p_adj still [ds.adj, dt.adj] -> p.adj
        p_adj[0] = p_adj[0] if eps < u < u_upper else 0
        p_adj[1] = p_adj[1] if eps < v < v_upper else 0
        p_adj[2] = p_adj[2] if eps < w < w_upper else 0
        p_adj *= inv_dx

        return p_adj

    @ti.func
    def interp_ctr3D_adjoint_scalar(
        self,
        interped_adj,
        particle_pos,
        g,
        ctr_X,
        time_step,
        BL_x=0.5,
        BL_y=0.5,
        BL_z=0.5,
        scale=1,
        use_update_ctr=True,
    ):
        u_dim, v_dim, w_dim = ctr_X.shape[1], ctr_X.shape[2], ctr_X.shape[3]

        # grid pos
        inv_dx = 1.0 / self.c_dx
        gx, gy, gz = g[0] + BL_x, g[1] + BL_y, g[2] + BL_z

        # ! calculate shape range
        shape_min = -2 - scale
        shape_max = 3 + scale

        ctr_adj_sum = ti.Vector([0.0, 0.0, 0.0])
        for i in range(shape_min, shape_max):
            for j in range(shape_min, shape_max):
                for k in range(shape_min, shape_max):
                    ii, jj, kk = g[0] + i, g[1] + j, g[2] + k  # get particle index
                    if 0 <= ii < u_dim and 0 <= jj < v_dim and 0 <= kk < w_dim:
                        px, py, pz = particle_pos[ii, jj, kk] * inv_dx
                        d_x, d_y, d_z = px - gx, py - gy, pz - gz
                        # check if the particle is the neighbor of the grid.
                        if ti.abs(d_x) <= 2.0 and ti.abs(d_y) <= 2.0 and ti.abs(d_z) <= 2.0:
                            w_x, w_y, w_z = self.N_3(d_x), self.N_3(d_y), self.N_3(d_z)
                            w_xyz = w_x * w_y * w_z
                            if use_update_ctr:
                                ctr_adj_sum += interped_adj[ii, jj, kk] * w_xyz

        ctr_X.grad[time_step, g[0], g[1], g[2]] += ctr_adj_sum

    @ti.func
    def interp_u_MAC_grad2D(self, u_x, u_y, p, time_step):
        u_x_p, grad_u_x_p = self.interp_macu_2_grad2D(u_x, self.mac_alpha[0].data[0], p, time_step, BL_x=0.0, BL_y=0.5)
        u_y_p, grad_u_y_p = self.interp_macu_2_grad2D(u_y, self.mac_alpha[0].data[1], p, time_step, BL_x=0.5, BL_y=0.0)
        return ti.Vector([u_x_p, u_y_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p])

    @ti.func
    def interp_u_MAC_grad2D_adjoint(self, u_p_adj, grad_u_p_adj, u_x, u_y, p, time_step, use_update_vf=True, use_update_alpha=True):
        """
        Input: u_x_p.adj, u_y_p.adj, [grad_u_x_p.adj, grad_u_y_p.adj], original input and output
        Output: u_x.adj(accumulated), u_y.adj(acumulated), p.adj(return)
        """
        p_adj = ti.Vector([0.0, 0.0])
        p_adj += self.interp_macu_2_grad2D_adjoint(
            u_p_adj[0],
            grad_u_p_adj[0, :],
            u_x,
            self.mac_alpha[0].data[0],
            p,
            time_step,
            BL_x=0.0,
            BL_y=0.5,
            use_update_vf=use_update_vf,
            use_update_alpha=use_update_alpha,
        )
        p_adj += self.interp_macu_2_grad2D_adjoint(
            u_p_adj[1],
            grad_u_p_adj[1, :],
            u_y,
            self.mac_alpha[0].data[1],
            p,
            time_step,
            BL_x=0.5,
            BL_y=0.0,
            use_update_vf=use_update_vf,
            use_update_alpha=use_update_alpha,
        )
        return p_adj

    @ti.func
    def interp_u_MAC_grad2D_adjoint_custom(
        self,
        u_p_adj,
        grad_u_p_adj,
        u_x,
        u_y,
        u_x_adj,
        u_y_adj,
        p,
        time_step,
        use_update_vf=True,
        use_update_alpha=True,
    ):
        p_adj = ti.Vector([0.0, 0.0])
        p_adj += self.interp_macu_2_grad2D_adjoint_custom(
            u_p_adj[0],
            grad_u_p_adj[0, :],
            u_x,
            u_x_adj,
            self.mac_alpha[0].data[0],
            p,
            time_step,
            BL_x=0.0,
            BL_y=0.5,
            use_update_vf=use_update_vf,
            use_update_alpha=use_update_alpha,
        )
        p_adj += self.interp_macu_2_grad2D_adjoint_custom(
            u_p_adj[1],
            grad_u_p_adj[1, :],
            u_y,
            u_y_adj,
            self.mac_alpha[0].data[1],
            p,
            time_step,
            BL_x=0.5,
            BL_y=0.0,
            use_update_vf=use_update_vf,
            use_update_alpha=use_update_alpha,
        )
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
    def interp_u_MAC_grad3D_adjoint(self, u_p_adj, grad_u_p_adj, u_x, u_y, u_z, p, time_step, use_update_vf=True, use_update_alpha=True):
        """
        Input: u_x_p.adj, u_y_p.adj, u_z_p.adj, [grad_u_x_p.adj, grad_u_y_p.adj, grad_u_z_p.adj], original input and output
        Output: u_x.adj(accumulated), u_y.adj(acumulated), u_z.adj(accumulated), p.adj(return)
        """
        p_adj = ti.Vector([0.0, 0.0, 0.0])
        p_adj += self.interp_macu_3_grad3D_adjoint(
            u_p_adj[0],
            grad_u_p_adj[0, :],
            u_x,
            p,
            self.mac_alpha[0].data[0],
            time_step,
            BL_x=0.0,
            BL_y=0.5,
            BL_z=0.5,
            use_update_vf=use_update_vf,
            use_update_alpha=use_update_alpha,
        )
        p_adj += self.interp_macu_3_grad3D_adjoint(
            u_p_adj[1],
            grad_u_p_adj[1, :],
            u_y,
            p,
            self.mac_alpha[0].data[1],
            time_step,
            BL_x=0.5,
            BL_y=0.0,
            BL_z=0.5,
            use_update_vf=use_update_vf,
            use_update_alpha=use_update_alpha,
        )
        p_adj += self.interp_macu_3_grad3D_adjoint(
            u_p_adj[2],
            grad_u_p_adj[2, :],
            u_z,
            p,
            self.mac_alpha[0].data[2],
            time_step,
            BL_x=0.5,
            BL_y=0.5,
            BL_z=0.0,
            use_update_vf=use_update_vf,
            use_update_alpha=use_update_alpha,
        )
        return p_adj

    @ti.func
    def interp_u_MAC_grad3D_adjoint_custom(
        self,
        u_p_adj,
        grad_u_p_adj,
        u_x,
        u_y,
        u_z,
        u_x_adj,
        u_y_adj,
        u_z_adj,
        p,
        time_step,
        use_update_vf=True,
        use_update_alpha=True,
    ):
        p_adj = ti.Vector([0.0, 0.0, 0.0])
        p_adj += self.interp_macu_3_grad3D_adjoint_custom(
            u_p_adj[0],
            grad_u_p_adj[0, :],
            u_x,
            u_x_adj,
            p,
            self.mac_alpha[0].data[0],
            time_step,
            BL_x=0.0,
            BL_y=0.5,
            BL_z=0.5,
            use_update_vf=use_update_vf,
            use_update_alpha=use_update_alpha,
        )
        p_adj += self.interp_macu_3_grad3D_adjoint_custom(
            u_p_adj[1],
            grad_u_p_adj[1, :],
            u_y,
            u_y_adj,
            p,
            self.mac_alpha[0].data[1],
            time_step,
            BL_x=0.5,
            BL_y=0.0,
            BL_z=0.5,
            use_update_vf=use_update_vf,
            use_update_alpha=use_update_alpha,
        )
        p_adj += self.interp_macu_3_grad3D_adjoint_custom(
            u_p_adj[2],
            grad_u_p_adj[2, :],
            u_z,
            u_z_adj,
            p,
            self.mac_alpha[0].data[2],
            time_step,
            BL_x=0.5,
            BL_y=0.5,
            BL_z=0.0,
            use_update_vf=use_update_vf,
            use_update_alpha=use_update_alpha,
        )
        return p_adj

    def __init__(self, dim, dx, c_dx, mac_alpha, cell_type, use_update_alpha):
        self.dim = dim
        self.dx = dx
        self.mac_alpha = mac_alpha
        self.cell_type = cell_type
        self.use_update_alpha = use_update_alpha

        self.c_dx = c_dx

        self.intp_order = 3
        self.shape_min = 0
        self.shape_max = 4
        if self.dim == 2:
            self.interp_u_MAC_grad = self.interp_u_MAC_grad2D
            self.interp_u_MAC_grad_adjoint = self.interp_u_MAC_grad2D_adjoint
            self.interp_u_MAC_grad_adjoint_custom = self.interp_u_MAC_grad2D_adjoint_custom
            self.interp_ctr = self.interp_ctr2D
            self.interp_ctr_adjoint = self.interp_ctr2D_adjoint
        elif self.dim == 3:
            self.interp_u_MAC_grad = self.interp_u_MAC_grad3D
            self.interp_u_MAC_grad_adjoint = self.interp_u_MAC_grad3D_adjoint
            self.interp_u_MAC_grad_adjoint_custom = self.interp_u_MAC_grad3D_adjoint_custom
            self.interp_ctr = self.interp_ctr3D
            self.interp_ctr_adjoint = self.interp_ctr3D_adjoint
        print("intp", self.dim, self.shape_min, self.shape_max, self.intp_order)
