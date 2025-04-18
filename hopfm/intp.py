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
    def interp_macu_2_grad(self, vf, alpha, p, dx, BL_x=0.5, BL_y=0.5):
        u_dim, v_dim = vf.shape

        inv_dx = 1.0 / dx
        u, v = p * inv_dx
        u = u - BL_x
        v = v - BL_y

        s = ti.max(eps, ti.min(u, u_dim - self.intp_order + 1 - eps))
        t = ti.max(eps, ti.min(v, v_dim - self.intp_order + 1 - eps))

        # floor
        iu, iv = ti.floor(s - 1.0), ti.floor(t - 1.0)
        ds, dt = s - iu, t - iv

        # 3rd order spline(default)
        w_x = [
            1.0 / 6.0 * (2.0 - ds) ** 3,
            2.0 / 3.0 - (ds - 1.0) ** 2 + 0.5 * (ds - 1.0) ** 3,
            2.0 / 3.0 - (ds - 2.0) ** 2 - 0.5 * (ds - 2.0) ** 3,
            1.0 / 6.0 * (ds - 1.0) ** 3,
        ]
        w_y = [
            1.0 / 6.0 * (2.0 - dt) ** 3,
            2.0 / 3.0 - (dt - 1.0) ** 2 + 0.5 * (dt - 1.0) ** 3,
            2.0 / 3.0 - (dt - 2.0) ** 2 - 0.5 * (dt - 2.0) ** 3,
            1.0 / 6.0 * (dt - 1.0) ** 3,
        ]
        dw_x = [
            -0.5 * (2.0 - ds) ** 2,
            1.5 * (ds - 1.0) ** 2 - 2.0 * (ds - 1.0),
            -1.5 * (ds - 2.0) ** 2 - 2.0 * (ds - 2.0),
            0.5 * (ds - 1.0) ** 2,
        ]
        dw_y = [
            -0.5 * (2.0 - dt) ** 2,
            1.5 * (dt - 1.0) ** 2 - 2.0 * (dt - 1.0),
            -1.5 * (dt - 2.0) ** 2 - 2.0 * (dt - 2.0),
            0.5 * (dt - 1.0) ** 2,
        ]

        partial_x = 0.0
        partial_y = 0.0
        interped = 0.0
        weight_sum = 0.0
        # new_C = ti.Matrix.zero(float, 2, 2)

        # get weight sum
        # for i in ti.static(range(self.shape_min, self.shape_max)):
        #     for j in ti.static(range(self.shape_min, self.shape_max)):
        #         weight_sum += sample(alpha, iu + i, iv + j) * w_x[i] * w_y[j]

        # loop over 16 indices
        for i in ti.static(range(self.shape_min, self.shape_max)):
            for j in ti.static(range(self.shape_min, self.shape_max)):
                value = sample(vf, iu + i, iv + j)
                partial_x += inv_dx * value * dw_x[i] * w_y[j]
                partial_y += inv_dx * value * w_x[i] * dw_y[j]
                interped += value * w_x[i] * w_y[j] * sample(alpha, iu + i, iv + j)
                # interped += value * w_x[i] * w_y[j]
                # dpos = ti.Vector([-x_p_x_i, -y_p_y_i])
                # vector_value = ti.Vector([value, 0.0])
                # if is_y:
                #     vector_value = ti.Vector([0.0, value])
                # new_C += 4 * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i) * vector_value.outer_product(dpos) / dx

        return interped, ti.Vector([partial_x, partial_y])

    @ti.func
    def interp_P2G(self, vf, alpha, p, m, grad_m, w, dx, use_APIC, BL_x=0.5, BL_y=0.5, D_idx=0):
        """
        vf: velocity field, (u_dim, v_dim)
        p: particle position, (x, y)
        m: particle momentum, scalar
        grad_m: gradient of particle momentum, scalar
        w: P2G weight, (u_dim, v_dim)
        """
        u_dim, v_dim = vf.shape

        u, v = p / dx
        u = u - BL_x
        v = v - BL_y

        # floor
        iu, iv = ti.floor(u - 1.0), ti.floor(v - 1.0)
        ds, dt = u - iu, v - iv

        w_x = [
            1.0 / 6.0 * (2.0 - ds) ** 3,
            2.0 / 3.0 - (ds - 1.0) ** 2 + 0.5 * (ds - 1.0) ** 3,
            2.0 / 3.0 - (ds - 2.0) ** 2 - 0.5 * (ds - 2.0) ** 3,
            1.0 / 6.0 * (ds - 1.0) ** 3,
        ]
        w_y = [
            1.0 / 6.0 * (2.0 - dt) ** 3,
            2.0 / 3.0 - (dt - 1.0) ** 2 + 0.5 * (dt - 1.0) ** 3,
            2.0 / 3.0 - (dt - 2.0) ** 2 - 0.5 * (dt - 2.0) ** 3,
            1.0 / 6.0 * (dt - 1.0) ** 3,
        ]

        m_alpha = 0.0
        # get m_alpha, interp the alpha value in the particle position
        for i in ti.static(range(self.shape_min, self.shape_max)):
            for j in ti.static(range(self.shape_min, self.shape_max)):
                ii, jj = int(iu + i + eps), int(iv + j + eps)
                if 0 <= ii < u_dim and 0 <= jj < v_dim:
                    m_alpha += alpha[ii, jj] * w_x[i] * w_y[j]

        # loop over 16 indices
        for i in ti.static(range(self.shape_min, self.shape_max)):
            for j in ti.static(range(self.shape_min, self.shape_max)):
                ii, jj = int(iu + i + eps), int(iv + j + eps)
                if 0 <= ii < u_dim and 0 <= jj < v_dim:
                    weight = w_x[i] * w_y[j]
                    dpos = ti.Vector([ii - u, jj - v]) * dx
                    delta = grad_m[D_idx, :].dot(dpos)

                    w[ii, jj] += weight
                    if use_APIC:
                        vf[ii, jj] += (m[D_idx] + delta) * weight * m_alpha
                    else:
                        vf[ii, jj] += (m[D_idx]) * weight * m_alpha

                    # w[ii, jj] += weight
                    # if use_APIC:
                    #     vf[ii, jj] += (m[D_idx] + delta) * weight
                    # else:
                    #     vf[ii, jj] += (m[D_idx]) * weight

    @ti.func
    def interp_ctr_with_time(self, ctr_X, p, dx, output_i, output_j, time_step, BL_x=0.5, BL_y=0.5):
        u_dim, v_dim = ctr_X.shape[1], ctr_X.shape[2]

        u, v = p / dx
        u = u - BL_x
        v = v - BL_y

        iu, iv = ti.floor(u - 1.0), ti.floor(v - 1.0)
        du, dv = u - iu, v - iv

        w_x = [
            1.0 / 6.0 * (2.0 - du) ** 3,
            2.0 / 3.0 - (du - 1.0) ** 2 + 0.5 * (du - 1.0) ** 3,
            2.0 / 3.0 - (du - 2.0) ** 2 - 0.5 * (du - 2.0) ** 3,
            1.0 / 6.0 * (du - 1.0) ** 3,
        ]
        w_y = [
            1.0 / 6.0 * (2.0 - dv) ** 3,
            2.0 / 3.0 - (dv - 1.0) ** 2 + 0.5 * (dv - 1.0) ** 3,
            2.0 / 3.0 - (dv - 2.0) ** 2 - 0.5 * (dv - 2.0) ** 3,
            1.0 / 6.0 * (dv - 1.0) ** 3,
        ]

        interp_res = ti.Vector([0.0, 0.0, 0.0])
        for i in ti.static(range(4)):
            for j in ti.static(range(4)):
                ii, jj = int(iu + i + eps), int(iv + j + eps)
                if 0 <= ii < u_dim and 0 <= jj < v_dim:
                    weight = w_x[i] * w_y[j]
                    interp_res += ctr_X[time_step, ii, jj] * weight

        ctr_X[time_step + 1, output_i, output_j] = interp_res

    # @ti.func
    # def interp_macu_2_grad_hessian(self, vf, p, dx, BL_x=0.5, BL_y=0.5):
    #     u_dim, v_dim = vf.shape

    #     u, v = p / dx
    #     u = u - BL_x
    #     v = v - BL_y
    #     s = ti.max(self.intp_order - 1, ti.min(u, u_dim - self.intp_order - eps))
    #     t = ti.max(self.intp_order - 1, ti.min(v, v_dim - self.intp_order - eps))

    #     # floor
    #     iu, iv = ti.floor(s), ti.floor(t)

    #     partial_x = 0.
    #     partial_y = 0.
    #     interped = 0.

    #     new_C = ti.Matrix.zero(float, 2, 2)
    #     hessian = ti.Matrix.zero(float, 2, 2)
    #     dx2=dx**2

    #     # loop over 16 indices
    #     for i in ti.static(range(self.shape_min, self.shape_max)):
    #         for j in ti.static(range(self.shape_min, self.shape_max)):
    #             x_p_x_i = s - (iu + i)
    #             y_p_y_i = t - (iv + j)
    #             value = sample(vf, iu + i, iv + j)
    #             partial_x += 1. / dx * (value * self.shape_dN(x_p_x_i) * self.shape_N(y_p_y_i))
    #             partial_y += 1. / dx * (value * self.shape_N(x_p_x_i) * self.shape_dN(y_p_y_i))
    #             interped += value * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i)
    #             dpos = ti.Vector([-x_p_x_i, -y_p_y_i])
    #             vector_value = ti.Vector([value, 0.0])
    #             # if is_y:
    #             #     vector_value = ti.Vector([0.0, value])
    #             new_C += 4 * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i) * vector_value.outer_product(dpos) / dx
    #             hessian[0,0] += 1. / dx2 * value * (self.shape_d2N(x_p_x_i) * self.shape_N(y_p_y_i))
    #             hessian[0,1] += 1. / dx2 * value * (self.shape_dN(x_p_x_i) * self.shape_dN(y_p_y_i))
    #             hessian[1,0] += 1. / dx2 * value * (self.shape_dN(x_p_x_i) * self.shape_dN(y_p_y_i))
    #             hessian[1,1] += 1. / dx2 * value * (self.shape_N(x_p_x_i) * self.shape_d2N(y_p_y_i))
    #     return interped, ti.Vector([partial_x, partial_y]), hessian

    # @ti.func
    # def interp_macdu_2_hessian(self, vf, p, dx, BL_x=0.5, BL_y=0.5, use_u=False):
    #     u_dim, v_dim = vf.shape

    #     u, v = p / dx
    #     u = u - BL_x
    #     v = v - BL_y
    #     s = ti.max(self.intp_order - 1, ti.min(u, u_dim - self.intp_order - eps))
    #     t = ti.max(self.intp_order - 1, ti.min(v, v_dim - self.intp_order - eps))

    #     # floor
    #     iu, iv = ti.floor(s), ti.floor(t)

    #     partial_x = ti.Vector([0.0, 0.0])
    #     partial_y = ti.Vector([0.0, 0.0])
    #     interped = ti.Vector([0.0, 0.0])

    #     hessian = ti.Matrix.zero(float, 2, 2)
    #     dx2=dx**2

    #     # loop over 16 indices
    #     for i in ti.static(range(self.shape_min, self.shape_max)):
    #         for j in ti.static(range(self.shape_min, self.shape_max)):
    #             x_p_x_i = s - (iu + i)
    #             y_p_y_i = t - (iv + j)
    #             mat = sample(vf, iu + i, iv + j)
    #             value = mat[1,:]
    #             if use_u:
    #                 value=mat[0,:]
    #             partial_x += 1. / dx * (value * self.shape_dN(x_p_x_i) * self.shape_N(y_p_y_i))
    #             partial_y += 1. / dx * (value * self.shape_N(x_p_x_i) * self.shape_dN(y_p_y_i))
    #             interped += value * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i)

    #     return interped, ti.Matrix.cols([partial_x, partial_y])

    # @ti.func
    # def interp_macT_2_grad(self, vf, p, dx, BL_x=0.5, BL_y=0.5, use_u=False):
    #     u_dim, v_dim = vf.shape

    #     u, v = p / dx
    #     u = u - BL_x
    #     v = v - BL_y
    #     s = ti.max(self.intp_order - 1, ti.min(u, u_dim - self.intp_order - eps))
    #     t = ti.max(self.intp_order - 1, ti.min(v, v_dim - self.intp_order - eps))

    #     # floor
    #     iu, iv = ti.floor(s), ti.floor(t)

    #     partial_x = ti.Matrix([[0.0, 0.0],[0.0, 0.0]])
    #     partial_y = ti.Matrix([[0.0, 0.0],[0.0, 0.0]])
    #     interped = ti.Matrix([[0.0, 0.0],[0.0, 0.0]])

    #     hessian = ti.Matrix.zero(float, 2, 2)
    #     dx2=dx**2

    #     # loop over 16 indices
    #     for i in ti.static(range(self.shape_min, self.shape_max)):
    #         for j in ti.static(range(self.shape_min, self.shape_max)):
    #             x_p_x_i = s - (iu + i)
    #             y_p_y_i = t - (iv + j)
    #             value = sample(vf, iu + i, iv + j)
    #             # value = mat[1,:]
    #             # if use_u:
    #             #     value=mat[0,:]
    #             partial_x += 1. / dx * (value * self.shape_dN(x_p_x_i) * self.shape_N(y_p_y_i))
    #             partial_y += 1. / dx * (value * self.shape_N(x_p_x_i) * self.shape_dN(y_p_y_i))
    #             interped += value * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i)

    #     ret=partial_x
    #     if not use_u:
    #         ret=partial_y
    #     return interped, ret

    # @ti.func
    # def interp_macdT_2_value(self, vf, p, dx, BL_x=0.5, BL_y=0.5, use_u=False):
    #     u_dim, v_dim = vf.shape

    #     u, v = p / dx
    #     u = u - BL_x
    #     v = v - BL_y
    #     s = ti.max(self.intp_order - 1, ti.min(u, u_dim - self.intp_order - eps))
    #     t = ti.max(self.intp_order - 1, ti.min(v, v_dim - self.intp_order - eps))

    #     # floor
    #     iu, iv = ti.floor(s), ti.floor(t)

    #     interped = ti.Matrix([[0.0, 0.0],[0.0, 0.0]])

    #     # loop over 16 indices
    #     for i in ti.static(range(self.shape_min, self.shape_max)):
    #         for j in ti.static(range(self.shape_min, self.shape_max)):
    #             x_p_x_i = s - (iu + i)
    #             y_p_y_i = t - (iv + j)
    #             value = sample(vf, iu + i, iv + j)
    #             interped += value * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i)
    #     return interped

    @ti.func
    def interp_u_MAC_grad(self, u_x, u_y, alpha_x, alpha_y, p, dx):
        u_x_p, grad_u_x_p = self.interp_macu_2_grad(u_x, alpha_x, p, dx, BL_x=0.0, BL_y=0.5)
        u_y_p, grad_u_y_p = self.interp_macu_2_grad(u_y, alpha_y, p, dx, BL_x=0.5, BL_y=0.0)
        return ti.Vector([u_x_p, u_y_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p])

    # @ti.func
    # def interp_u_MAC_grad_hessian(self, u_x, u_y, p, dx):
    #     u_x_p, grad_u_x_p, hessian_u_x_p = self.interp_macu_2_grad_hessian(u_x, p, dx, BL_x=0.0, BL_y=0.5)
    #     u_y_p, grad_u_y_p, hessian_u_y_p = self.interp_macu_2_grad_hessian(u_y, p, dx, BL_x=0.5, BL_y=0.0)
    #     return ti.Vector([u_x_p, u_y_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p]), Tensor2(m0=hessian_u_x_p, m1=hessian_u_y_p)

    # @ti.func
    # def interp_u_MAC_grad_hessian_from_grad(self, u_x, u_y, grad_u_x, grad_u_y, p, dx):
    #     u_x_p, grad_u_x_p = self.interp_macu_2_grad(u_x, p, dx, BL_x=0.0, BL_y=0.5)
    #     u_y_p, grad_u_y_p = self.interp_macu_2_grad(u_y, p, dx, BL_x=0.5, BL_y=0.0)

    #     _, hessian_u_x_p = self.interp_macdu_2_hessian(grad_u_x, p, dx, BL_x=0.0, BL_y=0.5, use_u=False)
    #     _, hessian_u_y_p = self.interp_macdu_2_hessian(grad_u_y, p, dx, BL_x=0.5, BL_y=0.0, use_u=True)

    #     return ti.Vector([u_x_p, u_y_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p]), Tensor2(m0=hessian_u_y_p, m1=hessian_u_x_p)

    #     # _, hessian_u_x_p = self.interp_macdu_2_hessian(grad_u_x, p, dx, BL_x=0.0, BL_y=0.5, use_u=True)
    #     # _, hessian_u_y_p = self.interp_macdu_2_hessian(grad_u_y, p, dx, BL_x=0.5, BL_y=0.0, use_u=False)

    #     # return ti.Vector([u_x_p, u_y_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p]), Tensor2(m0=hessian_u_x_p, m1=hessian_u_y_p)

    # @ti.func
    # def interp_dT_MAC(self, dT_x, dT_y, p, dx):
    #     grad_T_x = self.interp_macdT_2_value(dT_x, p, dx, BL_x=0.0, BL_y=0.5)
    #     grad_T_y = self.interp_macdT_2_value(dT_y, p, dx, BL_x=0.5, BL_y=0.0)
    #     return Tensor2(grad_T_x, grad_T_y)

    # @ti.func
    # def interp_T_MAC_grad(self, T_x, T_y, p, dx):
    #     _, grad_T_x = self.interp_macT_2_grad(T_x, p, dx, BL_x=0.0, BL_y=0.5, use_u=True)
    #     _, grad_T_y = self.interp_macT_2_grad(T_y, p, dx, BL_x=0.5, BL_y=0.0, use_u=False)

    #     tmp=Tensor2(grad_T_x, grad_T_y)
    #     tmp=tensor_kij_ijk(tmp)

    #     return tmp

    # duplicated func
    # @ti.func
    # def interp_u_MAC_grad_imp(self, u_x, u_y, p, dx):
    #     u_x_p, grad_u_x_p, C_x = self.interp_grad_imp(u_x, p, dx, BL_x = 0.0, BL_y = 0.5, is_y=False)
    #     u_y_p, grad_u_y_p, C_y = self.interp_grad_imp(u_y, p, dx, BL_x = 0.5, BL_y = 0.0, is_y=True)
    #     return ti.Vector([u_x_p, u_y_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p]), C_x, C_y

    def __init__(self, dim=2, intp_order=3):
        self.dim = dim
        self.intp_order = intp_order
        print("intp", self.dim, self.intp_order)

        if self.intp_order == 2:
            self.shape_min = 0
            self.shape_max = 3
            self.shape_N = self.N_2
            self.shape_dN = self.dN_2
            self.shape_d2N = self.d2N_2

        # if self.intp_order == 2:
        #     self.shape_min = -1
        #     self.shape_max = 3
        #     self.shape_N = self.N_2
        #     self.shape_dN = self.dN_2
        #     self.shape_d2N = self.d2N_2

        if self.intp_order == 3:
            self.shape_min = 0
            self.shape_max = 4
            self.shape_N = self.N_3
            self.shape_dN = self.dN_3
            self.shape_d2N = self.d2N_3

        print("intp", self.shape_min)
