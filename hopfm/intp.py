from taichi_utils import *

@ti.data_oriented
class GridInterpolator:
    # linear intp kernel
    @ti.func
    def N_1(self, x):
        return 1.0-ti.abs(x)
        
    @ti.func
    def dN_1(self, x):
        result = -1.0
        if x < 0.:
            result = 1.0
        return result
    
    # polynomial intp kernel
    @ti.func
    def N_2(self, x):
        result = 0.0
        abs_x = ti.abs(x)
        if abs_x < 0.5:
            result = 3.0/4.0 - abs_x ** 2
        elif abs_x < 1.5:
            result = 0.5 * (3.0/2.0-abs_x) ** 2
        return result
        
    @ti.func
    def dN_2(self, x):
        result = 0.0
        abs_x = ti.abs(x)
        if abs_x < 0.5:
            result = -2 * abs_x
        elif abs_x < 1.5:
            result = 0.5 * (2 * abs_x - 3)
        if x < 0.0: # if x < 0 then abs_x is -1 * x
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
            result = 0.5 * abs_x ** 3 - abs_x ** 2 + 2.0/3.0
        elif abs_x < 2.0:
            result = 1.0 / 6.0 * (2.0-abs_x) ** 3
        return result
        
    @ti.func
    def dN_3(self, x):
        result = 0.0
        # abs_x = ti.abs(x)
        if x < -2:
            pass
        elif x < -1: #[-2,-1]
            result = 0.5 * (2 + x)**2
        elif x < 0: #[-1,0]
            result = -1.5 * x**2 - 2 * x
        elif x < 1.0: #[0,1]
            result = 1.5 * x**2 - 2 * x
        elif x < 2.0: #[1,2]
            result = - 0.5 * (2 - x)**2
        return result

    @ti.func
    def d2N_3(self, x):
        result = 0.0
        if x < -2:
            pass
        elif x < -1: #[-2,-1]
            result = (2 + x)
        elif x < 0: #[-1,0]
            result = -3 * x - 2
        elif x < 1.0: #[0,1]
            result = 3 * x - 2
        elif x < 2.0: #[1,2]
            result = (2 - x)
        return result


    @ti.func
    def interp_macu_2_grad(self, vf, p, dx, BL_x=0.5, BL_y=0.5):
        u_dim, v_dim = vf.shape

        u, v = p / dx
        u = u - BL_x
        v = v - BL_y
        s = ti.max(self.intp_order - 1, ti.min(u, u_dim - self.intp_order - eps))
        t = ti.max(self.intp_order - 1, ti.min(v, v_dim - self.intp_order - eps))

        # floor
        iu, iv = ti.floor(s), ti.floor(t)

        partial_x = 0.
        partial_y = 0.
        interped = 0.

        new_C = ti.Matrix.zero(float, 2, 2)

        # loop over 16 indices
        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                x_p_x_i = s - (iu + i)
                y_p_y_i = t - (iv + j)
                value = sample(vf, iu + i, iv + j)
                partial_x += 1. / dx * (value * self.shape_dN(x_p_x_i) * self.shape_N(y_p_y_i))
                partial_y += 1. / dx * (value * self.shape_N(x_p_x_i) * self.shape_dN(y_p_y_i))
                interped += value * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i)
                # dpos = ti.Vector([-x_p_x_i, -y_p_y_i])
                # vector_value = ti.Vector([value, 0.0])
                # if is_y:
                #     vector_value = ti.Vector([0.0, value])
                # new_C += 4 * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i) * vector_value.outer_product(dpos) / dx

        return interped, ti.Vector([partial_x, partial_y])


    @ti.func
    def interp_macu_2_grad_hessian(self, vf, p, dx, BL_x=0.5, BL_y=0.5):
        u_dim, v_dim = vf.shape

        u, v = p / dx
        u = u - BL_x
        v = v - BL_y
        s = ti.max(self.intp_order - 1, ti.min(u, u_dim - self.intp_order - eps))
        t = ti.max(self.intp_order - 1, ti.min(v, v_dim - self.intp_order - eps))

        # floor
        iu, iv = ti.floor(s), ti.floor(t)

        partial_x = 0.
        partial_y = 0.
        interped = 0.

        new_C = ti.Matrix.zero(float, 2, 2)
        hessian = ti.Matrix.zero(float, 2, 2)
        dx2=dx**2

        # loop over 16 indices
        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                x_p_x_i = s - (iu + i)
                y_p_y_i = t - (iv + j)
                value = sample(vf, iu + i, iv + j)
                partial_x += 1. / dx * (value * self.shape_dN(x_p_x_i) * self.shape_N(y_p_y_i))
                partial_y += 1. / dx * (value * self.shape_N(x_p_x_i) * self.shape_dN(y_p_y_i))
                interped += value * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i)
                dpos = ti.Vector([-x_p_x_i, -y_p_y_i])
                vector_value = ti.Vector([value, 0.0])
                # if is_y:
                #     vector_value = ti.Vector([0.0, value])
                new_C += 4 * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i) * vector_value.outer_product(dpos) / dx
                hessian[0,0] += 1. / dx2 * value * (self.shape_d2N(x_p_x_i) * self.shape_N(y_p_y_i))
                hessian[0,1] += 1. / dx2 * value * (self.shape_dN(x_p_x_i) * self.shape_dN(y_p_y_i))
                hessian[1,0] += 1. / dx2 * value * (self.shape_dN(x_p_x_i) * self.shape_dN(y_p_y_i))
                hessian[1,1] += 1. / dx2 * value * (self.shape_N(x_p_x_i) * self.shape_d2N(y_p_y_i))
        return interped, ti.Vector([partial_x, partial_y]), hessian


    @ti.func
    def interp_macdu_2_hessian(self, vf, p, dx, BL_x=0.5, BL_y=0.5, use_u=False):
        u_dim, v_dim = vf.shape

        u, v = p / dx
        u = u - BL_x
        v = v - BL_y
        s = ti.max(self.intp_order - 1, ti.min(u, u_dim - self.intp_order - eps))
        t = ti.max(self.intp_order - 1, ti.min(v, v_dim - self.intp_order - eps))

        # floor
        iu, iv = ti.floor(s), ti.floor(t)

        partial_x = ti.Vector([0.0, 0.0])
        partial_y = ti.Vector([0.0, 0.0])
        interped = ti.Vector([0.0, 0.0])

        hessian = ti.Matrix.zero(float, 2, 2)
        dx2=dx**2

        # loop over 16 indices
        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                x_p_x_i = s - (iu + i)
                y_p_y_i = t - (iv + j)
                mat = sample(vf, iu + i, iv + j)
                value = mat[1,:]
                if use_u:
                    value=mat[0,:]
                partial_x += 1. / dx * (value * self.shape_dN(x_p_x_i) * self.shape_N(y_p_y_i))
                partial_y += 1. / dx * (value * self.shape_N(x_p_x_i) * self.shape_dN(y_p_y_i))
                interped += value * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i)
                
        return interped, ti.Matrix.cols([partial_x, partial_y])

    @ti.func
    def interp_macT_2_grad(self, vf, p, dx, BL_x=0.5, BL_y=0.5, use_u=False):
        u_dim, v_dim = vf.shape

        u, v = p / dx
        u = u - BL_x
        v = v - BL_y
        s = ti.max(self.intp_order - 1, ti.min(u, u_dim - self.intp_order - eps))
        t = ti.max(self.intp_order - 1, ti.min(v, v_dim - self.intp_order - eps))

        # floor
        iu, iv = ti.floor(s), ti.floor(t)

        partial_x = ti.Matrix([[0.0, 0.0],[0.0, 0.0]])
        partial_y = ti.Matrix([[0.0, 0.0],[0.0, 0.0]])
        interped = ti.Matrix([[0.0, 0.0],[0.0, 0.0]])

        hessian = ti.Matrix.zero(float, 2, 2)
        dx2=dx**2

        # loop over 16 indices
        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                x_p_x_i = s - (iu + i)
                y_p_y_i = t - (iv + j)
                value = sample(vf, iu + i, iv + j)
                # value = mat[1,:]
                # if use_u:
                #     value=mat[0,:]
                partial_x += 1. / dx * (value * self.shape_dN(x_p_x_i) * self.shape_N(y_p_y_i))
                partial_y += 1. / dx * (value * self.shape_N(x_p_x_i) * self.shape_dN(y_p_y_i))
                interped += value * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i)

        ret=partial_x
        if not use_u:
            ret=partial_y
        return interped, ret

    @ti.func
    def interp_macdT_2_value(self, vf, p, dx, BL_x=0.5, BL_y=0.5, use_u=False):
        u_dim, v_dim = vf.shape

        u, v = p / dx
        u = u - BL_x
        v = v - BL_y
        s = ti.max(self.intp_order - 1, ti.min(u, u_dim - self.intp_order - eps))
        t = ti.max(self.intp_order - 1, ti.min(v, v_dim - self.intp_order - eps))

        # floor
        iu, iv = ti.floor(s), ti.floor(t)

        interped = ti.Matrix([[0.0, 0.0],[0.0, 0.0]])

        # loop over 16 indices
        for i in range(self.shape_min, self.shape_max):
            for j in range(self.shape_min, self.shape_max):
                x_p_x_i = s - (iu + i)
                y_p_y_i = t - (iv + j)
                value = sample(vf, iu + i, iv + j)
                interped += value * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i)
        return interped


    # duplicated func
    # @ti.func
    # def interp_grad_imp(self, vf, p, dx, BL_x = 0.5, BL_y = 0.5, is_y=False):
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

    #     new_C = ti.Vector([0.0, 0.0])
    #     # interped_imp = 0.

    #     # loop over 16 indices
    #     for i in range(self.shape_min, self.shape_max):
    #         for j in range(self.shape_min, self.shape_max):
    #             x_p_x_i = s - (iu + i)
    #             y_p_y_i = t - (iv + j)
    #             value = sample(vf, iu + i, iv + j)
    #             # imp_value = sample(imp, iu + i, iv + j)
    #             dw_x = 1./dx * self.shape_dN(x_p_x_i) * self.shape_N(y_p_y_i)
    #             dw_y = 1./dx * self.shape_N(x_p_x_i) * self.shape_dN(y_p_y_i)
    #             partial_x += value * dw_x
    #             partial_y += value * dw_y
    #             interped += value * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i)
    #             new_C += ti.Vector([dw_x, dw_y]) * value
    #             # interped_imp += imp_value * self.shape_N(x_p_x_i) * self.shape_N(y_p_y_i)
        
    #     return interped, ti.Vector([partial_x, partial_y]), new_C

    @ti.func
    def interp_u_MAC_grad(self, u_x, u_y, p, dx):
        u_x_p, grad_u_x_p = self.interp_macu_2_grad(u_x, p, dx, BL_x=0.0, BL_y=0.5)
        u_y_p, grad_u_y_p = self.interp_macu_2_grad(u_y, p, dx, BL_x=0.5, BL_y=0.0)
        return ti.Vector([u_x_p, u_y_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p])
    
    @ti.func
    def interp_u_MAC_grad_no_recursion(self, u_x, u_y, p, dx):
        u_dim, v_dim = u_x.shape
        u, v = p / dx
        u_x_s = ti.max(self.intp_order - 1, ti.min(u - 0.0, u_dim - self.intp_order - eps))
        u_x_t = ti.max(self.intp_order - 1, ti.min(v - 0.5, v_dim - self.intp_order - eps))
        u_y_s = ti.max(self.intp_order - 1, ti.min(u - 0.5, u_dim - self.intp_order - eps))
        u_y_t = ti.max(self.intp_order - 1, ti.min(v - 0.0, v_dim - self.intp_order - eps))
        u_x_iu, u_x_iv = ti.floor(u_x_s), ti.floor(u_x_t)
        u_y_iu, u_y_iv = ti.floor(u_y_s), ti.floor(u_y_t)
        u_x_partial_x, u_x_partial_y, u_x_interped = 0.0, 0.0, 0.0
        u_y_partial_x, u_y_partial_y, u_y_interped = 0.0, 0.0, 0.0
        
        for i in ti.static(range(self.shape_min, self.shape_max)):
            for j in ti.static(range(self.shape_min, self.shape_max)):
                x_p_x_i0 = u_x_s - (u_x_iu + i)
                y_p_y_i0 = u_x_t - (u_x_iv + j)
                x_p_x_i1 = u_y_s - (u_y_iu + i)
                y_p_y_i1 = u_y_t - (u_y_iv + j)
                value0 = sample(u_x, u_x_iu + i, u_x_iv + j)
                value1 = sample(u_y, u_y_iu + i, u_y_iv + j)
                u_x_partial_x += 1. / dx * (value0 * self.shape_dN(x_p_x_i0) * self.shape_N(y_p_y_i0))
                u_x_partial_y += 1. / dx * (value0 * self.shape_N(x_p_x_i0) * self.shape_dN(y_p_y_i0))
                u_y_partial_x += 1. / dx * (value1 * self.shape_dN(x_p_x_i1) * self.shape_N(y_p_y_i1))
                u_y_partial_y += 1. / dx * (value1 * self.shape_N(x_p_x_i1) * self.shape_dN(y_p_y_i1))
                u_x_interped += value0 * self.shape_N(x_p_x_i0) * self.shape_N(y_p_y_i0)
                u_y_interped += value1 * self.shape_N(x_p_x_i1) * self.shape_N(y_p_y_i1)

        grad_u_x_p = ti.Vector([u_x_partial_x, u_x_partial_y])        
        grad_u_y_p = ti.Vector([u_y_partial_x, u_y_partial_y])
        
        return ti.Vector([u_x_interped, u_y_interped]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p])


    @ti.func
    def interp_u_MAC_grad_hessian(self, u_x, u_y, p, dx):
        u_x_p, grad_u_x_p, hessian_u_x_p = self.interp_macu_2_grad_hessian(u_x, p, dx, BL_x=0.0, BL_y=0.5)
        u_y_p, grad_u_y_p, hessian_u_y_p = self.interp_macu_2_grad_hessian(u_y, p, dx, BL_x=0.5, BL_y=0.0)
        return ti.Vector([u_x_p, u_y_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p]), Tensor2(m0=hessian_u_x_p, m1=hessian_u_y_p)
    
    @ti.func
    def interp_u_MAC_grad_hessian_from_grad(self, u_x, u_y, grad_u_x, grad_u_y, p, dx):
        u_x_p, grad_u_x_p = self.interp_macu_2_grad(u_x, p, dx, BL_x=0.0, BL_y=0.5)
        u_y_p, grad_u_y_p = self.interp_macu_2_grad(u_y, p, dx, BL_x=0.5, BL_y=0.0)

        _, hessian_u_x_p = self.interp_macdu_2_hessian(grad_u_x, p, dx, BL_x=0.0, BL_y=0.5, use_u=False)
        _, hessian_u_y_p = self.interp_macdu_2_hessian(grad_u_y, p, dx, BL_x=0.5, BL_y=0.0, use_u=True)

        return ti.Vector([u_x_p, u_y_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p]), Tensor2(m0=hessian_u_y_p, m1=hessian_u_x_p)

        # _, hessian_u_x_p = self.interp_macdu_2_hessian(grad_u_x, p, dx, BL_x=0.0, BL_y=0.5, use_u=True)
        # _, hessian_u_y_p = self.interp_macdu_2_hessian(grad_u_y, p, dx, BL_x=0.5, BL_y=0.0, use_u=False)

        # return ti.Vector([u_x_p, u_y_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p]), Tensor2(m0=hessian_u_x_p, m1=hessian_u_y_p)

    @ti.func
    def interp_dT_MAC(self, dT_x, dT_y, p, dx):
        grad_T_x = self.interp_macdT_2_value(dT_x, p, dx, BL_x=0.0, BL_y=0.5)
        grad_T_y = self.interp_macdT_2_value(dT_y, p, dx, BL_x=0.5, BL_y=0.0)
        return Tensor2(grad_T_x, grad_T_y)

    @ti.func
    def interp_T_MAC_grad(self, T_x, T_y, p, dx):
        _, grad_T_x = self.interp_macT_2_grad(T_x, p, dx, BL_x=0.0, BL_y=0.5, use_u=True)
        _, grad_T_y = self.interp_macT_2_grad(T_y, p, dx, BL_x=0.5, BL_y=0.0, use_u=False)

        tmp=Tensor2(grad_T_x, grad_T_y)
        tmp=tensor_kij_ijk(tmp)

        return tmp

    # duplicated func
    # @ti.func
    # def interp_u_MAC_grad_imp(self, u_x, u_y, p, dx):
    #     u_x_p, grad_u_x_p, C_x = self.interp_grad_imp(u_x, p, dx, BL_x = 0.0, BL_y = 0.5, is_y=False)
    #     u_y_p, grad_u_y_p, C_y = self.interp_grad_imp(u_y, p, dx, BL_x = 0.5, BL_y = 0.0, is_y=True)
    #     return ti.Vector([u_x_p, u_y_p]), ti.Matrix.rows([grad_u_x_p, grad_u_y_p]), C_x, C_y




    def __init__(self, dim=2, intp_order=3):
        self.dim=dim
        self.intp_order=intp_order
        print('intp', self.dim, self.intp_order)

        if self.intp_order==2:
            self.shape_min=-1
            self.shape_max=3
            self.shape_N=self.N_2
            self.shape_dN=self.dN_2
            self.shape_d2N=self.d2N_2
        
        if self.intp_order==3:
            self.shape_min=-2
            self.shape_max=4
            self.shape_N=self.N_3
            self.shape_dN=self.dN_3
            self.shape_d2N=self.d2N_3
    
        print('intp', self.shape_min)
