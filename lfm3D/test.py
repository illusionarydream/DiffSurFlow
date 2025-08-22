for i, j in ti.ndrange(psi_x.shape[1], psi_x.shape[2]):
    neg_dt = -1 * dt  # travel back in time
    # first
    u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
        u_x0,
        u_y0,
        psi_x[tU_in, i, j],
        tU_mid,
    )
    dT_x_dt1 = grad_u_at_psi @ T_x[tU_in, i, j]  # time derivative of T
    # prepare second
    psi_x1 = psi_x[tU_in, i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
    T_x1 = T_x[tU_in, i, j] + 0.5 * neg_dt * dT_x_dt1
    # second
    u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
        u_x0,
        u_y0,
        psi_x1,
        tU_mid,
    )
    dT_x_dt2 = grad_u_at_psi @ T_x1  # time derivative of T
    # prepare third
    psi_x2 = psi_x[tU_in, i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
    T_x2 = T_x[tU_in, i, j] + 0.5 * neg_dt * dT_x_dt2
    # third
    u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
        u_x0,
        u_y0,
        psi_x2,
        tU_mid,
    )
    dT_x_dt3 = grad_u_at_psi @ T_x2  # time derivative of T
    # prepare fourth
    psi_x3 = psi_x[tU_in, i, j] + 1.0 * neg_dt * u3
    T_x3 = T_x[tU_in, i, j] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
    # fourth
    u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
        u_x0,
        u_y0,
        psi_x3,
        tU_mid,
    )
    dT_x_dt4 = grad_u_at_psi @ T_x3  # time derivative of T

    # final advance
    psi_x[tU_out, i, j] = psi_x[tU_in, i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
    T_x[tU_out, i, j] = T_x[tU_in, i, j] + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full
