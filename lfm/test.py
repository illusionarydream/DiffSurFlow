for i, j, k in ti.ndrange(uz_type.shape[0], uz_type.shape[1], uz_type.shape[2]):
    sample_start, sample_end = 2, 12
    # upper pressure
    if uz_type[i, j, k] == 2 and uz_type[i, j, k + 1] == 0:
        for dk in range(sample_start, sample_end):
            pu = sample3D_with_time(p, i, j, k + dk, P_step)
            self.P_sum[loss_idx] += pu

    # lower pressure
    if uz_type[i, j, k] == 2 and uz_type[i, j, k - 1] == 0:
        for dk in range(sample_start, sample_end):
            pb = sample3D_with_time(p, i, j, k - dk, P_step)
            self.P_sum[loss_idx] -= pb
