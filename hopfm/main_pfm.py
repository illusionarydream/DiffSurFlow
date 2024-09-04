#
from hyperparameters import *
from taichi_utils import *
from mgpcg import *
# from init_conditions import *
from io_utils import *
import torch
import sys
import shutil
import time

from intp import GridInterpolator
from tensor import *
from mac_field import MacField
from write_vtk import write_particle_vtk

#
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

res=[res_x,res_y]
mac_res=[[res_x+1,res_y],[res_x,res_y+1]]
dx = 1. / res[1]
half_dx = 0.5 * dx
# upper_boundary = 1 - half_dx
# lower_boundary = half_dx
# right_boundary = res_x * dx - half_dx
# left_boundary = half_dx

ti.init(arch=ti.cuda, device_memory_GB=4.0, debug=False)

vecr = ti.math.vec2
matr = ti.math.mat2
if dim==3:
    vecr = ti.math.vec3
    matr = ti.math.mat3

grid_intp=GridInterpolator(dim=dim, intp_order=2)
use_grad_T=True
use_grad_T_add_E=True

# uniform distribute particles
particles_per_cell_axis = int(ti.sqrt(particles_per_cell))
dist_between_neighbor = dx / particles_per_cell_axis

# solver
boundary_types = ti.Matrix([[2, 2], [2, 2]], ti.i32)  # boundaries: 1 means Dirichlet, 2 means Neumann
solver=None
if dim==2:
    solver=MGPCG_2(boundary_types=boundary_types, N=[res_x, res_y], base_level=3)
elif dim==3:
    solver=MGPCG_3(boundary_types = boundary_types, N = [res_x, res_y, res_z], base_level=3)


# undeformed coordinates (cell center and faces)
# X = ti.Vector.field(2, float, shape=(res_x, res_y))
grid_X=ti.Vector.field(dim, float, shape=res)
# X_horizontal = ti.Vector.field(2, float, shape=(res_x + 1, res_y))
# X_vertical = ti.Vector.field(2, float, shape=(res_x, res_y + 1))
mac_grid_X=MacField(dim, res, vecr, float)
center_coords_func(grid_X, dx)
horizontal_coords_func(mac_grid_X.data[0], dx)
vertical_coords_func(mac_grid_X.data[1], dx)

# back flow map
mac_grid_T=MacField(dim, res, vecr, float)
# T_x_grid = ti.Vector.field(2, float, shape=(res_x + 1, res_y))  # d_psi / d_x
# T_y_grid = ti.Vector.field(2, float, shape=(res_x, res_y + 1))  # d_psi / d_y
mac_grid_psi=MacField(dim, res, vecr, float)
# psi_x_grid = ti.Vector.field(2, float, shape=(res_x + 1, res_y))  # x coordinate
# psi_y_grid = ti.Vector.field(2, float, shape=(res_x, res_y + 1))  # y coordinate

# P2G weight storage
mac_grid_p2g_weight=MacField(dim, res, float, float)
# p2g_weight_x = ti.field(float, shape=(res_x + 1, res_y))
# p2g_weight_y = ti.field(float, shape=(res_x, res_y + 1))

# velocity storage
grid_u = ti.Vector.field(dim, float, shape=res) # velocity for visualization
grid_w = ti.field(float, shape=res) # vorticity for visualization
mac_grid_u=MacField(dim, res, float, float)
mac_grid_grad_u=MacField(dim, res, matr, float)
mac_grid_tmp_T=MacField(dim, res, matr, float)
# u_x = ti.field(float, shape=(res_x + 1, res_y)) # MAC grid
# u_y = ti.field(float, shape=(res_x, res_y + 1)) # MAC grid

# particle storage
initial_particle_num = res_x * res_y * particles_per_cell
particle_num = initial_particle_num * total_particles_num_ratio
current_particle_num = ti.field(int, shape=1)
particle_x = ti.Vector.field(dim, float, shape=particle_num) # x
particle_x_tmp = ti.Vector.field(dim, float, shape=particle_num) 
# particles_pos = ti.Vector.field(2, float, shape=particle_num)
# particles_pos_backup = ti.Vector.field(2, float, shape=particle_num)
particle_m = ti.Vector.field(dim, float, shape=particle_num) # m
# particles_imp = ti.Vector.field(dim, float, shape=particle_num) # m
particle_m_a = ti.Vector.field(dim, float, shape=particle_num) # m_a
# particles_init_imp = ti.Vector.field(dim, float, shape=particle_num) # m_a
particle_m_b = ti.Vector.field(dim, float, shape=particle_num)
# particles_init_imp_grad_m = ti.Vector.field(dim, float, shape=particle_num)

# back flow map
particle_T_ac = ti.Matrix.field(dim, dim, float, shape=particle_num)  # T_ac
# T_x = ti.Vector.field(2, float, shape=particle_num)  # d_psi / d_x
# T_y = ti.Vector.field(2, float, shape=particle_num)  # d_psi / d_y
particle_T_ab = ti.Matrix.field(dim, dim, float, shape=particle_num)  # T_ab
# T_x_init = ti.Vector.field(2, float, shape=particle_num)  # T_ab
# T_y_init = ti.Vector.field(2, float, shape=particle_num)  # T_ab
particle_T_bc = ti.Matrix.field(dim, dim, float, shape=particle_num)  # T_bc
# T_x_grad_m = ti.Vector.field(2, float, shape=particle_num)  # T_bc
# T_y_grad_m = ti.Vector.field(2, float, shape=particle_num)  # T_bc
particle_psi = ti.Vector.field(dim, float, shape=particle_num)  # x coordinate

# paticles in each cell
cell_max_particle_num = int(cell_max_particle_num_ratio * particles_per_cell)
cell_particle_num = ti.field(int, shape=(res_x, res_y))
cell_particles_id = ti.field(int, shape=(res_x, res_y, cell_max_particle_num))

# APIC
particle_grad_m = ti.Matrix.field(dim, dim, float, shape=particle_num)
# C_x = ti.Vector.field(2, float, shape=particle_num) # grad m
# C_y = ti.Vector.field(2, float, shape=particle_num) # grad m
particle_grad_m_b = ti.Matrix.field(dim, dim, float, shape=particle_num)
# init_C_x = ti.Vector.field(2, float, shape=particle_num) # grad m0
# init_C_y = ti.Vector.field(2, float, shape=particle_num) # grad m0

particle_grad=ti.Struct.field({'gt':Tensor2}, shape=particle_num)

# some helper storage
mac_grid_u_tmp=MacField(dim, res, float, float)
# tmp_u_x = ti.field(float, shape=(res_x + 1, res_y))
# tmp_u_y = ti.field(float, shape=(res_x, res_y + 1))

# CFL related
max_speed = ti.field(float, shape=())


# smoke
init_smoke = ti.Vector.field(3, float, shape=res)
smoke = ti.Vector.field(3, float, shape=res)
tmp_smoke = ti.Vector.field(3, float, shape=res)
err_smoke = ti.Vector.field(3, float, shape=res)

# vortex velocity field
@ti.func
def angular_vel_func(r, rad, strength):
    r = r + 1e-6
    linear_vel = strength * 1./r * (1.-ti.exp(-(r**2)/(rad**2)))
    return 1./r * linear_vel

@ti.kernel
def stripe_func(qf: ti.template(), pf: ti.template(), x_start: float, x_end: float):
    for i, j in qf:
        if x_start <= pf[i,j].x <= x_end and 0.15 <= pf[i,j].y <= 0.85:
            qf[i, j] = ti.Vector([0.0, 0.0, 0.0])
        else:
            qf[i, j] = ti.Vector([1.0, 1.0, 1.0])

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
def init_particles_pos_uniform(particles_pos: ti.template(), X: ti.template(),
                       res_x: int, particles_per_cell: int, dx: float, particles_per_cell_axis: int,
                       dist_between_neighbor: float):
    particles_x_num = particles_per_cell_axis * res_x

    for i in particles_pos:
        id_x = i % particles_x_num
        id_y = i // particles_x_num
        particles_pos[i] = (ti.Vector([id_x, id_y]) + 0.5) * dist_between_neighbor
            
@ti.kernel
def init_particles_imp(particles_imp: ti.template(), particles_init_imp: ti.template(), particles_pos: ti.template(),
                       u_x: ti.template(), u_y: ti.template(), dx: float):
    for i in particles_imp:
        particles_imp[i], _, new_C_x, new_C_y = grid_intp.interp_u_MAC_grad_imp(u_x, u_y, particles_pos[i], dx)
        particles_init_imp[i] = particles_imp[i]

@ti.kernel
def init_particles_imp_grad_m(particles_imp: ti.template(), particles_pos: ti.template(),
                                u_x: ti.template(), u_y: ti.template(),
                                C: ti.template(), dx: float):
    for i in particles_imp:
        particles_imp[i], _, new_C_x, new_C_y = grid_intp.interp_u_MAC_grad_imp(u_x, u_y, particles_pos[i], dx)
        C[i] = ti.Matrix.rows([new_C_x, new_C_y])


@ti.kernel
def calc_max_speed():
    max_speed[None] = 1.e-3 # avoid dividing by zero
    if ti.static(dim==2):
        for i, j in ti.ndrange(res[0], res[1]):
            u = 0.5 * (mac_grid_u.data[0][i, j] + mac_grid_u.data[0][i + 1, j])
            v = 0.5 * (mac_grid_u.data[1][i, j] + mac_grid_u.data[1][i, j + 1])
            speed = ti.sqrt(u ** 2 + v ** 2)
            ti.atomic_max(max_speed[None], speed)
    elif ti.static(dim==3):
        for i, j, k in ti.ndrange(res[0], res[1], res[2]):
            u = 0.5 * (mac_grid_u.data[0][i, j, k] + mac_grid_u.data[0][i+1, j, k])
            v = 0.5 * (mac_grid_u.data[1][i, j, k] + mac_grid_u.data[1][i, j+1, k])
            w = 0.5 * (mac_grid_u.data[2][i, j, k] + mac_grid_u.data[2][i, j, k+1])
            speed = ti.sqrt(u ** 2 + v ** 2 + w ** 2)
            ti.atomic_max(max_speed[None], speed)

@ti.kernel
def reset_to_identity_grid():
    for I in ti.grouped(mac_grid_psi.data[0]):
        mac_grid_psi.data[0][I]=mac_grid_X.data[0][I]
    for I in ti.grouped(mac_grid_psi.data[1]):
        mac_grid_psi.data[1][I]=mac_grid_X.data[1][I]
    
    for I in ti.grouped(mac_grid_T.data[0]):
        mac_grid_T.data[0][I]=ti.Vector.unit(dim, 0)
    for I in ti.grouped(mac_grid_T.data[1]):
        mac_grid_T.data[1][I]=ti.Vector.unit(dim, 1)

@ti.kernel
def reset_to_identity(psi:ti.template(), T:ti.template()):
    for i in psi: 
        psi[i] = particle_x[i]
        T[i] = ti.Matrix.diag(dim,1)



@ti.kernel
def RK4_grid(psi_x: ti.template(), T_x: ti.template(),
             u_x0: ti.template(), u_y0: ti.template(), dt: float):
    neg_dt = -1 * dt  # travel back in time
    for i, j in psi_x:
        # first
        u1, grad_u_at_psi = grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x[i, j], dx)
        dT_x_dt1 = grad_u_at_psi @ T_x[i, j]  # time derivative of T
        # prepare second
        psi_x1 = psi_x[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
        T_x1 = T_x[i, j] + 0.5 * neg_dt * dT_x_dt1
        # second
        u2, grad_u_at_psi = grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x1, dx)
        dT_x_dt2 = grad_u_at_psi @ T_x1  # time derivative of T
        # prepare third
        psi_x2 = psi_x[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
        T_x2 = T_x[i, j] + 0.5 * neg_dt * dT_x_dt2
        # third
        u3, grad_u_at_psi = grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x2, dx)
        dT_x_dt3 = grad_u_at_psi @ T_x2  # time derivative of T
        # prepare fourth
        psi_x3 = psi_x[i, j] + 1.0 * neg_dt * u3
        T_x3 = T_x[i, j] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
        # fourth
        u4, grad_u_at_psi = grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x3, dx)
        dT_x_dt4 = grad_u_at_psi @ T_x3  # time derivative of T
        # final advance
        psi_x[i, j] = psi_x[i, j] + neg_dt * 1. / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
        T_x[i, j] = T_x[i, j] + neg_dt * 1. / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full

@ti.kernel
def RK4_T_forward(psi: ti.template(), T: ti.template(),
                  u_x0: ti.template(), u_y0: ti.template(), dt: float, advect_psi: int):
    for i in psi:
        # if particles_active[i] == 1:
            # first
            u1, grad_u_at_psi = grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi[i], dx)
            dTdt1 = T[i] @ grad_u_at_psi
            # prepare second
            psi1 = psi[i] + 0.5 * dt * u1  # advance 0.5 steps
            T1=T[i] - 0.5 * dt * dTdt1
            # second
            u2, grad_u_at_psi = grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi1, dx)
            dTdt2 = T1 @ grad_u_at_psi
            # prepare third
            psi_x2 = psi[i] + 0.5 * dt * u2  # advance 0.5 again
            T2=T[i] - 0.5 * dt * dTdt2
            # third
            u3, grad_u_at_psi = grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x2, dx)
            dTdt3 = T2 @ grad_u_at_psi
            # prepare fourth
            psi_x3 = psi[i] + 1.0 * dt * u3
            T3 = T[i] - 1.0 * dt * dTdt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x3, dx)
            dTdt4 = T3 @ grad_u_at_psi
            # final advance
            if advect_psi:
                psi[i] = psi[i] + dt * 1. / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T[i] = T[i] - dt * 1. / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

@ti.kernel
def update_grid_grad_u(grad_u_x:ti.template(),grad_u_y:ti.template(),
                        u_x0: ti.template(), u_y0: ti.template(), dx: float):
    for i,j in grad_u_x:
        x=ti.Vector([i, j + 0.5]) * dx # same position as u_x
        u, grad_u = grid_intp.interp_u_MAC_grad(u_x0, u_y0, x, dx)
        grad_u_x[i,j] = grad_u
    
    for i,j in grad_u_y:
        x=ti.Vector([i + 0.5, j]) * dx # same position as u_y
        u, grad_u = grid_intp.interp_u_MAC_grad(u_x0, u_y0, x, dx)
        grad_u_y[i,j] = grad_u

@ti.kernel
def P2G_T(T: ti.template(), x: ti.template(), T_x: ti.template(), T_y: ti.template(),
        p2g_weight_x: ti.template(), p2g_weight_y: ti.template()):
    
    T_x.fill(0.0)
    T_y.fill(0.0)
    p2g_weight_x.fill(0.0)
    p2g_weight_y.fill(0.0)

    for i in T:
        pos = x[i] / dx
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1))
        for offset in ti.static(ti.grouped(ti.ndrange(*((grid_intp.shape_min, grid_intp.shape_max),) * dim))):
            face_id = base_face_id + offset
            if 0 <= face_id[0] <= res_x and 0 <= face_id[1] < res_y:
                weight = grid_intp.shape_N(pos[0] - face_id[0]) * grid_intp.shape_N(pos[1] - face_id[1] - 0.5)
                dpos = ti.Vector([face_id[0] - pos[0], face_id[1] + 0.5 - pos[1]]) * dx
                p2g_weight_x[face_id] += weight
                T_x[face_id] += (T[i]) * weight


        # vertical impulse
        # base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1)) + ti.Vector.unit(dim, 1)
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0))
        for offset in ti.static(ti.grouped(ti.ndrange(*((grid_intp.shape_min, grid_intp.shape_max),) * dim))):
            face_id = base_face_id + offset
            if 0 <= face_id[0] < res_x and 0 <= face_id[1] <= res_y:
                weight = grid_intp.shape_N(pos[0] - face_id[0] - 0.5) * grid_intp.shape_N(pos[1] - face_id[1])
                dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] - pos[1]]) * dx
                p2g_weight_y[face_id] += weight
                T_y[face_id] += (T[i]) * weight

    min_weight_x[None]=1e6
    max_weight_x[None]=0
    for I in ti.grouped(p2g_weight_x):
        if p2g_weight_x[I] > 0:
            scale = 1. / p2g_weight_x[I]
            T_x[I] *= scale

    min_weight_y[None]=1e6
    max_weight_y[None]=0
    for I in ti.grouped(p2g_weight_y):
        if p2g_weight_y[I] > 0:
            scale = 1. / p2g_weight_y[I]
            T_y[I] *= scale

@ti.kernel
def G2P_grad_T(grad: ti.template(), x: ti.template(), T_x: ti.template(), T_y: ti.template()):
    for i in grad.gt:
        grad.gt[i]=grid_intp.interp_T_MAC_grad(T_x,T_y,x[i],dx)
    

# TODO: RK4 for gradT!!
@ti.kernel
def RK4_T_grad_forward(psi: ti.template(), T: ti.template(), grad: ti.template(),
                  u_x0: ti.template(), u_y0: ti.template(), grad_u_x0: ti.template(), grad_u_y0: ti.template(), dt: float, advect_psi: int):
    for i in psi:
        # if particles_active[i] == 1:
            # first
            u1, grad_u_at_psi1, hessian_u_at_psi1 = grid_intp.interp_u_MAC_grad_hessian_from_grad(u_x0, u_y0, grad_u_x0, grad_u_y0, psi[i], dx)
            dTdt1 = T[i] @ grad_u_at_psi1
            # prepare second
            A=mul_t_imk_m_mj(grad.gt[i],grad_u_at_psi1)
            B=mul_tm(grad.gt[i],grad_u_at_psi1)
            C=mul_mt(T[i],hessian_u_at_psi1)
            dgTdt1=add_tt(C,add_tt(A,B))
            
            gT1 = add_tt(grad.gt[i], mul_ts(dgTdt1, -0.5*dt))
            psi1 = psi[i] + 0.5 * dt * u1  # advance 0.5 steps
            T1=T[i] - 0.5 * dt * dTdt1

            E1=mul_tm(mul_t_imk_m_mj(grad.gt[i],grad_u_at_psi1),grad_u_at_psi1)
            # dgTdtdt = mul_ts(dgTdtdt, -0.5 * dt)
            # # dgTdt1=add_tt(dgTdt1,dgTdtdt)

            # second
            u2, grad_u_at_psi2, hessian_u_at_psi2 = grid_intp.interp_u_MAC_grad_hessian_from_grad(u_x0, u_y0, grad_u_x0, grad_u_y0, psi1, dx)
            dTdt2 = T1 @ grad_u_at_psi2
            # prepare third
            A=mul_t_imk_m_mj(gT1,grad_u_at_psi2)
            B=mul_tm(gT1,grad_u_at_psi2)
            C=mul_mt(T1,hessian_u_at_psi2)
            dgTdt2=add_tt(C,add_tt(A,B))
            
            # dgTdt2=add_tt(dgTdt2,dgTdtdt)
            
            gT2 = add_tt(grad.gt[i], mul_ts(dgTdt2, -0.5*dt))
            psi_x2 = psi[i] + 0.5 * dt * u2  # advance 0.5 again
            T2=T[i] - 0.5 * dt * dTdt2

            E2=mul_tm(mul_t_imk_m_mj(gT1,grad_u_at_psi2),grad_u_at_psi2)
            # dgTdtdt = mul_ts(dgTdtdt, -0.5 * dt)
            # # dgTdt2=add_tt(dgTdt2,dgTdtdt)

            # third
            u3, grad_u_at_psi3, hessian_u_at_psi3 = grid_intp.interp_u_MAC_grad_hessian_from_grad(u_x0, u_y0, grad_u_x0, grad_u_y0, psi_x2, dx)
            dTdt3 = T2 @ grad_u_at_psi3
            
            # prepare fourth
            A=mul_t_imk_m_mj(gT2,grad_u_at_psi3)
            B=mul_tm(gT2,grad_u_at_psi3)
            C=mul_mt(T2,hessian_u_at_psi3)
            dgTdt3=add_tt(C,add_tt(A,B))

            # dgTdt3=add_tt(dgTdt3,dgTdtdt)

            gT3 = add_tt(grad.gt[i], mul_ts(dgTdt3, -1.0*dt))
            psi_x3 = psi[i] + 1.0 * dt * u3
            T3 = T[i] - 1.0 * dt * dTdt3  # advance 1.0

            E3=mul_tm(mul_t_imk_m_mj(gT2,grad_u_at_psi3),grad_u_at_psi3)
            # dgTdtdt = mul_ts(dgTdtdt, -1.0 * dt)
            # # dgTdt3=add_tt(dgTdt3,dgTdtdt)

            # fourth
            u4, grad_u_at_psi4, hessian_u_at_psi4 = grid_intp.interp_u_MAC_grad_hessian_from_grad(u_x0, u_y0, grad_u_x0, grad_u_y0, psi_x3, dx)
            dTdt4 = T3 @ grad_u_at_psi4

            A=mul_t_imk_m_mj(gT3,grad_u_at_psi4)
            B=mul_tm(gT3,grad_u_at_psi4)
            C=mul_mt(T3,hessian_u_at_psi4)
            dgTdt4=add_tt(C,add_tt(A,B))

            # dgTdt4=add_tt(dgTdt4,dgTdtdt)

            E4=mul_tm(mul_t_imk_m_mj(gT3,grad_u_at_psi4),grad_u_at_psi4)
            # dgTdtdt = mul_ts(dgTdtdt, -1.0 * dt)
            # # dgTdt4=add_tt(dgTdt4,dgTdtdt)
            
            # final advance
            if advect_psi:
                psi[i] = psi[i] + dt * 1. / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            
            # grad_u=(grad_u_at_psi1+grad_u_at_psi2*2+grad_u_at_psi3*2+grad_u_at_psi4)/6.0
            # hessian_u=add_tt(hessian_u_at_psi1,mul_ts(hessian_u_at_psi2, 2))
            # hessian_u=add_tt(hessian_u,mul_ts(hessian_u_at_psi3, 2))
            # hessian_u=add_tt(hessian_u,hessian_u_at_psi4)
            # hessian_u=mul_ts(hessian_u,1. / 6)
            # old_T=T[i]

            T[i] = T[i] - dt * 1. / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)


            grad_T = grad.gt[i]

            # rk4
            dgTdt = add_tt(dgTdt1,mul_ts(dgTdt2, 2))
            dgTdt = add_tt(dgTdt,mul_ts(dgTdt3, 2))
            dgTdt = add_tt(dgTdt,dgTdt4)
            dgTdt = mul_ts(dgTdt, - dt * 1. / 6)
            grad.gt[i] = add_tt(grad.gt[i], dgTdt)

            # add E
            if ti.static(use_grad_T_add_E):
                Edt = add_tt(E1,mul_ts(E2, 2))
                Edt = add_tt(Edt,mul_ts(E3, 2))
                Edt = add_tt(Edt,E4)
                Edt = mul_ts(Edt, + dt * dt * 1. / 12)
                grad.gt[i] = add_tt(grad.gt[i], Edt)

            # rk4 for grad_u and hessian_u, less accuracy
            # A=mul_t_imk_m_mj(grad_T,grad_u_at_psi1)
            # B=mul_tm(grad_T,grad_u_at_psi1)
            # C=mul_mt(old_T,hessian_u_at_psi1)
            # dgT=add_tt(C,add_tt(A,B))
            # dgT=mul_ts(dgT, - dt)
            # grad.gt[i] = add_tt(grad_T,dgT)


# u_x0, u_y0 are the initial time quantities
# u_x1, u_y1 are the current time quantities (to be modified)
@ti.kernel
def advect_u(u_x0: ti.template(), u_y0: ti.template(),
             u_x1: ti.template(), u_y1: ti.template(),
             T_x: ti.template(), T_y: ti.template(),
             psi_x: ti.template(), psi_y: ti.template(), dx: float):
    # horizontal velocity
    for i, j in u_x1:
        u_at_psi, _ = grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x[i, j], dx)
        u_x1[i, j] = T_x[i, j].dot(u_at_psi)
    # vertical velocity
    for i, j in u_y1:
        u_at_psi, _ = grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_y[i, j], dx)
        u_y1[i, j] = T_y[i, j].dot(u_at_psi)

@ti.kernel
def update_particles_grad_m(grad_m: ti.template(), grad_m0: ti.template(), T: ti.template()):
    for i in grad_m:
        grad_m[i] = T[i].transpose() @ (grad_m0[i] @ T[i])

@ti.kernel
def update_particles_grad_m_full(grad_m: ti.template(), grad_m0: ti.template(), T: ti.template(), m0: ti.template(), grad: ti.template()):
    if ti.static(use_grad_T):
        for i in grad_m:
            grad_m[i] = T[i].transpose() @ (grad_m0[i] @ T[i]) + mul_tv(transpose_t(grad.gt[i]),m0[i])
    else:
        for i in grad_m:
            grad_m[i] = T[i].transpose() @ (grad_m0[i] @ T[i])
        
@ti.kernel
def update_T(T_ac: ti.template(),T_ab: ti.template(),T_bc: ti.template(),):
    for i in T_ac:
        T_ac[i]=T_ab[i]@T_bc[i]

@ti.kernel
def update_particles_imp(m: ti.template(), m0: ti.template(),
                         T: ti.template()):
    for i in m:
        m[i] = T[i].transpose() @ m0[i]

@ti.kernel
def backup_particles_pos(particles_pos: ti.template(), particles_pos_backup: ti.template()):
    for i in particles_pos:
        particles_pos_backup[i] = particles_pos[i]

min_weight_x = ti.field(float, shape=())
max_weight_x = ti.field(float, shape=())
min_weight_y = ti.field(float, shape=())
max_weight_y = ti.field(float, shape=())

@ti.kernel
def P2G(m: ti.template(), x: ti.template(), u_x: ti.template(), u_y: ti.template(),
        psi: ti.template(), psi_x_grid: ti.template(), psi_y_grid: ti.template(),
        p2g_weight_x: ti.template(), p2g_weight_y: ti.template()):
    u_x.fill(0.0)
    u_y.fill(0.0)
    # imp_x.fill(0.0)
    # imp_y.fill(0.0)
    psi_x_grid.fill(0.0)
    psi_y_grid.fill(0.0)
    p2g_weight_x.fill(0.0)
    p2g_weight_y.fill(0.0)

    for i in m:
        # if particles_active[i] == 1:
            # horizontal impulse
            pos = x[i] / dx
            # base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0)) + ti.Vector.unit(dim, 0)
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1))
            for offset in ti.static(ti.grouped(ti.ndrange(*((grid_intp.shape_min, grid_intp.shape_max),) * dim))):
                face_id = base_face_id + offset
                if 0 <= face_id[0] <= res_x and 0 <= face_id[1] < res_y:
                    weight = grid_intp.shape_N(pos[0] - face_id[0]) * grid_intp.shape_N(pos[1] - face_id[1] - 0.5)
                    dpos = ti.Vector([face_id[0] - pos[0], face_id[1] + 0.5 - pos[1]]) * dx
                    p2g_weight_x[face_id] += weight
                    delta = particle_grad_m[i][0,:].dot(dpos)
                    # print(m[i][0], weight, delta)
                    if use_APIC:
                        u_x[face_id] += (m[i][0] + delta) * weight
                    else:
                        u_x[face_id] += (m[i][0]) * weight

                    psi_x_grid[face_id] += psi[i] * weight

            # vertical impulse
            # base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1)) + ti.Vector.unit(dim, 1)
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0))
            for offset in ti.static(ti.grouped(ti.ndrange(*((grid_intp.shape_min, grid_intp.shape_max),) * dim))):
                face_id = base_face_id + offset
                if 0 <= face_id[0] < res_x and 0 <= face_id[1] <= res_y:
                    weight = grid_intp.shape_N(pos[0] - face_id[0] - 0.5) * grid_intp.shape_N(pos[1] - face_id[1])
                    dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] - pos[1]]) * dx
                    p2g_weight_y[face_id] += weight
                    delta = particle_grad_m[i][1,:].dot(dpos)
                    if use_APIC:
                        u_y[face_id] += (m[i][1] + delta) * weight
                    else:
                        u_y[face_id] += (m[i][1]) * weight

                    psi_y_grid[face_id] += psi[i] * weight

    for I in ti.grouped(p2g_weight_x):
        if p2g_weight_x[I] > 0:
            scale = 1. / p2g_weight_x[I]
            u_x[I] *= scale
            psi_x_grid[I] *= scale
            # imp_x[I] = u_x[I]

    for I in ti.grouped(p2g_weight_y):
        if p2g_weight_y[I] > 0:
            scale = 1. / p2g_weight_y[I]
            u_y[I] *= scale
            psi_y_grid[I] *= scale
            # imp_y[I] = u_y[I]

# main function
def main(from_frame=0):
    from_frame = max(0, from_frame)
    # create some folders
    logsdir = os.path.join('logs', exp_name)
    os.makedirs(logsdir, exist_ok=True)
    if from_frame <= 0:
        remove_everything_in(logsdir)

    vortdir = 'vorticity'
    vortdir = os.path.join(logsdir, vortdir)
    os.makedirs(vortdir, exist_ok=True)
    smokedir = 'smoke'
    smokedir = os.path.join(logsdir, smokedir)
    os.makedirs(smokedir, exist_ok=True)
    ckptdir = 'ckpts'
    ckptdir = os.path.join(logsdir, ckptdir)
    os.makedirs(ckptdir, exist_ok=True)
    particles_dir = 'particles'
    particles_dir = os.path.join(logsdir, particles_dir)
    os.makedirs(particles_dir, exist_ok=True)

    shutil.copyfile('./hyperparameters.py', f'{logsdir}/hyperparameters.py')

    # initial condition
    if from_frame <= 0:
        leapfrog_vel_func(grid_u, grid_X)  # set init_m
        split_central_vector(grid_u, mac_grid_u.data[0], mac_grid_u.data[1])
        solver.Poisson(mac_grid_u.data[0], mac_grid_u.data[1])
        # initialize smoke
        stripe_func(smoke, grid_X, 0.25, 0.48)
    else:
        mac_grid_u.data[0].from_numpy(np.load(os.path.join(ckptdir, "vel_x_numpy_" + str(from_frame) + ".npy")))
        mac_grid_u.data[1].from_numpy(np.load(os.path.join(ckptdir, "vel_y_numpy_" + str(from_frame) + ".npy")))
        smoke.from_numpy(np.load(os.path.join(ckptdir, "smoke_numpy_" + str(from_frame) + ".npy")))

    # active_init_particles(particles_active, initial_particle_num)
    init_particles_pos_uniform(particle_x, grid_X, res[0], particles_per_cell, dx,
                               particles_per_cell_axis, dist_between_neighbor)
    init_particles_imp_grad_m(particle_m_b, particle_x, mac_grid_u.data[0], mac_grid_u.data[1],
                              particle_grad_m_b, dx)
    # reset_T_to_identity(T_x_grad_m, T_y_grad_m)
    particle_T_bc.fill(ti.Matrix.diag(dim,1))
    backup_particles_pos(particle_x, particle_x_tmp)
    init_particles_imp(particle_m, particle_m_a, particle_x, mac_grid_u.data[0], mac_grid_u.data[1], dx)
    current_particle_num[0] = initial_particle_num

    # for visualization
    get_central_vector(mac_grid_u.data[0], mac_grid_u.data[1], grid_u)
    curl(grid_u, grid_w, dx)
    w_numpy = grid_w.to_numpy()
    w_max = max(np.abs(w_numpy.max()), np.abs(w_numpy.min()))
    w_min = -1 * w_max
    write_field(w_numpy, vortdir, from_frame, particle_x.to_numpy() / dx, vmin=w_min,
                vmax=w_max,
                plot_particles=plot_particles, dpi=dpi_vor)
    # write_particles(w_numpy, particles_dir, from_frame, particle_x.to_numpy() / dx, vmin=w_min, vmax=w_max)
    write_image(smoke.to_numpy(), smokedir, from_frame)

    if save_ckpt:
        np.save(os.path.join(ckptdir, "vel_x_numpy_" + str(from_frame)), mac_grid_u.data[0].to_numpy())
        np.save(os.path.join(ckptdir, "vel_y_numpy_" + str(from_frame)), mac_grid_u.data[1].to_numpy())
        # np.save(os.path.join(ckptdir, "smoke_numpy_" + str(from_frame)), smoke.to_numpy())

    sub_t = 0.  # the time since last reinit
    frame_idx = from_frame
    last_output_substep = 0
    num_reinits = 0  # number of reinitializations already performed
    i = -1
    ik = 0

    frame_times = np.zeros(total_steps)
    frame_energy = np.zeros(total_frames + 1)
    u_x_np = mac_grid_u.data[0].to_numpy()
    u_y_np = mac_grid_u.data[1].to_numpy()
    energy = np.sum(u_x_np ** 2) / ((res[0] + 1) * res[1]) + np.sum(u_y_np ** 2) / (res[0] * (res[1] + 1))
    frame_energy[frame_idx] = energy
    print(f'energy of frame {frame_idx} is {energy}')

    while True:
        start_time = time.time()
        i += 1
        j = i % reinit_every
        # k = i % reinit_every_grad_m
        i_next = i + 1
        j_next = i_next % reinit_every
        print("[Simulate] Running step: ", i, " / substep: ", j)

        # determine dt
        calc_max_speed()  # saved to max_speed[None]
        curr_dt = CFL * dx / max_speed[None]

        if save_frame_each_step:
            output_frame = True
            frame_idx += 1
        else:
            if sub_t + curr_dt >= visualize_dt:  # if over
                curr_dt = visualize_dt - sub_t
                sub_t = 0.  # empty sub_t
                frame_idx += 1
                print(f'Visualized frame {frame_idx}')
                output_frame = True
            else:
                sub_t += curr_dt
                print(f'Visualize time {sub_t}/{visualize_dt}')
                output_frame = False
        # dts[j] = curr_dt
        # dts[0] = curr_dt
        # done dt

        # reinitialize flow map if j == 0:
        if j == 0:
            print("[Simulate] Reinitializing the flow map for the: ", num_reinits, " time!")

            if use_reseed_particles:
                # reseed_particles()
                pass
            else:
                if reinit_particle_pos or i == 0:
                    init_particles_pos_uniform(particle_x, grid_X, res[0], particles_per_cell, dx,
                                               particles_per_cell_axis, dist_between_neighbor)

            ik = i

            backup_particles_pos(particle_x, particle_x_tmp)
            init_particles_imp(particle_m, particle_m_a, particle_x, mac_grid_u.data[0], mac_grid_u.data[1], dx)
            reset_to_identity(particle_psi, particle_T_ac)
            particle_T_ab.fill(ti.Matrix.diag(dim,1))
            get_central_vector(mac_grid_u.data[0], mac_grid_u.data[1], grid_u)
            
            # increment
            num_reinits += 1

            print(f'reinit long-distance mapping at step {i}')

        k = (i - ik) % reinit_every_grad_m
        if k == 0:
            # pfm eq19: u -> grad_m
            init_particles_imp_grad_m(particle_m_b, particle_x, mac_grid_u.data[0], mac_grid_u.data[1],particle_grad_m_b, dx)

            # reinit gradT
            particle_grad.fill(0)
            
            # T_bc=I
            particle_T_bc.fill(ti.Matrix.diag(dim,1))

            # T_ab=T_ab*bc
            copy_to(particle_T_ac, particle_T_ab)

            print(f'reinit short-distance mapping at step {i}')

        # start midpoint
        # reset_to_identity(psi, T_x, T_y)
        # RK4(psi, T_x, T_y, u_x, u_y, 0.5 * curr_dt)
        if use_midpoint_vel:
            reset_to_identity_grid()
            RK4_grid(mac_grid_psi.data[0], mac_grid_T.data[0], mac_grid_u.data[0], mac_grid_u.data[1], 0.5 * curr_dt)
            RK4_grid(mac_grid_psi.data[1], mac_grid_T.data[1], mac_grid_u.data[0], mac_grid_u.data[1], 0.5 * curr_dt)
            copy_to(mac_grid_u.data[0], mac_grid_u_tmp.data[0])
            copy_to(mac_grid_u.data[1], mac_grid_u_tmp.data[1])
            advect_u(mac_grid_u_tmp.data[0], mac_grid_u_tmp.data[1], mac_grid_u.data[0], mac_grid_u.data[1], mac_grid_T.data[0], mac_grid_T.data[1], mac_grid_psi.data[0], mac_grid_psi.data[1], dx)
            solver.Poisson(mac_grid_u.data[0], mac_grid_u.data[1])
        # done midpoint

        # evolve grad m
        # RK4 for T_bc and x
        # RK4_T_forward(particle_x, particle_T_bc, mac_grid_u.data[0], mac_grid_u.data[1], curr_dt,1)
        update_grid_grad_u(mac_grid_grad_u.data[0],mac_grid_grad_u.data[1],mac_grid_u.data[0], mac_grid_u.data[1], dx)
        RK4_T_grad_forward(particle_x, particle_T_bc, particle_grad, mac_grid_u.data[0], mac_grid_u.data[1],mac_grid_grad_u.data[0], mac_grid_grad_u.data[1], curr_dt,1)
        
        # P2G_T(particle_T_bc, particle_x, mac_grid_tmp_T.data[0], mac_grid_tmp_T.data[1], mac_grid_p2g_weight.data[0], mac_grid_p2g_weight.data[1])
        # G2P_grad_T(particle_grad, particle_x, mac_grid_tmp_T.data[0], mac_grid_tmp_T.data[1])
        
        # grad m= Tgradm0T
        # update_particles_grad_m(particle_grad_m, particle_grad_m_b, particle_T_bc)
        update_particles_grad_m_full(particle_grad_m, particle_grad_m_b, particle_T_bc, particle_m_b, particle_grad)

        # T_ac=T_ab@T_bc
        update_T(particle_T_ac, particle_T_ab, particle_T_bc)
        # m=T^T@m0
        update_particles_imp(particle_m, particle_m_a, particle_T_ac)
        # calc_max_imp_particles(particles_imp)  # saved to max_speed[None]
        # print(f'1.4 max imp {i}: {max_speed[None]}')

        P2G(particle_m, particle_x, mac_grid_u.data[0], mac_grid_u.data[1], particle_psi, mac_grid_psi.data[0], mac_grid_psi.data[1], mac_grid_p2g_weight.data[0], mac_grid_p2g_weight.data[1])
        solver.Poisson(mac_grid_u.data[0], mac_grid_u.data[1])
        # advect_smoke(init_smoke, smoke, psi_x_grid, psi_y_grid, dx)

        end_time = time.time()
        frame_time = end_time - start_time
        print(f'frame execution time: {frame_time:.6f} seconds')

        if use_total_steps:
            frame_times[i] = frame_time

        print("[Simulate] Done with step: ", i, " / substep: ", j, "\n", flush=True)

        if output_frame:
            # for visualization
            get_central_vector(mac_grid_u.data[0], mac_grid_u.data[1], grid_u)
            u_x_np = mac_grid_u.data[0].to_numpy()
            u_y_np = mac_grid_u.data[1].to_numpy()
            energy = np.sum(u_x_np ** 2) / ((res[0] + 1) * res[1]) + np.sum(u_y_np ** 2) / (res[0] * (res[1] + 1))
            frame_energy[frame_idx] = energy
            energy_dir = 'energy'
            energy_dir = os.path.join(logsdir, energy_dir)
            os.makedirs(f'{energy_dir}', exist_ok=True)
            np.save(f'{energy_dir}/energy.npy', frame_energy)
            print(f'energy of frame {frame_idx} is {energy}')
            # write_image(levels_display[..., np.newaxis], levelsdir, frame_idx)
            curl(grid_u, grid_w, dx)
            w_numpy = grid_w.to_numpy()
            write_field(w_numpy, vortdir, frame_idx, particle_x.to_numpy() / dx, vmin=w_min, vmax=w_max,
                        plot_particles=plot_particles, dpi=dpi_vor)
            # write_particles(w_numpy, particles_dir, frame_idx, particles_pos.to_numpy() / dx, vmin=w_min, vmax=w_max)
            # write_image(smoke.to_numpy(), smokedir, frame_idx)

            # write_particle_vtk(particles_pos,\
            #     {'num':current_particle_num[0],'m':particles_imp, 'm0':particles_init_imp, \
            #     'Tx':T_x, 'Ty':T_y, \
            #     'T_x_grad_m':T_x_grad_m, 'T_y_grad_m':T_y_grad_m, \
            #     'gmx':C_x, 'gmy':C_y},\
            #     os.path.join(particles_dir, 'pts.{:04d}'.format(frame_idx)))

            if frame_idx % ckpt_every == 0 and save_ckpt:
                np.save(os.path.join(ckptdir, "vel_x_numpy_" + str(frame_idx)), mac_grid_u.data[0].to_numpy())
                np.save(os.path.join(ckptdir, "vel_y_numpy_" + str(frame_idx)), mac_grid_u.data[1].to_numpy())
                # np.save(os.path.join(ckptdir, "smoke_numpy_" + str(frame_idx)), smoke.to_numpy())

            print("\n[Simulate] Finished frame: ", frame_idx, " in ", i - last_output_substep, "substeps \n\n")
            last_output_substep = i

            # if reached desired number of frames
            if frame_idx >= total_frames:
                # energy_dir = 'energy'
                # energy_dir = os.path.join(logsdir, energy_dir)
                # os.makedirs(f'{energy_dir}', exist_ok=True)
                # np.save(f'{energy_dir}/energy.npy', frame_energy)
                break

        if use_total_steps and i >= total_steps - 1:
            frame_time_dir = 'frame_time'
            frame_time_dir = os.path.join(logsdir, frame_time_dir)
            os.makedirs(f'{frame_time_dir}', exist_ok=True)
            np.save(f'{frame_time_dir}/frame_times.npy', frame_times)
            break


if __name__ == '__main__':
    print("[Main] Begin")
    main(from_frame=from_frame)
    print("[Main] Complete")
