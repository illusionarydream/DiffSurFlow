#
from hyperparameters import *
from taichi_utils import *
from mgpcg import *
from io_utils import *
from loss_func import *
import torch
import sys
import shutil
import time

import init_func

# from pfm_particle import PfmParticle
# from pfm_grid import PfmGrid
from pfm_dynamics import PfmDynamics

from intp import GridInterpolator
from tensor import *
from mac_field import MacField
from write_vtk import write_particle_vtk, write_grid_vtk

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

res = [res_x, res_y]
# mac_res=[[res_x+1,res_y],[res_x,res_y+1]]
# dx = 1. / res[1]

# ti.init(arch=ti.cuda, device_memory_GB=4.0, debug=False)
ti.init(arch=ti.gpu, debug=False)


pfm_dyn = PfmDynamics(dim, res, total_steps_shape)
loss_func = LossFunc()


def init_scene():
    # * Initialize the grid phase
    if from_frame <= 0:
        # set init_m
        init_func.leapfrog_vel_func(pfm_dyn.grid_u, pfm_dyn.pfm_grid.ctr_X)
        split_central_vector(pfm_dyn.grid_u, pfm_dyn.pfm_grid.mac_u.data[0], pfm_dyn.pfm_grid.mac_u.data[1])
        pfm_dyn.solver.Poisson(pfm_dyn.pfm_grid.mac_u.data[0], pfm_dyn.pfm_grid.mac_u.data[1])
        copy_to(pfm_dyn.pfm_grid.mac_u.data[0], pfm_dyn.pfm_grid.mac_umidprime.data[0])
        copy_to(pfm_dyn.pfm_grid.mac_u.data[1], pfm_dyn.pfm_grid.mac_umidprime.data[1])
        # initialize smoke
        init_func.stripe_func(pfm_dyn.smoke, pfm_dyn.pfm_grid.ctr_X, 0.25, 0.48)
    else:
        pfm_dyn.pfm_grid.mac_u.data[0].from_numpy(
            np.load(os.path.join(ckptdir, "vel_x_numpy_" + str(from_frame) + ".npy"))
        )
        pfm_dyn.pfm_grid.mac_u.data[1].from_numpy(
            np.load(os.path.join(ckptdir, "vel_y_numpy_" + str(from_frame) + ".npy"))
        )
        pfm_dyn.smoke.from_numpy(np.load(os.path.join(ckptdir, "smoke_numpy_" + str(from_frame) + ".npy")))

    # * Initialize particles phase
    # init x
    pfm_dyn.init_particles_pos_uniform(
        pfm_dyn.pfm_particle.x,
        pfm_dyn.pfm_grid.ctr_X,
        res[0],
        particles_per_cell,
        pfm_dyn.dx,
        particles_per_cell_axis,
        pfm_dyn.dist_between_neighbor,
        0,
    )
    copy_from_with_time(pfm_dyn.pfm_particle.x, pfm_dyn.pfm_particle.x0, 0)
    # init T_ab, T_bc, T_bc0
    fill_with_time2D(pfm_dyn.pfm_particle.T_ab, ti.Matrix.diag(dim, 1), 0)
    fill_with_time2D(pfm_dyn.pfm_particle.T_bc, ti.Matrix.diag(dim, 1), 0)
    pfm_dyn.pfm_particle.T_bc0.fill(ti.Matrix.diag(dim, 1))
    # init grad_m_b
    pfm_dyn.init_particles_imp_grad_m_at_long_reinit(
        pfm_dyn.pfm_particle.x0,
        pfm_dyn.pfm_grid.mac_u.data[0],
        pfm_dyn.pfm_grid.mac_u.data[1],
        pfm_dyn.pfm_particle.grad_m_b,
        pfm_dyn.dx,
        0,
        -1,
    )
    # init m_a
    pfm_dyn.init_particles_imp(
        pfm_dyn.pfm_particle.m_a,
        pfm_dyn.pfm_particle.x0,
        pfm_dyn.pfm_grid.mac_u.data[0],
        pfm_dyn.pfm_grid.mac_u.data[1],
        pfm_dyn.dx,
        -1,
    )


def output(frame_idx, energy_dir, vortdir, ckptdir, w_min, w_max, frame_energy, i: int):
    # for visualization
    # output the energy of the frame
    get_central_vector(pfm_dyn.pfm_grid.mac_umidprime.data[0], pfm_dyn.pfm_grid.mac_umidprime.data[1], pfm_dyn.grid_u)
    u_x_np = pfm_dyn.pfm_grid.mac_umidprime.data[0].to_numpy()
    u_y_np = pfm_dyn.pfm_grid.mac_umidprime.data[1].to_numpy()
    energy = np.sum(u_x_np**2) / ((res[0] + 1) * pfm_dyn.res[1]) + np.sum(u_y_np**2) / (
        pfm_dyn.res[0] * (pfm_dyn.res[1] + 1)
    )
    frame_energy[frame_idx] = energy
    np.save(f"{energy_dir}/energy.npy", frame_energy)
    print(f"energy of frame {frame_idx} is {energy}")

    # output the vorticity field
    curl(pfm_dyn.grid_u, pfm_dyn.grid_w, pfm_dyn.dx)
    w_numpy = pfm_dyn.grid_w.to_numpy()
    x_numpy = pfm_dyn.pfm_particle.x.to_numpy()

    write_field(
        w_numpy,
        vortdir,
        frame_idx,
        x_numpy[i] / pfm_dyn.dx,
        vmin=w_min,
        vmax=w_max,
        plot_particles=plot_particles,
        dpi=dpi_vor,
    )

    write_particle_vtk(
        x_numpy[i],
        {"num": pfm_dyn.pfm_particle.num, "m": pfm_dyn.pfm_particle.m},
        ckptdir + "/pfm_particle." + str(frame_idx),
    )

    write_grid_vtk(
        pfm_dyn.pfm_grid.res,
        pfm_dyn.pfm_grid.dx,
        {"u": pfm_dyn.grid_u, "vort": pfm_dyn.grid_w},
        ckptdir + "/cell_" + str(frame_idx),
    )

    if frame_idx % ckpt_every == 0 and save_ckpt:
        np.save(
            os.path.join(ckptdir, "vel_x_numpy_" + str(frame_idx)), pfm_dyn.pfm_grid.mac_umidprime.data[0].to_numpy()
        )
        np.save(
            os.path.join(ckptdir, "vel_y_numpy_" + str(frame_idx)), pfm_dyn.pfm_grid.mac_umidprime.data[1].to_numpy()
        )
        # np.save(os.path.join(ckptdir, "smoke_numpy_" + str(frame_idx)), smoke.to_numpy())


@ti.ad.grad_replaced
def one_step(i: int, iL: int, iS: int, reinit_long_flag: bool, reinit_short_flag: bool):
    """
    One step of the complete simulation.

    Parameters:
    i (int): The current global step number.
    """
    # * P2G: Particle to Grid
    pfm_dyn.particle_to_grid(i, iL, iS)

    # * Determine dt by CFL condition
    pfm_dyn.calc_max_speed()
    curr_dt = CFL * pfm_dyn.dx / pfm_dyn.max_speed[None]

    # * Reinitialize long&short flow map
    # reinitialize long flow map if j == 0:
    if reinit_long_flag:
        print("[Simulate] Reinitializing the flow map")
        pfm_dyn.reinit_long_map(i, iL, iS)
        print(f"reinit long-distance mapping at step {i}")
    # reinitialize short flow map
    elif reinit_short_flag:
        pfm_dyn.reinit_short_map(i, iS)
        print(f"reinit short-distance mapping at step {i}")

    # * Main simulation step: Advection => P2G => Poisson => G2P(Reinitialization).
    pfm_dyn.advection(curr_dt, i, reinit_long_flag, reinit_short_flag)
    # advect_smoke(init_smoke, smoke, psi_x_grid, psi_y_grid, dx)


@ti.ad.grad_for(one_step)
def one_step_grad(i: int, iL: int, iS: int, reinit_long_flag: bool, reinit_short_flag: bool):
    print("[Backprop] Running step: ", i, flush=True)
    start_time = time.time()

    # Recover the numerical value of the temporary variables
    pfm_dyn.particle_to_grid(i, iL, iS)
    pfm_dyn.calc_max_speed()
    curr_dt = CFL * pfm_dyn.dx / pfm_dyn.max_speed[None]
    if reinit_long_flag:
        pfm_dyn.reinit_long_map(i, iL, iS)
    elif reinit_short_flag:
        pfm_dyn.reinit_short_map(i, iS)
    pfm_dyn.advection(curr_dt, i, reinit_long_flag, reinit_short_flag)
    print("[Backprop] Recovered the numerical value of the temporary variables")

    # Backpropagate the loss
    pfm_dyn.advection_grad(curr_dt, i, reinit_long_flag, reinit_short_flag)
    if reinit_short_flag:
        pfm_dyn.reinit_short_map_grad(i, iS)
    if reinit_long_flag:
        pfm_dyn.reinit_long_map_grad(i, iL, iS)
    pfm_dyn.particle_to_grid_grad(i, iL, iS)
    print("[Backprop] Backpropagated the loss")

    end_time = time.time()
    step_time = end_time - start_time
    print(f"[Timing] Step gradient computation time: {step_time:.6f} seconds")

    print("[Backprop] Done with step: ", i, flush=True)


def forward(frame_idx, energy_dir, vortdir, ckptdir, w_min, w_max, frame_energy):
    iL, iS = 0, 0  # long map reinit cumulated steps, short map reinit cumulated steps
    for i in range(total_steps):

        # * Run one step of the simulation
        j = i % reinit_every
        reinit_long_flag = (i + 1) % reinit_every == 0
        reinit_short_flag = (j + 1) % reinit_every_grad_m == 0
        print("[Simulate] Running step: ", i, " / substep: ", j)

        start_time = time.time()
        one_step(i, iL, iS, reinit_long_flag, reinit_short_flag)
        end_time = time.time()
        step_time = end_time - start_time
        print(f"[Timing] Step execution time: {step_time:.6f} seconds")

        print("[Simulate] Done with step: ", i, " / substep: ", j, "\n", flush=True)

        # * Advance the index
        # iL <- new iL, iS <- new iS
        if reinit_long_flag:
            iL += 1
            iS += 1
        if reinit_short_flag:
            iS += 1

        # * Visualization
        if i >= from_frame and frame_idx < total_frames and i % output_every == 0:
            frame_idx += 1
            output(frame_idx, energy_dir, vortdir, ckptdir, w_min, w_max, frame_energy, i)
            print("[Visualize] Output frame: ", frame_idx, "\n", flush=True)

    # * compute loss
    loss_func.reset()
    loss_func.compute(pfm_dyn.pfm_grid.mac_umidprime.data[0], pfm_dyn.pfm_grid.mac_umidprime.data[1])
    print(f"[Loss] get the total loss: {loss_func.loss[None]}")


# main function
def main(from_frame=0):
    from_frame = max(0, from_frame)

    # create some folders
    logsdir = os.path.join("logs", exp_name)
    os.makedirs(logsdir, exist_ok=True)
    if from_frame <= 0:
        remove_everything_in(logsdir)

    vortdir = "vorticity"
    vortdir = os.path.join(logsdir, vortdir)
    os.makedirs(vortdir, exist_ok=True)
    smokedir = "smoke"
    smokedir = os.path.join(logsdir, smokedir)
    os.makedirs(smokedir, exist_ok=True)
    ckptdir = "ckpts"
    ckptdir = os.path.join(logsdir, ckptdir)
    os.makedirs(ckptdir, exist_ok=True)
    particles_dir = "particles"
    particles_dir = os.path.join(logsdir, particles_dir)
    os.makedirs(particles_dir, exist_ok=True)
    energy_dir = "energy"
    energy_dir = os.path.join(logsdir, energy_dir)
    os.makedirs(f"{energy_dir}", exist_ok=True)

    shutil.copyfile("./hyperparameters.py", f"{logsdir}/hyperparameters.py")

    # * ============================================================================== *

    init_scene()

    frame_idx = from_frame

    curl(pfm_dyn.grid_u, pfm_dyn.grid_w, pfm_dyn.dx)
    w_numpy = pfm_dyn.grid_w.to_numpy()
    w_max = max(np.abs(w_numpy.max()), np.abs(w_numpy.min()))
    w_min = -1 * w_max

    frame_energy = np.zeros(total_frames + 1)
    output(frame_idx, energy_dir, vortdir, ckptdir, w_min, w_max, frame_energy, 0)

    # * FORWARD SIMULATION
    with ti.ad.Tape(loss=loss_func.loss, validation=False):
        forward(frame_idx, energy_dir, vortdir, ckptdir, w_min, w_max, frame_energy)

    # simply print out the gradient
    for i in range(100):
        print(f"particle m grad: {pfm_dyn.pfm_particle.m.grad[i]}")


if __name__ == "__main__":
    print("[Main] Begin")
    main(from_frame=from_frame)
    print("[Main] Complete")
