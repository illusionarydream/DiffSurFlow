#
from hyperparameters import *
from taichi_utils import *
from mgpcg import *
from io_utils import *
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

#
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

res=[res_x,res_y]
# mac_res=[[res_x+1,res_y],[res_x,res_y+1]]
# dx = 1. / res[1]

ti.init(arch=ti.cuda, device_memory_GB=4.0, debug=False)


# total steps, short reinit total steps, long reinit total steps
total_steps_shape = (total_steps, short_total_steps, long_total_steps)
print('[Steps] Total steps shape:', total_steps_shape)
pfm_dyn=PfmDynamics(dim, res, total_steps_shape)

def init_scene():
    # initial condition
    if from_frame <= 0:
        init_func.leapfrog_vel_func(pfm_dyn.grid_u, pfm_dyn.pfm_grid.X)  # set init_m
        split_central_vector(pfm_dyn.grid_u, pfm_dyn.pfm_grid.mac_u.data[0], pfm_dyn.pfm_grid.mac_u.data[1])
        pfm_dyn.solver.Poisson(pfm_dyn.pfm_grid.mac_u.data[0], pfm_dyn.pfm_grid.mac_u.data[1])
        # initialize smoke
        init_func.stripe_func(pfm_dyn.smoke, pfm_dyn.pfm_grid.X, 0.25, 0.48)
    else:
        pfm_dyn.pfm_grid.mac_u.data[0].from_numpy(np.load(os.path.join(ckptdir, "vel_x_numpy_" + str(from_frame) + ".npy")))
        pfm_dyn.pfm_grid.mac_u.data[1].from_numpy(np.load(os.path.join(ckptdir, "vel_y_numpy_" + str(from_frame) + ".npy")))
        pfm_dyn.smoke.from_numpy(np.load(os.path.join(ckptdir, "smoke_numpy_" + str(from_frame) + ".npy")))

    # active_init_particles(particles_active, initial_particle_num)
    pfm_dyn.init_particles_pos_uniform(pfm_dyn.pfm_particle.x, pfm_dyn.pfm_grid.X, res[0], particles_per_cell, pfm_dyn.dx,
                               particles_per_cell_axis, pfm_dyn.dist_between_neighbor, 0)
    pfm_dyn.init_particles_imp_grad_m(pfm_dyn.pfm_particle.x, pfm_dyn.pfm_grid.mac_u.data[0], pfm_dyn.pfm_grid.mac_u.data[1],
                              pfm_dyn.pfm_particle.grad_m_b, pfm_dyn.dx, 0, 0)
    # reset_T_to_identity(T_x_grad_m, T_y_grad_m)
    fill_with_time2D(pfm_dyn.pfm_particle.T_bc, ti.Matrix.diag(dim,1), 0)
    pfm_dyn.init_particles_imp(pfm_dyn.pfm_particle.m, pfm_dyn.pfm_particle.m_a, pfm_dyn.pfm_particle.x, pfm_dyn.pfm_grid.mac_u.data[0], pfm_dyn.pfm_grid.mac_u.data[1], pfm_dyn.dx, 0, 0)


def output(frame_idx, energy_dir, vortdir, ckptdir, w_min, w_max, frame_energy, i: int):
    # for visualization
    get_central_vector(pfm_dyn.pfm_grid.mac_u.data[0], pfm_dyn.pfm_grid.mac_u.data[1], pfm_dyn.grid_u)
    u_x_np = pfm_dyn.pfm_grid.mac_u.data[0].to_numpy()
    u_y_np = pfm_dyn.pfm_grid.mac_u.data[1].to_numpy()
    energy = np.sum(u_x_np ** 2) / ((res[0] + 1) * pfm_dyn.res[1]) + np.sum(u_y_np ** 2) / (pfm_dyn.res[0] * (pfm_dyn.res[1] + 1))
    frame_energy[frame_idx] = energy
    # energy_dir = 'energy'
    # energy_dir = os.path.join(logsdir, energy_dir)
    # os.makedirs(f'{energy_dir}', exist_ok=True)
    np.save(f'{energy_dir}/energy.npy', frame_energy)
    print(f'energy of frame {frame_idx} is {energy}')
    # write_image(levels_display[..., np.newaxis], levelsdir, frame_idx)
    curl(pfm_dyn.grid_u, pfm_dyn.grid_w, pfm_dyn.dx)
    w_numpy = pfm_dyn.grid_w.to_numpy()
    x_numpy = pfm_dyn.pfm_particle.x.to_numpy()

    write_field(w_numpy, vortdir, frame_idx, x_numpy[i] / pfm_dyn.dx, vmin=w_min, vmax=w_max,
                plot_particles=plot_particles, dpi=dpi_vor)
    
    write_particle_vtk(x_numpy[i],\
        {'num':pfm_dyn.pfm_particle.num,'m':pfm_dyn.pfm_particle.m},\
        ckptdir+'/pfm_particle.'+str(frame_idx))
    
    write_grid_vtk(pfm_dyn.pfm_grid.res, pfm_dyn.pfm_grid.dx, \
        {'u':pfm_dyn.grid_u, 'vort':pfm_dyn.grid_w}, ckptdir+'/cell_'+str(frame_idx))
    

    if frame_idx % ckpt_every == 0 and save_ckpt:
        np.save(os.path.join(ckptdir, "vel_x_numpy_" + str(frame_idx)), pfm_dyn.pfm_grid.mac_u.data[0].to_numpy())
        np.save(os.path.join(ckptdir, "vel_y_numpy_" + str(frame_idx)), pfm_dyn.pfm_grid.mac_u.data[1].to_numpy())
        # np.save(os.path.join(ckptdir, "smoke_numpy_" + str(frame_idx)), smoke.to_numpy())


def one_step(i: int, iL: int, iS: int):
    """
    One step of the complete simulation.

    Parameters:
    i (int): The current global step number.
    """

    j = i % reinit_every # The current substep number (from last long map reinit).
    k = j % reinit_every_grad_m # The current substep number (from last short map reinit).

    # * Determine dt by CFL condition
    pfm_dyn.calc_max_speed(i)
    curr_dt = CFL * pfm_dyn.dx / pfm_dyn.max_speed[None]


    # * Reinitialize long&short flow map
    # reinitialize long flow map if j == 0:
    if j == 0:
        print("[Simulate] Reinitializing the flow map")
        iL += 1
        pfm_dyn.reinit_long_map(i, iL, iS)
        print(f'reinit long-distance mapping at step {i}')
    # reinitialize short flow map
    if k == 0:
        iS += 1
        pfm_dyn.reinit_short_map(i, iL, iS)
        print(f'reinit short-distance mapping at step {i}')


    # * Main simulation step: Advection => P2G => Poisson => G2P(Reinitialization).
    pfm_dyn.advance_velocity(curr_dt, i, iL, iS)
    # advect_smoke(init_smoke, smoke, psi_x_grid, psi_y_grid, dx)

    return iL, iS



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
    energy_dir = 'energy'
    energy_dir = os.path.join(logsdir, energy_dir)
    os.makedirs(f'{energy_dir}', exist_ok=True)

    shutil.copyfile('./hyperparameters.py', f'{logsdir}/hyperparameters.py')

    # ==============================================================================

    init_scene()
    
    frame_idx = from_frame

    curl(pfm_dyn.grid_u, pfm_dyn.grid_w, pfm_dyn.dx)
    w_numpy = pfm_dyn.grid_w.to_numpy()
    w_max = max(np.abs(w_numpy.max()), np.abs(w_numpy.min()))
    w_min = -1 * w_max

    frame_energy = np.zeros(total_frames + 1)
    output(frame_idx, energy_dir, vortdir, ckptdir, w_min, w_max, frame_energy, 0)


    iL, iS = -1, -1 # long map reinit cumulated steps, short map reinit cumulated steps
    for i in range(total_steps):

        # * Run one step of the simulation
        j = i % reinit_every
        print("[Simulate] Running step: ", i, " / substep: ", j)

        start_time = time.time()
        iL, iS = one_step(i, iL, iS)
        end_time = time.time()
        step_time = end_time - start_time
        print(f'Step execution time: {step_time:.6f} seconds')

        print("[Simulate] Done with step: ", i, " / substep: ", j, "\n", flush=True)

        # * Visualization
        if i >= from_frame and frame_idx < total_frames and i % 10 == 0:
            frame_idx += 1
            output(frame_idx, energy_dir, vortdir, ckptdir, w_min, w_max, frame_energy, i)
            print("[Visualize] Output frame: ", frame_idx, "\n", flush=True)


if __name__ == '__main__':
    print("[Main] Begin")
    main(from_frame=from_frame)
    print("[Main] Complete")
