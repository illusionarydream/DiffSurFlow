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

pfm_dyn=PfmDynamics(dim,res)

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
                               particles_per_cell_axis, pfm_dyn.dist_between_neighbor)
    pfm_dyn.init_particles_imp_grad_m(pfm_dyn.pfm_particle.m_b, pfm_dyn.pfm_particle.x, pfm_dyn.pfm_grid.mac_u.data[0], pfm_dyn.pfm_grid.mac_u.data[1],
                              pfm_dyn.pfm_particle.grad_m_b, pfm_dyn.dx)
    # reset_T_to_identity(T_x_grad_m, T_y_grad_m)
    pfm_dyn.pfm_particle.T_bc.fill(ti.Matrix.diag(dim,1))
    pfm_dyn.backup_particles_pos(pfm_dyn.pfm_particle.x, pfm_dyn.pfm_particle.x_tmp)
    pfm_dyn.init_particles_imp(pfm_dyn.pfm_particle.m, pfm_dyn.pfm_particle.m_a, pfm_dyn.pfm_particle.x, pfm_dyn.pfm_grid.mac_u.data[0], pfm_dyn.pfm_grid.mac_u.data[1], pfm_dyn.dx)


def output(frame_idx,energy_dir,vortdir,ckptdir,w_min,w_max,frame_energy):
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
    
    write_field(w_numpy, vortdir, frame_idx, pfm_dyn.pfm_particle.x.to_numpy() / pfm_dyn.dx, vmin=w_min, vmax=w_max,
                plot_particles=plot_particles, dpi=dpi_vor)
    
    write_particle_vtk(pfm_dyn.pfm_particle.x,\
        {'num':pfm_dyn.pfm_particle.num,'m':pfm_dyn.pfm_particle.m},\
        ckptdir+'/pfm_particle.'+str(frame_idx))
    
    write_grid_vtk(pfm_dyn.pfm_grid.res, pfm_dyn.pfm_grid.dx, \
        {'u':pfm_dyn.grid_u, 'vort':pfm_dyn.grid_w}, ckptdir+'/cell_'+str(frame_idx))
    

    # if frame_idx % ckpt_every == 0 and save_ckpt:
    #     np.save(os.path.join(ckptdir, "vel_x_numpy_" + str(frame_idx)), pfm_dyn.pfm_grid.mac_u.data[0].to_numpy())
    #     np.save(os.path.join(ckptdir, "vel_y_numpy_" + str(frame_idx)), pfm_dyn.pfm_grid.mac_u.data[1].to_numpy())
    #     # np.save(os.path.join(ckptdir, "smoke_numpy_" + str(frame_idx)), smoke.to_numpy())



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

    init_scene()
    
    sub_t = 0.  # the time since last reinit
    frame_idx = from_frame
    last_output_substep = 0
    num_reinits = 0  # number of reinitializations already performed
    i = 0 # total step
    ik = 0 # last long map reinit step

    frame_times = np.zeros(total_steps)
    curl(pfm_dyn.grid_u, pfm_dyn.grid_w, pfm_dyn.dx)
    w_numpy = pfm_dyn.grid_w.to_numpy()
    w_max = max(np.abs(w_numpy.max()), np.abs(w_numpy.min()))
    w_min = -1 * w_max

    frame_energy = np.zeros(total_frames + 1)
    output(frame_idx,energy_dir,vortdir,ckptdir,w_min,w_max,frame_energy)

    while True:

        start_time = time.time()
        
        j = i % reinit_every
        # k = i % reinit_every_grad_m
        # i_next = i + 1
        # j_next = i_next % reinit_every
        print("[Simulate] Running step: ", i, " / substep: ", j)

        # * Determine dt by CFL condition
        pfm_dyn.calc_max_speed()  # saved to max_speed[None]
        curr_dt = CFL * pfm_dyn.dx / pfm_dyn.max_speed[None]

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

        # * Reinitialize long&short flow map
        # reinitialize long flow map if j == 0:
        if j == 0:
            print("[Simulate] Reinitializing the flow map for the: ", num_reinits, " time!")
            pfm_dyn.reinit_long_map()
            ik = i
            num_reinits += 1
            print(f'reinit long-distance mapping at step {i}')

        k = (i - ik) % reinit_every_grad_m
        # reinitialize short flow map
        if k == 0:
            pfm_dyn.reinit_short_map()
            print(f'reinit short-distance mapping at step {i}')

        # * Main simulation step: Advection => P2G => Poisson => G2P(Reinitialization).
        pfm_dyn.advance_velocity(curr_dt)
        # advect_smoke(init_smoke, smoke, psi_x_grid, psi_y_grid, dx)

        end_time = time.time()
        frame_time = end_time - start_time
        print(f'frame execution time: {frame_time:.6f} seconds')

        if use_total_steps:
            frame_times[i] = frame_time

        print("[Simulate] Done with step: ", i, " / substep: ", j, "\n", flush=True)

        if output_frame:
            output(frame_idx,energy_dir,vortdir,ckptdir,w_min,w_max,frame_energy)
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
        
        i += 1


if __name__ == '__main__':
    print("[Main] Begin")
    main(from_frame=from_frame)
    print("[Main] Complete")
