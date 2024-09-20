#
from pls_hyperparameters import *
from taichi_utils import *
from mgpcg import *
from io_utils import *
import torch
import sys
import shutil
import time

import init_func
from write_vtk import write_particle_vtk, write_scalar_field_vtk

from pls_dynamics import ParticleLevelSetDynamics

#
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"


res=[res_x,res_y]

ti.init(arch=ti.cuda, device_memory_GB=4.0, debug=False)

pls_dyn=ParticleLevelSetDynamics(dim,res)

def init_scene():
    init_func.single_vortex_vel_func(pls_dyn.grid_u, pls_dyn.grid_X)  
    split_central_vector(pls_dyn.grid_u, pls_dyn.mac_grid_u.data[0], pls_dyn.mac_grid_u.data[1])
    
    # pls_dyn.level_set.initialize_with_sphere((0.5, 0.75), 0.15)
    init_func.leveque_sphere_level_set_func(pls_dyn.grid_X, pls_dyn.level_set.phi, pls_dyn.level_set.grad_phi)
    split_central_vector(pls_dyn.level_set.grad_phi, pls_dyn.mac_grid_grad_phi.data[0], pls_dyn.mac_grid_grad_phi.data[1])

    pls_dyn.init_particles()
    pls_dyn.pls_particle.grad.fill(0)

    pls_dyn.reinit_map()

def output(frame_idx,pdir,lsdir):
    
    write_scalar_field_vtk(pls_dyn.level_set.phi, pls_dyn.level_set.dx, lsdir+'/phi_'+str(frame_idx))

    write_particle_vtk(pls_dyn.pls_particle.x,\
        {'num':pls_dyn.pls_particle.cur_num[None],'phi':pls_dyn.pls_particle.phi,'gphi':pls_dyn.pls_particle.grad_phi,'r':pls_dyn.pls_particle.radius,'tn':pls_dyn.pls_particle.trad_n,'on':pls_dyn.pls_particle.our_n,'hn':pls_dyn.pls_particle.hessian_n},\
        pdir+'/pls_particle.'+str(frame_idx))      


# main function
def main(from_frame=0):
    from_frame = max(0, from_frame)
    # create some folders
    logsdir = os.path.join('logs', exp_name)
    os.makedirs(logsdir, exist_ok=True)
    if from_frame <= 0:
        remove_everything_in(logsdir)

    pdir = 'particles'
    pdir = os.path.join(logsdir, pdir)
    os.makedirs(pdir, exist_ok=True)
    lsdir = 'levelset'
    lsdir = os.path.join(logsdir, lsdir)
    os.makedirs(lsdir, exist_ok=True)

    shutil.copyfile('./hyperparameters.py', f'{logsdir}/hyperparameters.py')
    init_scene()
    
    sub_t = 0.  # the time since last reinit
    frame_idx = from_frame
    last_output_substep = 0
    num_reinits = 0  # number of reinitializations already performed
    i = 0
    ik = 0

    frame_times = np.zeros(total_steps)
    output(frame_idx,pdir,lsdir)

    while True:
        start_time = time.time()
        
        # j = i % reinit_every
        # k = i % reinit_every_grad_m
        # i_next = i + 1
        # j_next = i_next % reinit_every
        # print("[Simulate] Running step: ", i, " / substep: ", j)

        # determine dt
        pls_dyn.calc_max_speed()  # saved to max_speed[None]
        curr_dt = CFL * pls_dyn.dx / pls_dyn.max_speed[None]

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

        # # reinitialize long flow map if j == 0:
        # if j == 0:
        #     print("[Simulate] Reinitializing the flow map for the: ", num_reinits, " time!")
        #     pls_dyn.reinit_long_map()
        #     ik = i
        #     num_reinits += 1
        #     print(f'reinit long-distance mapping at step {i}')

        # k = (i - ik) % reinit_every_grad_m
        # # reinitialize short flow map
        # if k == 0:
        #     pls_dyn.reinit_short_map()
        #     print(f'reinit short-distance mapping at step {i}')

        pls_dyn.advance_velocity(curr_dt)
        # advect_smoke(init_smoke, smoke, psi_x_grid, psi_y_grid, dx)

        end_time = time.time()
        frame_time = end_time - start_time
        print(f'frame execution time: {frame_time:.6f} seconds')

        if use_total_steps:
            frame_times[i] = frame_time

        # print("[Simulate] Done with step: ", i, " / substep: ", j, "\n", flush=True)

        if output_frame:
            output(frame_idx,pdir,lsdir)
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
