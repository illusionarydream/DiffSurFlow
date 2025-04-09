#
import pls_hyperparameters as param
from taichi_utils import *
from mgpcg import *
from io_utils import *
import torch
import sys
import shutil
import time

import init_func
from write_vtk import write_particle_vtk, write_scalar_field_vtk, write_grid_vtk

from pls_dynamics import ParticleLevelSetDynamics
import level_set_utils

#
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


ti.init(arch=ti.cuda, device_memory_GB=4.0, debug=False)

pls_dyn = ParticleLevelSetDynamics(param.dim, param.res)


def init_scene():

    if param.init_single_vortex:
        init_func.single_vortex_vel_func(pls_dyn.grid_u, pls_dyn.grid_X)
        split_central_vector(pls_dyn.grid_u, pls_dyn.mac_grid_u.data[0], pls_dyn.mac_grid_u.data[1])

        init_func.leveque_sphere_level_set_func(pls_dyn.grid_X, pls_dyn.level_set.phi, pls_dyn.level_set.grad_phi)
        split_central_vector(pls_dyn.level_set.grad_phi, pls_dyn.mac_grid_grad_phi.data[0], pls_dyn.mac_grid_grad_phi.data[1])

        pls_dyn.init_leveque_particles()
    elif param.init_cubic_droplet:
        pls_dyn.grid_u.fill(0)
        pls_dyn.mac_grid_u.data[0].fill(0)
        pls_dyn.mac_grid_u.data[1].fill(0)

        print("cubic_droplet_level_set_func shape", len(pls_dyn.grid_X.shape))

        pls_dyn.clean_cell()
        init_func.cubic_droplet_level_set_func(pls_dyn.grid_X, pls_dyn.level_set.phi, pls_dyn.cell_type)
        pls_dyn.init_boundary_cell()

        pls_dyn.level_set.reset_grad_phi()
        pls_dyn.level_set.reset_grad_grad_phi()
        split_central_vector(pls_dyn.level_set.grad_phi, pls_dyn.mac_grid_grad_phi.data[0], pls_dyn.mac_grid_grad_phi.data[1])

        pls_dyn.init_particles()
    elif param.init_spherical_droplet:
        pls_dyn.grid_u.fill(0)
        pls_dyn.mac_grid_u.data[0].fill(0)
        pls_dyn.mac_grid_u.data[1].fill(0)

        print("spherical_droplet_level_set_func shape", len(pls_dyn.grid_X.shape))

        pls_dyn.clean_cell()
        init_func.spherical_droplet_level_set_func(pls_dyn.grid_X, pls_dyn.level_set.phi, pls_dyn.cell_type)
        pls_dyn.init_boundary_cell()

        pls_dyn.level_set.reset_grad_phi()
        pls_dyn.level_set.reset_grad_grad_phi()
        split_central_vector(pls_dyn.level_set.grad_phi, pls_dyn.mac_grid_grad_phi.data[0], pls_dyn.mac_grid_grad_phi.data[1])

        pls_dyn.init_particles()
    elif param.init_droplet_bridge:
        pls_dyn.grid_u.fill(0)
        pls_dyn.mac_grid_u.data[0].fill(0)
        pls_dyn.mac_grid_u.data[1].fill(0)

        print("droplet_bridge_level_set_func shape", len(pls_dyn.grid_X.shape))

        pls_dyn.clean_cell()
        init_func.droplet_bridge_level_set_func(pls_dyn.grid_X, pls_dyn.level_set.phi, pls_dyn.cell_type)
        pls_dyn.init_boundary_cell()

        pls_dyn.level_set.reset_grad_phi()
        pls_dyn.level_set.reset_grad_grad_phi()
        split_central_vector(pls_dyn.level_set.grad_phi, pls_dyn.mac_grid_grad_phi.data[0], pls_dyn.mac_grid_grad_phi.data[1])

        pls_dyn.init_particles()
    elif param.init_capsule_droplet:
        pls_dyn.grid_u.fill(0)
        pls_dyn.mac_grid_u.data[0].fill(0)
        pls_dyn.mac_grid_u.data[1].fill(0)

        pls_dyn.clean_cell()
        init_func.capsule_droplet_level_set_func(pls_dyn.grid_X, pls_dyn.level_set.phi, pls_dyn.cell_type)
        pls_dyn.init_boundary_cell()

        pls_dyn.level_set.reset_grad_phi()
        pls_dyn.level_set.reset_grad_grad_phi()
        split_central_vector(pls_dyn.level_set.grad_phi, pls_dyn.mac_grid_grad_phi.data[0], pls_dyn.mac_grid_grad_phi.data[1])

        pls_dyn.init_particles()
    else:
        print("Error: no scene initialization!")

    pls_dyn.pls_particle.grad.fill(0)

    pls_dyn.reinit_map()


def output(frame_idx, pdir, lsdir):

    # write_scalar_field_vtk(pls_dyn.level_set.phi, pls_dyn.level_set.dx, lsdir+'/phi_'+str(frame_idx))
    # write_scalar_field_vtk(pls_dyn.cell_type, pls_dyn.level_set.dx, lsdir+'/cell_type_'+str(frame_idx))

    write_particle_vtk(
        pls_dyn.pls_particle.x,
        {
            "num": pls_dyn.pls_particle.cur_num[None],
            "phi": pls_dyn.pls_particle.phi,
            "gphi": pls_dyn.pls_particle.grad_phi,
            "r": pls_dyn.pls_particle.radius,
            "tn": pls_dyn.pls_particle.trad_n,
            "on": pls_dyn.pls_particle.our_n,
            "hn": pls_dyn.pls_particle.hessian_n,
        },
        pdir + "/pls_particle." + str(frame_idx),
    )

    get_central_vector(pls_dyn.mac_grid_u.data[0], pls_dyn.mac_grid_u.data[1], pls_dyn.grid_u)
    write_grid_vtk(
        pls_dyn.res,
        pls_dyn.dx,
        {
            "phi": pls_dyn.level_set.phi,
            "ctype": pls_dyn.cell_type,
            "u": pls_dyn.grid_u,
            "dfst_our": pls_dyn.grid_dfst_our,
            "dfst_implicit": pls_dyn.grid_dfst_implicit,
        },
        lsdir + "/cell_" + str(frame_idx),
    )

    # @ti.kernel
    # def compute_tracer():
    #     for I in ti.grouped(pls_dyn.tracer.x):
    #         pos_x = pls_dyn.tracer.x[I][0]
    #         pos_y = pls_dyn.tracer.x[I][1]
    #         index_x = int(pos_x / pls_dyn.dx)
    #         index_y = int(pos_y / pls_dyn.dx)
    #         pls_dyn.tracer.phi[I] = pls_dyn.level_set.phi[index_x, index_y]
    #         pls_dyn.tracer.grad_phi[I] = pls_dyn.level_set.grad_phi[index_x, index_y]
    #         pls_dyn.tracer.grad_grad_phi[I] = pls_dyn.level_set.grad_grad_phi[index_x, index_y]
    #         pls_dyn.tracer.cell_type[I] = pls_dyn.cell_type[index_x, index_y]
    #         v, grad_v=pls_dyn.grid_intp.interp_u_MAC_grad(pls_dyn.mac_grid_u.data[0],pls_dyn.mac_grid_u.data[1],pls_dyn.tracer.x[I],pls_dyn.dx)
    #         pls_dyn.tracer.v[I] = v
    #     for I in ti.grouped(pls_dyn.tracer.x_0):
    #         pos_x = pls_dyn.tracer.x_0[I][0]
    #         pos_y = pls_dyn.tracer.x_0[I][1]
    #         index_x = int(pos_x / pls_dyn.dx)
    #         index_y = int(pos_y / pls_dyn.dx)
    #         pls_dyn.tracer.mac_grid_u_0[I][0] = pls_dyn.mac_grid_u.data[0][index_x, index_y]
    #         pls_dyn.tracer.mac_grid_u_0[I][1] = 0
    #         pls_dyn.tracer.valid_0[I] = pls_dyn.valid[0][index_x, index_y]
    #         # pls_dyn.tracer.mac_grid_F_0[I] = pls_dyn.mac_grid_F.data[0][index_x, index_y]
    #     for I in ti.grouped(pls_dyn.tracer.x_1):
    #         pos_x = pls_dyn.tracer.x_1[I][0]
    #         pos_y = pls_dyn.tracer.x_1[I][1]
    #         index_x = int(pos_x / pls_dyn.dx)
    #         index_y = int(pos_y / pls_dyn.dx)
    #         pls_dyn.tracer.mac_grid_u_1[I][0] = 0
    #         pls_dyn.tracer.mac_grid_u_1[I][1] = pls_dyn.mac_grid_u.data[1][index_x, index_y]
    #         pls_dyn.tracer.valid_1[I] = pls_dyn.valid[1][index_x, index_y]
    #         # pls_dyn.tracer.mac_grid_F_1[I] = pls_dyn.mac_grid_F.data[1][index_x, index_y]
    # compute_tracer()

    # write_particle_vtk(pls_dyn.tracer.x,\
    #     {'phi':pls_dyn.tracer.phi, 'gradphi':pls_dyn.tracer.grad_phi, 'gradgradphi':pls_dyn.tracer.grad_grad_phi, 'v':pls_dyn.tracer.v, 'cell_type':pls_dyn.tracer.cell_type},\
    #     lsdir+'/phi.'+str(frame_idx))
    # write_particle_vtk(pls_dyn.tracer.x_0,\
    #     {'mac_grid_u_0':pls_dyn.tracer.mac_grid_u_0, 'tracer_valid_0':pls_dyn.tracer.valid_0, 'tracer_mac_grid_F_0':pls_dyn.tracer.mac_grid_F_0},\
    #     lsdir+'/mac_grid_u_0.'+str(frame_idx))
    # write_particle_vtk(pls_dyn.tracer.x_1,\
    #     {'mac_grid_u_1':pls_dyn.tracer.mac_grid_u_1, 'tracer_valid_1':pls_dyn.tracer.valid_1, 'tracer_mac_grid_F_1':pls_dyn.tracer.mac_grid_F_1},\
    #     lsdir+'/mac_grid_u_1.'+str(frame_idx))


# main function
def main(from_frame=0):
    from_frame = max(0, from_frame)
    # create some folders
    logsdir = os.path.join("logs", param.exp_name)
    os.makedirs(logsdir, exist_ok=True)
    if from_frame <= 0:
        remove_everything_in(logsdir)

    pdir = "particles"
    pdir = os.path.join(logsdir, pdir)
    os.makedirs(pdir, exist_ok=True)
    lsdir = "levelset"
    lsdir = os.path.join(logsdir, lsdir)
    os.makedirs(lsdir, exist_ok=True)

    shutil.copyfile("./pls_hyperparameters.py", f"{logsdir}/pls_hyperparameters.py")
    init_scene()

    sub_t = 0.0  # the time since last reinit
    frame_idx = from_frame
    last_output_substep = 0
    num_reinits = 0  # number of reinitializations already performed
    i = 0
    ik = 0

    frame_times = np.zeros(param.total_steps)
    output(frame_idx, pdir, lsdir)

    while True:
        start_time = time.time()

        # j = i % reinit_every
        # k = i % reinit_every_grad_m
        # i_next = i + 1
        # j_next = i_next % reinit_every
        # print("[Simulate] Running step: ", i, " / substep: ", j)

        # determine dt
        pls_dyn.calc_max_speed()  # saved to max_speed[None]
        curr_dt = param.CFL * pls_dyn.dx / pls_dyn.max_speed[None]
        # if pls_dyn.max_speed[None]>0:
        #     curr_dt = param.CFL * pls_dyn.dx / pls_dyn.max_speed[None]
        # else:
        curr_dt = 1e-3

        if param.save_frame_each_step:
            output_frame = True
            frame_idx += 1
        else:
            if sub_t + curr_dt >= param.visualize_dt:  # if over
                curr_dt = param.visualize_dt - sub_t
                sub_t = 0.0  # empty sub_t
                frame_idx += 1
                print(f"Visualized frame {frame_idx}")
                output_frame = True
            else:
                sub_t += curr_dt
                print(f"Visualize time {sub_t}/{param.visualize_dt}")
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
        print(f"frame execution time: {frame_time:.6f} seconds")

        if param.use_total_steps:
            frame_times[i] = frame_time

        # print("[Simulate] Done with step: ", i, " / substep: ", j, "\n", flush=True)

        if output_frame:
            output(frame_idx, pdir, lsdir)
            print("\n[Simulate] Finished frame: ", frame_idx, " in ", i - last_output_substep, "substeps \n\n")
            last_output_substep = i

            # if reached desired number of frames
            if frame_idx >= param.total_frames:
                # energy_dir = 'energy'
                # energy_dir = os.path.join(logsdir, energy_dir)
                # os.makedirs(f'{energy_dir}', exist_ok=True)
                # np.save(f'{energy_dir}/energy.npy', frame_energy)
                break

        if param.use_total_steps and i >= param.total_steps - 1:
            frame_time_dir = "frame_time"
            frame_time_dir = os.path.join(logsdir, frame_time_dir)
            os.makedirs(f"{frame_time_dir}", exist_ok=True)
            np.save(f"{frame_time_dir}/frame_times.npy", frame_times)
            break

        i += 1


if __name__ == "__main__":
    print("[Main] Begin")
    main(from_frame=param.from_frame)
    print("[Main] Complete")
