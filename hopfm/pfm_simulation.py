import taichi as ti
import numpy as np

from pfm_dynamics import PfmDynamics
from loss_func import LossFunc
from optimizer import *
import init_func

import taichi_utils
from taichi_utils import *
from mgpcg import *
from io_utils import *

from intp import GridInterpolator
from mac_field import MacField
from write_vtk import write_particle_vtk, write_grid_vtk, write_mac_grid_vtk

import matplotlib.pyplot as plt
import os
import wandb


@ti.data_oriented
class Simulator:
    def __init__(self, config):
        # Load all config values automatically
        for key, value in config.items():
            setattr(self, key, value)

        # Utility variables setup based on dimensions
        taichi_utils.utils_dim = self.dim
        print(f"utils_dim: {taichi_utils.utils_dim}")

        # Interval steps between two checkpoints
        # self.long_steps = int(np.sqrt(self.total_steps) / (3 * self.reinit_every)) + 1
        self.long_steps = 1  # ? temporally set ckpt per long reinit
        self.short_steps = self.long_steps * ((self.reinit_every - 1) // self.reinit_every_grad_m + 1)
        self.uniform_steps = self.long_steps * self.reinit_every
        self.checkpoint_steps = self.total_steps // self.uniform_steps + 1
        self.steps_shape = (
            self.uniform_steps + 1,
            self.short_steps + 1,
            self.long_steps + 1,
            self.checkpoint_steps + 1,
        )
        print(f"nL: {self.long_steps}, nS: {self.short_steps}, nU: {self.uniform_steps}, nC: {self.checkpoint_steps}")

        # * ================== START INITIALIZATION ================== * #
        # forward simulation
        self.pfm_dyn = PfmDynamics(
            {
                "dim": self.dim,
                "res": self.res,
                "steps_shape": self.steps_shape,
                # Initialization
                "particles_per_cell_axis": self.particles_per_cell_axis,
                "protected_region": self.protected_region,
                # Methods
                "use_gradient_descent": self.use_gradient_descent,
                "use_midpoint_vel": self.use_midpoint_vel,
                "use_APIC": self.use_APIC,
                "use_grad_T": self.use_grad_T,
            }
        )

        # backward optimization
        self.loss_list = []
        self.loss_func = LossFunc(dim=self.dim)
        self.optimizer = AdamOptimizer(
            shape_list=self.pfm_dyn.level_set.get_shape(),
            lr=self.learning_rate,
            beta1=0.9,
            beta2=0.999,
        )
        self.monitor = None
        if self.use_wandb:
            self.monitor = wandb.init(
                project="DiffPFM",
                name=self.exp_name,
                config=config,
            )

        # visualization
        self.frame_energy = np.zeros(self.total_steps + 1)

        # * Initialize the scene
        self.load_initial_state()

        # ! trick
        self.use_trick = False

    ############################
    ### Initialization Phase ###
    ############################

    def load_initial_state(self):
        print("[LOAD] Loading the initial state")
        # * set the initial boundary condition
        self.pfm_dyn.pfm_grid.mac_bc.init_boundary()

        # * set initial grid velocity field
        init_func.constant_vel_func(self.pfm_dyn.grid_init_u, ti.Vector([0.0 for _ in range(self.dim)]))

        # * set initial level set
        self.pfm_dyn.level_set.init_control_params()
        # self.pfm_dyn.level_set.load_ckpts("logs/diffpfm_10map_10iter_test1/checkpoints/ckpt_25.npz")
        print("[LOAD] Done\n")

    @ti.ad.grad_replaced
    def init_scene(self):
        print("[INIT] Start initialization")
        # * Initialize the levelset variables
        self.pfm_dyn.level_set.init_levelset(self.pfm_dyn.pfm_grid.mac_bc)

        # * Initialize the grid phase
        split_central_vector_with_time(
            central=self.pfm_dyn.grid_init_u,
            mac_u=self.pfm_dyn.pfm_grid.mac_u,
            t=0,
        )
        copy_mac_with_time(self.pfm_dyn.pfm_grid.mac_u, self.pfm_dyn.pfm_grid.mac_umidprime, 0, 0)
        self.pfm_dyn.solver.Poisson(
            mac_u=self.pfm_dyn.pfm_grid.mac_umidprime,
            pressure=self.pfm_dyn.pfm_grid.mac_p,
            t=0,
        )  # get mac_umidprime

        # * Initialize particles phase
        # init x_c, x0
        self.pfm_dyn.init_particles_pos_uniform(self.pfm_dyn.pfm_particle.x_c, tU=0)
        copy_particles_with_time(self.pfm_dyn.pfm_particle.x_c, self.pfm_dyn.pfm_particle.x0, 0, 0)
        # init T_bc0, T_ab, T_ac, T_bc
        self.pfm_dyn.pfm_particle.T_bc0.fill(ti.Matrix.diag(self.dim, 1))
        self.pfm_dyn.pfm_particle.T_ac.fill(ti.Matrix.diag(self.dim, 1))
        self.pfm_dyn.pfm_particle.T_ab.fill(ti.Matrix.diag(self.dim, 1))
        self.pfm_dyn.pfm_particle.T_bc.fill(ti.Matrix.diag(self.dim, 1))
        # init grad_m_b
        self.pfm_dyn.init_particles_imp_grad(
            self.pfm_dyn.pfm_particle.x0,
            self.pfm_dyn.pfm_grid.mac_umidprime,
            self.pfm_dyn.pfm_particle.grad_m_b,
            tU=0,  # t for x0 and always 0
            tS=-1,  # tS for grad_m_b
            t_in=0,  # t_in for x0
        )
        # init m_a
        self.pfm_dyn.init_particles_imp(
            self.pfm_dyn.pfm_particle.m_a,
            self.pfm_dyn.pfm_particle.x0,
            self.pfm_dyn.pfm_grid.mac_umidprime,
            tU=0,  # t for x0 and always 0
            tL=-1,  # tL for m_a
            t_in=0,  # t_in for x0
        )

        # * Save the zero-th checkpoint and initialize the whole system
        self.pfm_dyn.save_checkpoint(0, 0, 0, 0)  # save the zero-th checkpoint

        # * Output the initial state
        if self.use_visualization and not self.use_gradient_descent:
            print("[INIT] Output the initial state")
            self.visualize_forward(frame_idx=-1, iU=0)
        print("[INIT] Done\n")

    @ti.ad.grad_for(init_scene)
    def init_scene_grad(self):
        # ! Only backpropagate the step after intermediate_loss_start
        # self.pfm_dyn.level_set.init_levelset__grad()
        # return

        if self.backward_verbose:
            print("[Backprop] Running initialization")
        # recover temporary variables
        split_central_vector_with_time(
            self.pfm_dyn.grid_init_u,
            self.pfm_dyn.pfm_grid.mac_u,
            t=0,
        )
        copy_mac_with_time(self.pfm_dyn.pfm_grid.mac_u, self.pfm_dyn.pfm_grid.mac_umidprime, 0, 0)
        self.pfm_dyn.solver.Poisson(
            self.pfm_dyn.pfm_grid.mac_umidprime,
            pressure=self.pfm_dyn.pfm_grid.mac_p,
            t=0,
        )  # get mac_umidprime

        # m_ckpt.grad -> mac_umidprime.grad
        self.pfm_dyn.init_particles_imp__grad(
            self.pfm_dyn.pfm_particle.m_ckpt,
            self.pfm_dyn.pfm_particle.x0,
            self.pfm_dyn.pfm_grid.mac_umidprime,
            tU=0,  # t for x0 and always 0
            tL=-1,  # tL for m_a
            t_in=0,  # t_in for x0
        )
        #
        # mac_umidprime.grad -> mac_alpha
        self.pfm_dyn.grad_solver.Poisson_grad(
            self.pfm_dyn.pfm_grid.mac_umidprime,
            self.pfm_dyn.pfm_grid.mac_u,
            pressure=self.pfm_dyn.pfm_grid.mac_p,
            t=0,
        )
        # mac_alpha or cell_alpha -> phi -> control params
        self.pfm_dyn.level_set.init_levelset__grad()

        if self.backward_verbose:
            print("[Backprop] Done with initialization\n")

    ############################
    ### Visualization Phase ###
    ############################

    def visualize_forward(self, frame_idx: int, iU: int):
        # for visualization
        # * output the energy of the frame
        get_central_vector_with_time(
            self.pfm_dyn.pfm_grid.mac_umidprime,
            self.pfm_dyn.grid_u,
            iU,
        )

        # compute the energy of the frame
        u_np = self.pfm_dyn.pfm_grid.mac_umidprime.to_numpy(iU)
        energy = (
            np.sum(u_np[0] ** 2) / ((self.res[0] + 1) * self.pfm_dyn.res[1])
            + np.sum(u_np[1] ** 2) / (self.pfm_dyn.res[0] * (self.pfm_dyn.res[1] + 1))
            if self.dim == 2
            else np.sum(u_np[0] ** 2) / ((self.res[0] + 1) * self.pfm_dyn.res[1] * self.pfm_dyn.res[2])
            + np.sum(u_np[1] ** 2) / (self.pfm_dyn.res[0] * (self.pfm_dyn.res[1] + 1) * self.pfm_dyn.res[2])
            + np.sum(u_np[2] ** 2) / (self.pfm_dyn.res[0] * self.pfm_dyn.res[1] * (self.pfm_dyn.res[2] + 1))
        )
        self.frame_energy[frame_idx] = energy
        np.save(f"{self.energydir}/energy.npy", self.frame_energy)
        print(f"energy of frame {frame_idx} is {energy}")

        # compute vorticity field and particles position
        curl(self.pfm_dyn.grid_u, self.pfm_dyn.grid_w, self.pfm_dyn.dx)

        # output the particles
        if self.use_save_particles:
            write_particle_vtk(
                self.pfm_dyn.pfm_particle.x_c.to_numpy()[iU],
                {
                    "num": self.pfm_dyn.pfm_particle.num,
                    "m": self.pfm_dyn.pfm_particle.m_c.to_numpy()[iU],
                },
                self.particlesdir + "/pfm_particle_" + str(frame_idx),
            )

        # output the grid velocity and vorticity
        if self.use_save_grid:
            write_grid_vtk(
                self.pfm_dyn.pfm_grid.res,
                self.pfm_dyn.pfm_grid.dx,
                {
                    "u": self.pfm_dyn.grid_u,
                    "vort": self.pfm_dyn.grid_w,
                },
                self.griddir + "/cell_" + str(frame_idx),
            )
            write_mac_grid_vtk(
                self.pfm_dyn.pfm_grid.res,
                self.pfm_dyn.pfm_grid.dx,
                [
                    {
                        "p": self.pfm_dyn.pfm_grid.mac_p.data[d].to_numpy()[iU],
                        "pmid": self.pfm_dyn.pfm_grid.mac_pmid.data[d].to_numpy()[iU],
                    }
                    for d in range(self.dim)
                ],
                [self.griddir + f"/pressure{d}_" + str(frame_idx) for d in range(self.dim)],
            )
            write_mac_grid_vtk(
                self.pfm_dyn.pfm_grid.res,
                self.pfm_dyn.pfm_grid.dx,
                [
                    {
                        "mac_u": self.pfm_dyn.pfm_grid.mac_u.data[d].to_numpy()[iU],
                        "mac_uprime": self.pfm_dyn.pfm_grid.mac_uprime.data[d].to_numpy()[iU],
                        "mac_umid": self.pfm_dyn.pfm_grid.mac_umid.data[d].to_numpy()[iU],
                        "mac_umidprime": self.pfm_dyn.pfm_grid.mac_umidprime.data[d].to_numpy()[iU],
                    }
                    for d in range(self.dim)
                ],
                [self.griddir + f"/mac{d}_" + str(frame_idx) for d in range(self.dim)],
            )

        # output the checkpoint: mac velocity
        if self.use_save_ckpt:
            self.pfm_dyn.level_set.save_ckpts(
                os.path.join(self.ckptdir, f"ckpt_{frame_idx}.npz"),
            )

        # output the phi (SDF) field
        if self.use_save_levelset:
            self.pfm_dyn.level_set.save_levelset(
                base_dir=self.levelsetdir,
                idx=frame_idx,
            )

        if self.use_gradient_descent:
            print("[Visualize] Output Iteration: ", frame_idx, "\n", flush=True)
        else:
            print("[Visualize] Output frame: ", frame_idx, "\n", flush=True)

    def visualize_loss(self):
        plt.figure()
        plt.plot(self.loss_list, label="Loss")
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        plt.title("Loss over Iterations")
        plt.legend()
        plt.savefig(os.path.join(self.lossdir, "loss.png"))

    def visualize_gradient(self, i: int, iU: int):

        if i % self.visualize_every == 0:
            write_mac_grid_vtk(
                self.pfm_dyn.pfm_grid.res,
                self.pfm_dyn.pfm_grid.dx,
                [
                    {
                        "mac_u": self.pfm_dyn.pfm_grid.mac_u.data[d].grad.to_numpy()[iU],
                        "mac_uprime": self.pfm_dyn.pfm_grid.mac_uprime.data[d].grad.to_numpy()[iU],
                        "mac_umid": self.pfm_dyn.pfm_grid.mac_umid.data[d].grad.to_numpy()[iU],
                        "mac_umidprime": self.pfm_dyn.pfm_grid.mac_umidprime.data[d].grad.to_numpy()[iU],
                        "mac_p2g_weight": self.pfm_dyn.pfm_grid.mac_p2g_weight.data[d].grad.to_numpy()[iU],
                        "mac_u_viz": self.pfm_dyn.pfm_grid.mac_u_viz.data[d].grad.to_numpy()[iU],
                        "mac_alpha": self.pfm_dyn.level_set.mac_alpha[0].data[d].grad.to_numpy(),
                    }
                    for d in range(self.dim)
                ],
                [self.backdir + f"/mac_grad{d}_" + str(i) for d in range(self.dim)],
            )

            write_particle_vtk(
                self.pfm_dyn.pfm_particle.x0.to_numpy()[0],
                {
                    "num": self.pfm_dyn.particle_num,
                    "x_viz": self.pfm_dyn.pfm_particle.x_viz.grad.to_numpy()[iU],
                    "m_viz": self.pfm_dyn.pfm_particle.m_viz.grad.to_numpy()[0],
                    "m_a": self.pfm_dyn.pfm_particle.m_a.grad.to_numpy()[0],
                    "x_c": self.pfm_dyn.pfm_particle.x_c.grad.to_numpy()[iU],
                },
                self.backdir + "/particle_" + str(i),
            )

            # ? debug: calculate average norm of the gradient
            # grad_info_path = os.path.join(self.backdir, "grad_info.txt")
            # write_header = not os.path.exists(grad_info_path)

            # viz_info = (
            #     # np.mean(np.abs(self.pfm_dyn.pfm_grid.mac_u.data[0].grad.to_numpy()[iU])),
            #     # np.mean(np.abs(self.pfm_dyn.pfm_grid.mac_uprime.data[0].grad.to_numpy()[iU])),
            #     # np.mean(np.abs(self.pfm_dyn.pfm_grid.mac_u_viz.data[0].grad.to_numpy()[iU])),
            #     # np.mean(np.abs(self.pfm_dyn.pfm_grid.mac_umidprime.data[0].grad.to_numpy()[iU])),
            #     # get the average norm of the gradient
            #     np.mean(np.linalg.norm(self.pfm_dyn.pfm_particle.x_viz.to_numpy()[iU], axis=-1)),
            #     np.mean(np.linalg.norm(self.pfm_dyn.pfm_particle.x_viz1.to_numpy()[iU], axis=-1)),
            # )

            # line = "%.9f %.9f\n" % viz_info

            # with open(grad_info_path, "a") as f:
            #     if write_header:
            #         f.write("x_viz x_viz1\n")
            #     f.write(line)

            print(f"[Grad] Output gradient of frame {i}.\n")

    ############################
    ### Simulation Phase ###
    ############################

    def one_step(self, i: int, iU: int, iL: int, iS: int, reinit_long_flag: bool, reinit_short_flag: bool):
        """
        One step of the complete simulation.
        Parameters:
        iU (int): The cumulated uniform steps.
        iL (int): The cumulated long reinit steps.
        iS (int): The cumulated short reinit steps.
        """
        # * P2G: Particle to Grid
        self.pfm_dyn.particle_to_grid(iU, iL, iS)
        if self.forward_verbose:
            print(f"[Simulate] Particle to grid at step {i}")

        # * Determine dt by CFL condition
        self.pfm_dyn.curr_dt[iU] = self.fixed_dt
        if self.use_CFL:
            self.pfm_dyn.calc_max_speed(iU)
            self.pfm_dyn.curr_dt[iU] = self.CFL * self.pfm_dyn.dx / self.pfm_dyn.max_speed[iU]
        if self.forward_verbose:
            print(f"[Simulate] dt at step {i}: {self.pfm_dyn.curr_dt[iU]}")

        # * Reinitialize long&short flow map or Reinitialize checkpoint
        # reinitialize long flow map
        if reinit_long_flag:
            self.pfm_dyn.reinit_long_map(iU, iL, iS)
            if self.forward_verbose:
                print(f"reinit long-distance mapping at step {i}")
        # reinitialize short flow map
        elif reinit_short_flag:
            self.pfm_dyn.reinit_short_map(iU, iS)
            if self.forward_verbose:
                print(f"reinit short-distance mapping at step {i}")

        # * Main simulation step: Advection => P2G => Poisson => G2P(Reinitialization).
        self.pfm_dyn.advection(self.pfm_dyn.curr_dt[iU], iU, reinit_long_flag, reinit_short_flag)
        if self.forward_verbose:
            print(f"[Simulate] Advection at step {i}")

        # * Main loss step: compute intermediate loss
        if self.use_intermediate_loss and i % self.intermediate_loss_every == 0 and i > self.intermediate_loss_start:
            self.pfm_dyn.compute_intermediate_loss(iU, self.loss_func)

    def one_step_grad(self, i: int, iU: int, iL: int, iS: int, reinit_long_flag: bool, reinit_short_flag: bool, mode: str):
        """
        gradient of iU + 1 -> gradient of iU
        """
        if mode == "f1":
            if self.use_intermediate_loss and i % self.intermediate_loss_every == 0 and i > self.intermediate_loss_start:
                self.pfm_dyn.compute_intermediate_loss_grad(iU, self.loss_func)

            # ? debug
            # if i == 49:
            #     for d in ti.static(range(self.dim)):
            #         self.pfm_dyn.level_set.mac_alpha[0].data[d].grad.fill(0)
            #         self.pfm_dyn.level_set.mac_usolid.data[d].grad.fill(0)

            # ! trick
            # dt = self.pfm_dyn.curr_dt[iU] * (self.uniform_steps - 1) if not self.pfm_dyn.use_midpoint_vel else self.pfm_dyn.curr_dt[iU]
            # print("dt:", dt)
            # self.pfm_dyn.use_midpoint_vel = True
            # self.pfm_dyn.advection_grad(dt, iU, reinit_long_flag, reinit_short_flag, i)

            # ? debug
            # if iU < self.uniform_steps - 1 and 50 <= i < 100:
            #     copy_particles_grad_with_time(self.pfm_dyn.pfm_particle.x_viz, self.pfm_dyn.pfm_particle.x_c, self.uniform_steps - 1, iU + 1)
            #     copy_particles_grad_with_time(self.pfm_dyn.pfm_particle.T_viz, self.pfm_dyn.pfm_particle.T_bc, self.uniform_steps - 1, iU + 1)

            self.pfm_dyn.advection_grad(self.pfm_dyn.curr_dt[iU], iU, reinit_long_flag, reinit_short_flag, i)

            if reinit_long_flag:
                self.pfm_dyn.reinit_long_map_grad(iU, iL, iS)
            elif reinit_short_flag:
                self.pfm_dyn.reinit_short_map_grad(iU, iS)

            self.pfm_dyn.particle_to_grid_grad(iU, iL, iS, i)

            # ? debug
            # if 50 <= i < 100:

            #     if iU < self.uniform_steps - 1:
            #         add1D_grad_with_time(self.pfm_dyn.pfm_particle.x_viz, self.pfm_dyn.pfm_particle.x_c, self.uniform_steps - 1, iU, -1.0)
            #         add1D_grad_with_time(self.pfm_dyn.pfm_particle.T_viz, self.pfm_dyn.pfm_particle.T_bc, self.uniform_steps - 1, iU, -1.0)

            #     if iU > 0:
            #         add1D_grad_inside(self.pfm_dyn.pfm_particle.x_c, iU, 0, 1.0)
            #         add1D_grad_inside(self.pfm_dyn.pfm_particle.T_bc, iU, 0, 1.0)

            #     copy_particles_grad_with_time(self.pfm_dyn.pfm_particle.x_c, self.pfm_dyn.pfm_particle.x_viz, 0, iU)
            #     copy_particles_grad_with_time(self.pfm_dyn.pfm_particle.T_bc, self.pfm_dyn.pfm_particle.T_viz, 0, iU)

            #     copy_particles_grad_with_time(self.pfm_dyn.pfm_particle.m_a, self.pfm_dyn.pfm_particle.m_viz, 0, iU)
            #     copy_particles_grad_with_time(self.pfm_dyn.pfm_particle.grad_m_b, self.pfm_dyn.pfm_particle.grad_m_viz, 0, iU)

        elif mode == "f2":
            # ? debug
            if iU < self.uniform_steps - 1 and i < 100:
                copy_particles_grad_with_time(self.pfm_dyn.pfm_particle.x_viz, self.pfm_dyn.pfm_particle.x_c, iU + 1, iU + 1)
                copy_particles_grad_with_time(self.pfm_dyn.pfm_particle.T_viz, self.pfm_dyn.pfm_particle.T_bc, iU + 1, iU + 1)

            if iU == self.uniform_steps - 1 and i < 100:
                add1D_grad_with_time(self.pfm_dyn.pfm_particle.m_viz, self.pfm_dyn.pfm_particle.m_a, iU, 0, 1.0)
                add1D_grad_with_time(self.pfm_dyn.pfm_particle.grad_m_viz, self.pfm_dyn.pfm_particle.grad_m_b, iU, 0, 1.0)

                copy_particles_grad_with_time(self.pfm_dyn.pfm_particle.x_viz, self.pfm_dyn.pfm_particle.x_c, 0, 0)
                copy_particles_grad_with_time(self.pfm_dyn.pfm_particle.T_viz, self.pfm_dyn.pfm_particle.T_bc, 0, 0)

                return

            self.pfm_dyn.advection_grad(self.pfm_dyn.curr_dt[iU], iU, reinit_long_flag, reinit_short_flag, i)

            if reinit_long_flag:
                self.pfm_dyn.reinit_long_map_grad(iU, iL, iS)
            elif reinit_short_flag:
                self.pfm_dyn.reinit_short_map_grad(iU, iS)

            self.pfm_dyn.particle_to_grid_grad(iU, iL, iS, i)

    @ti.ad.grad_replaced
    def several_steps(self, i: int, iC: int, frame_idx: list, iter: int, truncated_steps: int):
        """
        Run several steps of the simulation.
        From one checkpoint to the next checkpoint.
        Parameters:
        i: int, the total step index
        iC: int, the checkpoint index
        frame_idx: int, the frame index for visualization
        iter: int, the iteration number for gradient descent
        """
        iU, iL, iS = 0, 0, 0  # uniform cumulated steps, long reinit cumulated steps, short reinit cumulated steps, checkpoint index

        # check if the simulation is finished
        while iU < self.uniform_steps and i + iU < self.total_steps:

            # * Run one step of the simulation
            jU = iU % self.reinit_every
            reinit_long_flag = (iU + 1) % self.reinit_every == 0
            reinit_short_flag = (jU + 1) % self.reinit_every_grad_m == 0
            if self.forward_verbose:
                print(
                    "[Simulate] Running step: ", i + iU, " / U_step: ", iU, " / L_step: ", iL, " / S_step: ", iS, " / C_step: ", iC, "\n", flush=True
                )

            start_time = time.time()
            self.one_step(i + iU, iU, iL, iS, reinit_long_flag, reinit_short_flag)
            end_time = time.time()
            step_time = end_time - start_time
            if self.forward_verbose:
                print(f"[Timing] Step execution time: {step_time:.6f} seconds")

            print("[Simulate] Done with step: ", i + iU, " / U_step: ", iU, " / L_step: ", iL, " / S_step: ", iS, " / C_step: ", iC, "\n", flush=True)

            # * Visualization
            # Gradient descent mode: only output the last frame
            if self.use_gradient_descent and self.use_visualization and i + iU == self.total_steps - 1:
                self.visualize_forward(frame_idx=iter, iU=iU)
            # Normal mode: output every visualize_every frames
            if self.use_visualization and not self.use_gradient_descent and (i + iU) % self.visualize_every == 0:
                self.visualize_forward(frame_idx=frame_idx[0], iU=iU)
                frame_idx[0] += 1

            # * Advance the index
            if reinit_long_flag:
                iU, iL, iS = iU + 1, iL + 1, iS + 1
            elif reinit_short_flag:
                iU, iS = iU + 1, iS + 1
            else:
                iU = iU + 1

        # * Save the checkpoint
        if iU % self.uniform_steps == 0:
            if self.forward_verbose:
                print("[Simulate] Saving checkpoint")
            self.pfm_dyn.save_checkpoint(iC + 1, iU, iL, iS)
            print(f"checkpoint {iC + 1} saved at step {i}")

    @ti.ad.grad_for(several_steps)
    def several_steps_grad(self, i: int, iC: int, frame_idx: list, iter: int, truncated_steps: int):
        # Only backpropagate the step after intermediate_loss_start
        if i + self.uniform_steps < self.intermediate_loss_start:
            return

        # * Recover the variables
        iU, iL, iS = 0, 0, 0
        self.pfm_dyn.load_checkpoint(iC, iU, iL, iS)
        while iU < self.uniform_steps and i + iU < self.total_steps:
            jU = iU % self.reinit_every
            reinit_long_flag = (iU + 1) % self.reinit_every == 0
            reinit_short_flag = (jU + 1) % self.reinit_every_grad_m == 0
            self.one_step(i + iU, iU, iL, iS, reinit_long_flag, reinit_short_flag)
            if reinit_long_flag:
                iU, iL, iS = iU + 1, iL + 1, iS + 1
            elif reinit_short_flag:
                iU, iS = iU + 1, iS + 1
            else:
                iU = iU + 1
        if self.backward_verbose:
            print("[Backprop] Recovering the variables")

        # * Backpropagate the gradients
        if iU % self.uniform_steps == 0:
            self.pfm_dyn.save_checkpoint_grad(iC + 1, iU, iL, iS)

        # ! trick
        # if_trick = False
        # if iU % self.uniform_steps == 0 and i >= 50:
        #     """
        #     A trick for backpropagation:
        #     Step1: regular backward, nU - 1 -> nU
        #     Step2: backpropagate with (nU - 1) * dt, nU - 2 -> nU - 1
        #     """
        #     n = self.uniform_steps
        #     n_mid = (self.uniform_steps - 1) // 2
        #     # x_c, T_bc, T_ac, m_c, grad m_c
        #     copy1D_inside(self.pfm_dyn.pfm_particle.x_c, 0, n - 2)
        #     copy1D_inside(self.pfm_dyn.pfm_particle.T_bc, 0, n - 2)
        #     copy1D_inside(self.pfm_dyn.pfm_particle.T_ac, 0, n - 2)
        #     copy1D_inside(self.pfm_dyn.pfm_particle.m_c, 0, n - 2)
        #     copy1D_inside(self.pfm_dyn.pfm_particle.grad_m_c, 0, n - 2)

        #     self.pfm_dyn.RK4_grid__grad(
        #         self.pfm_dyn.pfm_grid.mac_psi,
        #         self.pfm_dyn.pfm_grid.mac_T,
        #         self.pfm_dyn.pfm_grid.mac_X0,
        #         self.pfm_dyn.pfm_grid.mac_T0,
        #         self.pfm_dyn.pfm_grid.mac_uprime,
        #         self.fixed_dt * (n_mid + 0.5),
        #         tU=0,
        #     )

        #     for d in range(self.dim):
        #         # mac_u, mac_uprime, mac_p, mac_p2g_weight
        #         copy2D_inside(self.pfm_dyn.pfm_grid.mac_u.data[d], 0, n - 2)
        #         copy2D_inside(self.pfm_dyn.pfm_grid.mac_uprime.data[d], 0, n - 2)
        #         copy2D_inside(self.pfm_dyn.pfm_grid.mac_p.data[d], 0, n - 2)
        #         copy2D_inside(self.pfm_dyn.pfm_grid.mac_p2g_weight.data[d], 0, n - 2)
        #         # mac_umid, mac_umidprime, mac_pmid, mac_T, mac_psi
        #         copy2D_inside(self.pfm_dyn.pfm_grid.mac_umid.data[d], n_mid, n - 2)
        #         copy2D_inside(self.pfm_dyn.pfm_grid.mac_umidprime.data[d], n_mid, n - 2)
        #         copy2D_inside(self.pfm_dyn.pfm_grid.mac_pmid.data[d], n_mid, n - 2)
        #         copy2D_inside(self.pfm_dyn.pfm_grid.mac_psi.data[d], 0, n - 2)
        #         copy2D_inside(self.pfm_dyn.pfm_grid.mac_T.data[d], 0, n - 2)

        #     if_trick = True

        # the iU actually should be iU - 1.
        propagate_steps = min(truncated_steps, self.uniform_steps) if iU % self.uniform_steps == 0 and i >= 50 else iU
        for _ in range(propagate_steps):
            jU = (iU - 1) % self.reinit_every
            reinit_long_flag = iU % self.reinit_every == 0
            reinit_short_flag = (jU + 1) % self.reinit_every_grad_m == 0

            if reinit_long_flag:
                iU, iL, iS = iU - 1, iL - 1, iS - 1
            elif reinit_short_flag:
                iU, iS = iU - 1, iS - 1
            else:
                iU = iU - 1

            if self.backward_verbose:
                print(
                    "[Backprop] Running step: ", i + iU, " / U_step: ", iU, " / L_step: ", iL, " / S_step: ", iS, " / C_step: ", iC, "\n", flush=True
                )

            # ! trick
            # self.pfm_dyn.use_midpoint_vel = not (if_trick and (iU == self.uniform_steps - 2))
            # print("use_midpoint_vel:", self.pfm_dyn.use_midpoint_vel)

            start_time = time.time()
            self.one_step_grad(i + iU, iU, iL, iS, reinit_long_flag, reinit_short_flag, mode="f1")
            end_time = time.time()
            if self.backward_verbose:
                print(f"[Timing] Step execution time: {end_time - start_time:.6f} seconds")

            print("[Backprop] Done with step: ", i + iU, " / U_step: ", iU, " / L_step: ", iL, " / S_step: ", iS, " / C_step: ", iC, "\n", flush=True)

            # visualization
            if self.use_visualize_grad:
                self.visualize_gradient(i + iU, iU)

        # ? debug
        # if 50 <= i < 100:
        #     self.pfm_dyn.clear_temporary_grad()
        #     iU, iL, iS = 0, 0, 0
        #     while iU < self.uniform_steps and i + iU < self.total_steps:
        #         jU = iU % self.reinit_every
        #         reinit_long_flag = (iU + 1) % self.reinit_every == 0
        #         reinit_short_flag = (jU + 1) % self.reinit_every_grad_m == 0
        #         self.one_step_grad(i + iU, iU, iL, iS, reinit_long_flag, reinit_short_flag, mode="f2")
        #         if reinit_long_flag:
        #             iU, iL, iS = iU + 1, iL + 1, iS + 1
        #         elif reinit_short_flag:
        #             iU, iS = iU + 1, iS + 1
        #         else:
        #             iU = iU + 1

        # ? debug
        # compute_similarity(self.pfm_dyn.pfm_particle.m_a, self.pfm_dyn.pfm_particle.x_viz, 0, self.uniform_steps)

        # gradient back to the checkpoint
        self.pfm_dyn.load_checkpoint_grad(iC, iU, iL, iS)

        # * Clear the gradient
        self.pfm_dyn.clear_temporary_grad()

        if self.backward_verbose:
            print(f"[Backprop] Done with the backpropagation of checkpoint {iC}\n")

    def forward(self, iter=-1, truncated_steps=1e6):
        """
        iter: int, iteration number for gradient descent
        """
        # * Initialize the scene
        self.init_scene()

        frame_idx = [0]  # for visualization and reference pass
        iC = 0  # checkpoint index

        for iC in range(self.total_steps // self.uniform_steps + 1):
            # * Run several steps of the simulation
            i = iC * self.uniform_steps
            self.several_steps(i, iC, frame_idx, iter, truncated_steps)

            # * Advance the checkpoint index
            iC += 1

    def clear_grad(self):
        # clear the temporary gradient of dynamics
        self.pfm_dyn.clear_temporary_grad()

        # clear the constant gradient of dynamics
        self.pfm_dyn.clear_constant_grad()

        # optimizer
        self.optimizer.zero_grad(self.pfm_dyn.level_set.get_parameter())

    def compute_loss(self, verbose=False):
        # * Compute loss
        self.loss_func.compute_loss(
            param_list=self.pfm_dyn.level_set.get_parameter(),
            verbose=verbose,
            save_path=self.lossdir,
        )

        self.loss_list.append(self.loss_func.loss[None])
        if self.use_visualize_loss and self.use_wandb:
            self.monitor.log({"loss": self.loss_func.loss[None]})

    ############################
    ### Main Simulation Loop ###
    ############################

    def run(self, truncated_steps=1e6):
        # * FORWARD SIMULATION
        if not self.use_gradient_descent:
            print("[START SIMULATION WITHOUT GRADIENT DESCENT]\n")
            self.forward()

        # * BACKWARD OPTIMIZATION
        if self.use_gradient_descent:
            print("[START SIMULATION WITH GRADIENT DESCENT]\n")
            for iter in range(self.N_iters):
                print(f"[Iter] Start iteration {iter}\n")

                # reset the loss first because we apply the intermediate loss
                self.loss_func.reset()

                with ti.ad.Tape(loss=self.loss_func.loss, validation=False):
                    # * forward simulation
                    self.forward(iter=iter, truncated_steps=truncated_steps)

                    # * compute loss
                    self.compute_loss(verbose=True)

                # * gradient descent
                self.optimizer.step(self.pfm_dyn.level_set.get_parameter())

                # * clear the gradient
                self.clear_grad()

                print(f"[Iter] Done with iteration {iter}\n")

            # Visualization
            if self.use_visualize_loss:
                self.visualize_loss()

    def grid_search(self):
        xl = 0.9544210433959961
        xr = 0.9545263051986694
        # k_list = [
        #     # 0.9544210433959961,
        #     0.9545263051986694,
        # ]
        k_list = np.linspace(0.954, 0.956, 10)

        for idx, k in enumerate(k_list):
            print(f"Running with k = {k}")
            self.load_initial_state(k)
            self.loss_func.reset()
            self.forward(iter=idx)
            self.compute_loss(verbose=True)
            print(f"Loss with k = {k}: {self.loss_func.loss[None]}")

        self.visualize_loss()
