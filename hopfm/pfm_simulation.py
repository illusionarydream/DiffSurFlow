import taichi as ti
import numpy as np

from pfm_dynamics import PfmDynamics
from loss_func import LossFunc
from optimizer import *
import init_func

from taichi_utils import *
from mgpcg import *
from io_utils import *

from intp import GridInterpolator
from tensor import *
from mac_field import MacField
from write_vtk import write_particle_vtk, write_grid_vtk

import matplotlib.pyplot as plt
import os
import wandb


@ti.data_oriented
class Simulator:
    def __init__(self, config):
        # Load all config values automatically
        for key, value in config.items():
            setattr(self, key, value)

        # Interval steps between two checkpoints
        self.long_steps = int(np.ceil(np.sqrt(self.total_steps) / (6 * self.reinit_every)) + eps)
        # self.long_steps = 2
        self.short_steps = self.long_steps * ((self.reinit_every - 1) // self.reinit_every_grad_m + 1)
        self.uniform_steps = self.long_steps * self.reinit_every
        self.checkpoint_steps = self.total_steps // self.uniform_steps + 1
        self.steps_shape = (
            self.uniform_steps + 1,
            self.short_steps + 1,
            self.long_steps + 1,
            self.checkpoint_steps + 1,
        )

        # Particle per cell for each axis
        self.particles_per_cell_axis = int(self.particles_per_cell ** (1.0 / self.dim))

        # * ================== START INITIALIZATION ================== * #

        # forward simulation
        self.pfm_dyn = PfmDynamics(
            {
                "dim": self.dim,
                "res": self.res,
                "steps_shape": self.steps_shape,
                # Initialization
                "particles_per_cell": self.particles_per_cell,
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
        self.loss_func = LossFunc()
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
        self.target_size = [int(self.res[0] * self.target_height_size / self.res[1]), self.target_height_size]

        # * Initialize the scene
        self.load_initial_state()

    ############################
    ### Initialization Phase ###
    ############################

    def load_initial_state(self):
        print("[LOAD] Loading the initial state")
        # * set the initial boundary condition
        self.pfm_dyn.pfm_grid.mac_bc.init_constant()

        # * set initial grid velocity field
        init_func.constant_vel_func(self.pfm_dyn.grid_init_u, ti.Vector([0.0, 0.0]))

        # * set initial level set
        self.pfm_dyn.level_set.init_control_params()
        print("[LOAD] Done\n")

    @ti.ad.grad_replaced
    def init_scene(self):
        print("[INIT] Start initialization")
        # * Initialize the levelset variables
        self.pfm_dyn.level_set.init_levelset(self.pfm_dyn.pfm_grid.mac_bc)

        # * Initialize the grid phase
        split_central_vector_with_time(
            self.pfm_dyn.grid_init_u,
            self.pfm_dyn.pfm_grid.mac_u.data[0],
            self.pfm_dyn.pfm_grid.mac_u.data[1],
            t=0,
        )
        copy2D_with_time(self.pfm_dyn.pfm_grid.mac_u.data[0], self.pfm_dyn.pfm_grid.mac_umidprime.data[0], 0, 0)
        copy2D_with_time(self.pfm_dyn.pfm_grid.mac_u.data[1], self.pfm_dyn.pfm_grid.mac_umidprime.data[1], 0, 0)
        self.pfm_dyn.solver.Poisson(
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            u_alpha=self.pfm_dyn.level_set.mac_alpha,
            u_solid=self.pfm_dyn.level_set.mac_usolid,
            pressure=self.pfm_dyn.pfm_grid.mac_p,
            t=0,
        )  # get mac_umidprime

        # * Initialize particles phase
        # init x_c, x0
        self.pfm_dyn.init_particles_pos_uniform(
            self.pfm_dyn.pfm_particle.x_c,
            self.res[0],
            self.particles_per_cell_axis,
            self.protected_region,
            self.pfm_dyn.dist_between_neighbor,
            tU=0,
        )
        copy1D_with_time(self.pfm_dyn.pfm_particle.x_c, self.pfm_dyn.pfm_particle.x0, 0, 0)  # x0 is constant
        # init T_bc0
        self.pfm_dyn.pfm_particle.T_bc0.fill(ti.Matrix.diag(self.dim, 1))
        # init grad_m_b
        self.pfm_dyn.init_particles_imp_grad_m(
            self.pfm_dyn.pfm_particle.x0,
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.pfm_particle.grad_m_b,
            self.pfm_dyn.dx,
            tU=0,  # t for x0 and always 0
            tS=-1,  # tS for grad_m_b
            t_in=0,  # t_in for x0
        )
        # init m_a
        self.pfm_dyn.init_particles_imp(
            self.pfm_dyn.pfm_particle.m_a,
            self.pfm_dyn.pfm_particle.x0,
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.dx,
            tU=0,  # t for x0 and always 0
            tL=-1,  # tL for m_a
            t_in=0,  # t_in for x0
        )

        # * Save the zero-th checkpoint and initialize the whole system
        self.pfm_dyn.save_checkpoint(-1, -1, -1, -1)  # save the zero-th checkpoint

        # * Output the initial state
        if self.use_visualization and not self.use_gradient_descent:
            print("[INIT] Output the initial state")
            self.visualize_forward(frame_idx=-1, iU=0)
        print("[INIT] Done\n")

    @ti.ad.grad_for(init_scene)
    def init_scene_grad(self):
        # ! Only backpropagate the step after intermediate_loss_start
        self.pfm_dyn.level_set.init_levelset_grad()
        return

        if self.backward_verbose:
            print("[Backprop] Running initialization")
        # recover temporary variables
        split_central_vector_with_time(
            self.pfm_dyn.grid_init_u,
            self.pfm_dyn.pfm_grid.mac_u.data[0],
            self.pfm_dyn.pfm_grid.mac_u.data[1],
            t=0,
        )
        copy2D_with_time(self.pfm_dyn.pfm_grid.mac_u.data[0], self.pfm_dyn.pfm_grid.mac_umidprime.data[0], 0, 0)
        copy2D_with_time(self.pfm_dyn.pfm_grid.mac_u.data[1], self.pfm_dyn.pfm_grid.mac_umidprime.data[1], 0, 0)
        self.pfm_dyn.solver.Poisson(
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            u_alpha=self.pfm_dyn.level_set.mac_alpha,
            u_solid=self.pfm_dyn.level_set.mac_usolid,
            pressure=self.pfm_dyn.pfm_grid.mac_p,
            t=0,
        )  # get mac_umidprime

        # m_ckpt.grad -> mac_umidprime.grad
        self.pfm_dyn.init_particles_imp.grad(
            self.pfm_dyn.pfm_particle.m_ckpt,
            self.pfm_dyn.pfm_particle.x0,
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.dx,
            tU=0,  # t for x0 and always 0
            tL=-1,  # tL for m_a
            t_in=0,  # t_in for x0
        )
        #
        # mac_umidprime.grad -> mac_alpha
        self.pfm_dyn.grad_solver.Poisson_grad(
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.pfm_grid.mac_u.data[0],
            self.pfm_dyn.pfm_grid.mac_u.data[1],
            u_alpha=self.pfm_dyn.level_set.mac_alpha,
            u_solid=self.pfm_dyn.level_set.mac_usolid,
            pressure=self.pfm_dyn.pfm_grid.mac_p,
            t=0,
        )
        # mac_alpha or cell_alpha -> phi -> control params
        self.pfm_dyn.level_set.init_levelset_grad()

        # ?debug
        if False:
            np.save(
                "logs/alpha_0.npy",
                {
                    "alpha00": self.pfm_dyn.level_set.mac_alpha[0].data[0].grad.to_numpy(),
                    "alpha01": self.pfm_dyn.level_set.mac_alpha[0].data[1].grad.to_numpy(),
                    "mac_u0": self.pfm_dyn.pfm_grid.mac_umidprime.data[0].grad.to_numpy(),
                    "mac_u1": self.pfm_dyn.pfm_grid.mac_umidprime.data[1].grad.to_numpy(),
                    "w": self.pfm_dyn.grid_final_w.grad.to_numpy(),
                    "phi": self.pfm_dyn.level_set.phi.grad.to_numpy(),
                },
            )
            assert False, "Debugging"

        if self.backward_verbose:
            print("[Backprop] Done with initialization\n")

    ############################
    ### Visualization Phase ###
    ############################

    def visualize_forward(self, frame_idx: int, iU: int):
        # for visualization
        # * output the energy of the frame
        get_central_vector_with_time(
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.grid_u,
            iU,
        )
        u_x_np = self.pfm_dyn.pfm_grid.mac_umidprime.data[0].to_numpy()[iU]
        u_y_np = self.pfm_dyn.pfm_grid.mac_umidprime.data[1].to_numpy()[iU]

        # compute the energy of the frame
        energy = np.sum(u_x_np**2) / ((self.res[0] + 1) * self.pfm_dyn.res[1]) + np.sum(u_y_np**2) / (self.pfm_dyn.res[0] * (self.pfm_dyn.res[1] + 1))
        self.frame_energy[frame_idx] = energy
        np.save(f"{self.energydir}/energy.npy", self.frame_energy)
        print(f"energy of frame {frame_idx} is {energy}")

        # compute vorticity field and particles position
        curl(self.pfm_dyn.grid_u, self.pfm_dyn.grid_w, self.pfm_dyn.dx)
        u_numpy = self.pfm_dyn.grid_u.to_numpy()
        w_numpy = self.pfm_dyn.grid_w.to_numpy()
        x_numpy = self.pfm_dyn.pfm_particle.x_c.to_numpy()[iU]

        # output the vorticity field
        if self.use_save_vorticity:
            w_max, w_min = w_numpy.max(), w_numpy.min()
            write_field(
                w_numpy,
                self.vortdir,
                frame_idx,
                x_numpy / self.pfm_dyn.dx,
                vmin=w_min,
                vmax=w_max,
                plot_particles=self.use_plot_particles,
                dpi=self.dpi_vor,
            )

        # output the particles
        if self.use_save_particles:
            write_particle_vtk(
                x_numpy,
                {"num": self.pfm_dyn.pfm_particle.num, "m": self.pfm_dyn.pfm_particle.m},
                self.particlesdir + "/pfm_particle." + str(frame_idx),
            )

        # output the grid velocity and vorticity
        if self.use_save_grid:
            write_grid_vtk(
                self.pfm_dyn.pfm_grid.res,
                self.pfm_dyn.pfm_grid.dx,
                {"u": self.pfm_dyn.grid_u, "vort": self.pfm_dyn.grid_w},
                self.griddir + "/cell_" + str(frame_idx),
            )
            np.save(
                os.path.join(self.griddir, f"grid_velocity_{frame_idx}.npy"),
                {
                    "u": u_numpy,
                    "vort": w_numpy,
                },
            )
            np.save(
                os.path.join(self.griddir, f"pressure_{frame_idx}.npy"),
                {
                    "p0": self.pfm_dyn.pfm_grid.mac_p.data[0].to_numpy()[iU],
                    "p1": self.pfm_dyn.pfm_grid.mac_p.data[1].to_numpy()[iU],
                    "pmid0": self.pfm_dyn.pfm_grid.mac_pmid.data[0].to_numpy()[iU],
                    "pmid1": self.pfm_dyn.pfm_grid.mac_pmid.data[1].to_numpy()[iU],
                },
            )

        # output the checkpoint: mac velocity
        if self.use_save_ckpt:
            self.pfm_dyn.level_set.save_ckpts(
                os.path.join(self.ckptdir, f"ckpt_{frame_idx}.npz"),
            )

        # output the phi (SDF) field
        if self.use_save_phi:
            self.pfm_dyn.level_set.save_phi(
                os.path.join(self.phidir, f"phi_{frame_idx}.npy"),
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
        # plt.show()
        plt.savefig(os.path.join(self.lossdir, "loss.png"))

    def visualize_gradient(self, i: int, iU: int):

        if i % self.visualize_every == 0:
            np.save(
                os.path.join(self.backdir, f"mac_grad_{i}.npy"),
                {
                    "mac_umidprime0": self.pfm_dyn.pfm_grid.mac_umidprime.data[0].grad.to_numpy()[iU],
                    "mac_umidprime1": self.pfm_dyn.pfm_grid.mac_umidprime.data[1].grad.to_numpy()[iU],
                    "mac_umid0": self.pfm_dyn.pfm_grid.mac_umid.data[0].grad.to_numpy()[iU],
                    "mac_umid1": self.pfm_dyn.pfm_grid.mac_umid.data[1].grad.to_numpy()[iU],
                    "mac_uprime0": self.pfm_dyn.pfm_grid.mac_uprime.data[0].grad.to_numpy()[iU],
                    "mac_uprime1": self.pfm_dyn.pfm_grid.mac_uprime.data[1].grad.to_numpy()[iU],
                    "mac_u0": self.pfm_dyn.pfm_grid.mac_u.data[0].grad.to_numpy()[iU],
                    "mac_u1": self.pfm_dyn.pfm_grid.mac_u.data[1].grad.to_numpy()[iU],
                    "mac_alpha0": self.pfm_dyn.level_set.mac_alpha[0].data[0].grad.to_numpy()[iU],
                    "mac_alpha1": self.pfm_dyn.level_set.mac_alpha[0].data[1].grad.to_numpy()[iU],
                },
            )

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

        # * Determine dt by CFL condition
        self.pfm_dyn.curr_dt[iU] = self.fixed_dt
        if self.use_CFL:
            self.pfm_dyn.calc_max_speed(iU)
            self.pfm_dyn.curr_dt[iU] = self.CFL * self.pfm_dyn.dx / self.pfm_dyn.max_speed[iU]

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

        # * Main loss step: compute intermediate loss
        if self.use_intermediate_loss and i % self.intermediate_loss_every == 0 and i > self.intermediate_loss_start:
            self.pfm_dyn.compute_intermediate_loss(iU, self.loss_func)

    def one_step_grad(self, i: int, iU: int, iL: int, iS: int, reinit_long_flag: bool, reinit_short_flag: bool):
        """
        gradient of iU + 1 -> gradient of iU
        """
        if self.use_intermediate_loss and i % self.intermediate_loss_every == 0 and i > self.intermediate_loss_start:
            self.pfm_dyn.compute_intermediate_loss_grad(iU, self.loss_func)

        self.pfm_dyn.advection_grad(self.pfm_dyn.curr_dt[iU], iU, reinit_long_flag, reinit_short_flag)

        if reinit_long_flag:
            self.pfm_dyn.reinit_long_map_grad(iU, iL, iS)
        elif reinit_short_flag:
            self.pfm_dyn.reinit_short_map_grad(iU, iS)

        self.pfm_dyn.particle_to_grid_grad(iU, iL, iS)

    @ti.ad.grad_replaced
    def several_steps(self, i: int, iC: int, frame_idx: list, iter: int):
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
    def several_steps_grad(self, i: int, iC: int, frame_idx: list, iter: int):
        # ! Only backpropagate the step after intermediate_loss_start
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

        # the iU actually should be iU - 1.
        while iU - 1 > 0:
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

            start_time = time.time()
            self.one_step_grad(i + iU, iU, iL, iS, reinit_long_flag, reinit_short_flag)
            end_time = time.time()
            if self.backward_verbose:
                print(f"[Timing] Step execution time: {end_time - start_time:.6f} seconds")

            print("[Backprop] Done with step: ", i + iU, " / U_step: ", iU, " / L_step: ", iL, " / S_step: ", iS, " / C_step: ", iC, "\n", flush=True)

            # visualization
            if self.use_visualize_grad:
                self.visualize_gradient(i + iU, iU)

        # gradient back to the checkpoint
        self.pfm_dyn.load_checkpoint_grad(iC, iU, iL, iS)

        # * Clear the gradient
        self.pfm_dyn.clear_temporary_grad()

        if self.backward_verbose:
            print(f"[Backprop] Done with the backpropagation of checkpoint {iC}\n")

    def forward(self, iter=-1):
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
            self.several_steps(i, iC, frame_idx, iter)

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

    def run(self):
        # * FORWARD SIMULATION
        if not self.use_gradient_descent:
            print("[START SIMULATION WITHOUT GRADIENT DESCENT]\n")
            self.forward()

        # * BACKWARD OPTIMIZATION
        if self.use_gradient_descent:
            print("[START SIMULATION WITH GRADIENT DESCENT]\n")
            for iter in range(self.N_iters):
                print(f"[Iter] Start iteration {iter}\n")

                with ti.ad.Tape(loss=self.loss_func.loss, validation=False):
                    # reset the loss first because we apply the intermediate loss
                    self.loss_func.reset()

                    # * forward simulation
                    self.forward(iter=iter)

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
