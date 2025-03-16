import taichi as ti
import numpy as np

from pfm_dynamics import PfmDynamics
from loss_func import LossFunc
import init_func

from taichi_utils import *
from mgpcg import *
from io_utils import *

from intp import GridInterpolator
from tensor import *
from mac_field import MacField
from write_vtk import write_particle_vtk, write_grid_vtk

import matplotlib.pyplot as plt
from colorama import Fore, Style, init
import os


@ti.data_oriented
class Simulator:
    def __init__(self, config):
        # Load all config values automatically
        for key, value in config.items():
            setattr(self, key, value)

        # Derived attributes
        self.long_total_steps = (self.total_steps - 1) // self.reinit_every + 1
        self.short_total_steps = self.long_total_steps * ((self.reinit_every - 1) // self.reinit_every_grad_m + 1)
        self.total_steps_shape = (
            self.total_steps + 1,
            self.short_total_steps + 1,
            self.long_total_steps + 1,
        )

        # Additional computed values
        self.min_particles_per_cell = int(self.particles_per_cell * self.min_particles_per_cell_ratio)
        self.max_particles_per_cell = int(self.particles_per_cell * self.max_particles_per_cell_ratio)
        self.particles_per_cell_axis = int(self.particles_per_cell ** (1.0 / self.dim))

        # * ================== START INITIALIZATION ================== * #

        # forward simulation
        self.pfm_dyn = PfmDynamics(
            {
                "dim": self.dim,
                "res": self.res,
                "steps_shape": self.total_steps_shape,
                # Initialization
                "particles_per_cell": self.particles_per_cell,
                "total_particles_num_ratio": self.total_particles_num_ratio,
                "cell_max_particle_num_ratio": self.cell_max_particle_num_ratio,
                "particles_per_cell_axis": self.particles_per_cell_axis,
                # Methods
                "use_gradient_descent": self.use_gradient_descent,
                "use_midpoint_vel": self.use_midpoint_vel,
                "use_APIC": self.use_APIC,
                "use_grad_T": self.use_grad_T,
            }
        )
        self.pfm_dyn.pfm_grid.norm_scale[0] = (self.res[0] + 1) * self.res[1] * self.norm_scale
        self.pfm_dyn.pfm_grid.norm_scale[1] = self.res[0] * (self.res[1] + 1) * self.norm_scale

        # backward optimization
        self.itr_loss = np.zeros(self.N_iters)
        self.loss_func = LossFunc()

        # frame index for visualization
        self.frame_energy = np.zeros(self.total_frames + 1)
        self.w_min = 0
        self.w_max = 0

        # * Initialize the scene
        self.load_initial_state()

    ############################
    ### Initialization Phase ###
    ############################

    def load_initial_state(self):
        """
        load the mac_u and smoke from the initial state, thus the mac_u is the initial optimized state.
        """
        print("[LOAD] Loading the initial state")
        if self.from_frame <= 0:
            print("[LOAD] Set the initial state")
            # set init_m
            init_func.leapfrog_vel_func(self.pfm_dyn.grid_u, self.pfm_dyn.pfm_grid.ctr_X)
            split_central_vector(self.pfm_dyn.grid_u, self.pfm_dyn.pfm_grid.mac_u.data[0], self.pfm_dyn.pfm_grid.mac_u.data[1])
            # initialize smoke
            init_func.stripe_func(self.pfm_dyn.smoke, self.pfm_dyn.pfm_grid.ctr_X, 0.25, 0.48)
        else:
            print("[LOAD] Load the initial state from checkpoint")
            self.pfm_dyn.pfm_grid.mac_u.data[0].from_numpy(np.load(os.path.join(self.ckptdir, "vel_x_numpy_" + str(self.from_frame) + ".npy")))
            self.pfm_dyn.pfm_grid.mac_u.data[1].from_numpy(np.load(os.path.join(self.ckptdir, "vel_y_numpy_" + str(self.from_frame) + ".npy")))
            self.pfm_dyn.smoke.from_numpy(np.load(os.path.join(self.ckptdir, "smoke_numpy_" + str(self.from_frame) + ".npy")))
        print("[LOAD] Done\n")

    @ti.ad.grad_replaced
    def init_scene(self):
        print("[INIT] Start initialization")
        # * Initialize the grid phase
        copy_to(self.pfm_dyn.pfm_grid.mac_u.data[0], self.pfm_dyn.pfm_grid.mac_umidprime.data[0])
        copy_to(self.pfm_dyn.pfm_grid.mac_u.data[1], self.pfm_dyn.pfm_grid.mac_umidprime.data[1])
        self.pfm_dyn.solver.Poisson(self.pfm_dyn.pfm_grid.mac_umidprime.data[0], self.pfm_dyn.pfm_grid.mac_umidprime.data[1])

        # * Initialize particles phase
        # init x
        self.pfm_dyn.init_particles_pos_uniform(
            self.pfm_dyn.pfm_particle.x,
            self.pfm_dyn.pfm_grid.ctr_X,
            self.res[0],
            self.particles_per_cell,
            self.pfm_dyn.dx,
            self.particles_per_cell_axis,
            self.pfm_dyn.dist_between_neighbor,
            0,
        )
        copy_from_with_time(self.pfm_dyn.pfm_particle.x, self.pfm_dyn.pfm_particle.x0, 0)
        # init T_ab, T_bc, T_bc0
        fill_with_time2D(self.pfm_dyn.pfm_particle.T_ab, ti.Matrix.diag(self.dim, 1), 0)
        fill_with_time2D(self.pfm_dyn.pfm_particle.T_bc, ti.Matrix.diag(self.dim, 1), 0)
        self.pfm_dyn.pfm_particle.T_bc0.fill(ti.Matrix.diag(self.dim, 1))
        # init grad_m_b
        self.pfm_dyn.init_particles_imp_grad_m_at_long_reinit(
            self.pfm_dyn.pfm_particle.x0,
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.pfm_particle.grad_m_b,
            self.pfm_dyn.dx,
            0,
            -1,
        )
        # init m_a
        self.pfm_dyn.init_particles_imp(
            self.pfm_dyn.pfm_particle.m_a,
            self.pfm_dyn.pfm_particle.x0,
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.dx,
            -1,
        )

        # * Output the initial state
        curl(self.pfm_dyn.grid_u, self.pfm_dyn.grid_w, self.pfm_dyn.dx)
        w_numpy = self.pfm_dyn.grid_w.to_numpy()
        self.w_max = max(np.abs(w_numpy.max()), np.abs(w_numpy.min()))
        self.w_min = -1 * self.w_max
        if self.use_visualization:
            print("[INIT] Output the initial state")
            self.visualize_forward(self.from_frame, 0)

        print("[INIT] Done\n")

    @ti.ad.grad_for(init_scene)
    def init_scene_grad(self, from_frame=0):
        if self.backward_verbose:
            print("[Backprop] Running initialization")
        # m_a0 -> mac_umidprime
        self.pfm_dyn.init_particles_imp.grad(
            self.pfm_dyn.pfm_particle.m_a,
            self.pfm_dyn.pfm_particle.x0,
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.dx,
            -1,
        )

        # mac_umidprime -> mac_u
        self.pfm_dyn.grad_solver.Poisson_grad(
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.pfm_grid.mac_u.data[0],
            self.pfm_dyn.pfm_grid.mac_u.data[1],
        )
        if self.backward_verbose:
            print("[Backprop] Done with initialization\n")

    ############################
    ### Visualization Phase ###
    ############################

    def visualize_forward(self, frame_idx, i: int):
        # for visualization
        # * output the energy of the frame
        get_central_vector(
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.grid_u,
        )
        u_x_np = self.pfm_dyn.pfm_grid.mac_umidprime.data[0].to_numpy()
        u_y_np = self.pfm_dyn.pfm_grid.mac_umidprime.data[1].to_numpy()
        energy = np.sum(u_x_np**2) / ((self.res[0] + 1) * self.pfm_dyn.res[1]) + np.sum(u_y_np**2) / (self.pfm_dyn.res[0] * (self.pfm_dyn.res[1] + 1))
        self.frame_energy[frame_idx] = energy
        np.save(f"{self.energydir}/energy.npy", self.frame_energy)
        print(f"energy of frame {frame_idx} is {energy}")

        # compute vorticity field and particles position
        curl(self.pfm_dyn.grid_u, self.pfm_dyn.grid_w, self.pfm_dyn.dx)
        w_numpy = self.pfm_dyn.grid_w.to_numpy()
        x_numpy = self.pfm_dyn.pfm_particle.x.to_numpy()

        # output the vorticity field
        if self.use_save_vorticity:
            write_field(
                w_numpy,
                self.vortdir,
                frame_idx,
                x_numpy[i] / self.pfm_dyn.dx,
                vmin=self.w_min,
                vmax=self.w_max,
                plot_particles=self.use_plot_particles,
                dpi=self.dpi_vor,
            )

        # output the particles
        if self.use_save_particles:
            write_particle_vtk(
                x_numpy[i],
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

        # output the checkpoint: mac velocity and smoke
        if frame_idx % self.ckpt_every == 0 and self.use_save_ckpt:
            np.save(
                os.path.join(self.ckptdir, "vel_x_numpy_" + str(frame_idx)),
                self.pfm_dyn.pfm_grid.mac_umidprime.data[0].to_numpy(),
            )
            np.save(
                os.path.join(self.ckptdir, "vel_y_numpy_" + str(frame_idx)),
                self.pfm_dyn.pfm_grid.mac_umidprime.data[1].to_numpy(),
            )
            # np.save(os.path.join(self.ckptdir, "smoke_numpy_" + str(frame_idx)), smoke.to_numpy())

    def visualize_loss(self):
        plt.figure()
        plt.plot(self.itr_loss, label="Loss")
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        plt.title("Loss over Iterations")
        plt.legend()
        plt.show()

    def visualize_backward(self, itr):
        # for visualization
        # * output the energy of the frame
        get_central_vector(
            self.pfm_dyn.pfm_grid.mac_u.data[0],
            self.pfm_dyn.pfm_grid.mac_u.data[1],
            self.pfm_dyn.grid_u,
        )

        # compute vorticity field and particles position
        curl(self.pfm_dyn.grid_u, self.pfm_dyn.grid_w, self.pfm_dyn.dx)
        w_numpy = self.pfm_dyn.grid_w.to_numpy()
        x_numpy = self.pfm_dyn.pfm_particle.x.to_numpy()

        # output the vorticity field
        write_field(
            w_numpy,
            self.backdir,
            itr,
            x_numpy[0] / self.pfm_dyn.dx,
            vmin=self.w_min,
            vmax=self.w_max,
            plot_particles=self.use_plot_particles,
            dpi=self.dpi_vor,
        )

    def visualize_debug(self, i, iL, iS):

        print(Fore.BLUE + "[Visualize] Start with debug\n")
        # output grid variables
        x_range = range(61, 64)
        y_range = range(100, 103)
        print("mac_u")
        for x in x_range:
            for y in y_range:
                print(f"mac_ux[{x}, {y}]: {self.pfm_dyn.pfm_grid.mac_u.data[0].grad[x, y]}")
                print(f"mac_uy[{x}, {y}]: {self.pfm_dyn.pfm_grid.mac_u.data[1].grad[x, y]}")

        print("mac_uprime")
        for x in x_range:
            for y in y_range:
                print(f"mac_uprimex[{x}, {y}]: {self.pfm_dyn.pfm_grid.mac_uprime.data[0].grad[x, y]}")
                print(f"mac_uprimey[{x}, {y}]: {self.pfm_dyn.pfm_grid.mac_uprime.data[1].grad[x, y]}")

        print("mac_umid")
        for x in x_range:
            for y in y_range:
                print(f"mac_umidx[{x}, {y}]: {self.pfm_dyn.pfm_grid.mac_umid.data[0].grad[x, y]}")
                print(f"mac_umidy[{x}, {y}]: {self.pfm_dyn.pfm_grid.mac_umid.data[1].grad[x, y]}")

        print("mac_umidprime")
        for x in x_range:
            for y in y_range:
                print(f"mac_umidprimex[{x}, {y}]: {self.pfm_dyn.pfm_grid.mac_umidprime.data[0].grad[x, y]}")
                print(f"mac_umidprimey[{x}, {y}]: {self.pfm_dyn.pfm_grid.mac_umidprime.data[1].grad[x, y]}")

        print("[Visualize] Done with debug\n" + Style.RESET_ALL)

    ############################
    ### Simulation Phase ###
    ############################

    @ti.ad.grad_replaced
    def one_step(self, i: int, iL: int, iS: int, reinit_long_flag: bool, reinit_short_flag: bool):
        """
        One step of the complete simulation.

        Parameters:
        i (int): The current global step number.
        """
        # * P2G: Particle to Grid
        self.pfm_dyn.particle_to_grid(i, iL, iS)

        # * Determine dt by CFL condition
        self.pfm_dyn.calc_max_speed()
        curr_dt = self.CFL * self.pfm_dyn.dx / self.pfm_dyn.max_speed[None]

        # * Reinitialize long&short flow map
        # reinitialize long flow map if j == 0:
        if reinit_long_flag:
            if self.forward_verbose:
                print("[Simulate] Reinitializing the flow map")
            self.pfm_dyn.reinit_long_map(i, iL, iS)
            if self.forward_verbose:
                print(f"reinit long-distance mapping at step {i}")
        # reinitialize short flow map
        elif reinit_short_flag:
            self.pfm_dyn.reinit_short_map(i, iS)
            if self.forward_verbose:
                print(f"reinit short-distance mapping at step {i}")

        # * Main simulation step: Advection => P2G => Poisson => G2P(Reinitialization).
        self.pfm_dyn.advection(curr_dt, i, reinit_long_flag, reinit_short_flag)
        # advect_smoke(init_smoke, smoke, psi_x_grid, psi_y_grid, dx)

    @ti.ad.grad_for(one_step)
    def one_step_grad(self, i: int, iL: int, iS: int, reinit_long_flag: bool, reinit_short_flag: bool):
        if self.backward_verbose:
            print("[Backprop] Running step: ", i, flush=True)
        start_time = time.time()

        # Recover the numerical value of the temporary variables
        self.pfm_dyn.particle_to_grid(i, iL, iS)
        self.pfm_dyn.calc_max_speed()
        curr_dt = self.CFL * self.pfm_dyn.dx / self.pfm_dyn.max_speed[None]
        if reinit_long_flag:
            self.pfm_dyn.reinit_long_map(i, iL, iS)
        elif reinit_short_flag:
            self.pfm_dyn.reinit_short_map(i, iS)
        self.pfm_dyn.advection(curr_dt, i, reinit_long_flag, reinit_short_flag)
        if self.backward_verbose:
            print("[Backprop] Recovered the numerical value of the temporary variables")

        # Backpropagate the loss
        self.pfm_dyn.advection_grad(curr_dt, i, reinit_long_flag, reinit_short_flag)
        if reinit_short_flag:
            self.pfm_dyn.reinit_short_map_grad(i, iS)
        if reinit_long_flag:
            self.pfm_dyn.reinit_long_map_grad(i, iL, iS)

        self.pfm_dyn.particle_to_grid_grad(i, iL, iS)
        if self.backward_verbose:
            print("[Backprop] Backpropagated the loss")

        # clear temporary variables grad
        # self.pfm_dyn.clear_grad()

        # ? Debug visualization
        if self.use_visualize_grad_debug:
            self.visualize_debug(i, iL, iS)

        end_time = time.time()
        step_time = end_time - start_time
        if self.backward_verbose:
            print(f"[Timing] Step gradient computation time: {step_time:.6f} seconds")

        print("[Backprop] Done with step: ", i, "\n", flush=True)

    def forward(self):
        # * Initialize the scene
        self.init_scene()

        frame_idx = 0  # for visualization
        iL, iS = 0, 0  # long map reinit cumulated steps, short map reinit cumulated steps
        for i in range(self.total_steps):

            # * Run one step of the simulation
            j = i % self.reinit_every
            reinit_long_flag = (i + 1) % self.reinit_every == 0
            reinit_short_flag = (j + 1) % self.reinit_every_grad_m == 0
            if self.forward_verbose:
                print("[Simulate] Running step: ", i, " / substep: ", j)

            start_time = time.time()
            self.one_step(i, iL, iS, reinit_long_flag, reinit_short_flag)
            end_time = time.time()
            step_time = end_time - start_time
            if self.forward_verbose:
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
            if frame_idx >= self.from_frame and frame_idx < self.total_frames and i % self.visualize_every == 0 and self.use_visualization:
                frame_idx += 1
                self.visualize_forward(frame_idx, i)
                print("[Visualize] Output frame: ", frame_idx, "\n", flush=True)

    @ti.kernel
    def gradient_descent(self, u0: ti.template(), lr: ti.f32):
        for i, j in u0:
            u0[i, j] -= lr * u0.grad[i, j]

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
                    # * forward simulation
                    self.forward()

                    # * compute loss
                    self.loss_func.reset()
                    self.loss_func.compute(
                        self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
                        self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
                    )

                self.itr_loss[iter] = self.loss_func.loss[None]
                print(f"[Loss] get the {iter}-th loss: {self.loss_func.loss[None]}")

                # gradient descent
                self.gradient_descent(self.pfm_dyn.pfm_grid.mac_u.data[0], self.learning_rate)
                self.gradient_descent(self.pfm_dyn.pfm_grid.mac_u.data[1], self.learning_rate)

                if self.use_visualize_grad:
                    self.visualize_backward(iter)

                print(f"[Iter] Done with iteration {iter}\n")

            # Visualization
            if self.use_visualize_loss:
                self.visualize_loss()
