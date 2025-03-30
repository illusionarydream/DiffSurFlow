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

        # backward optimization
        self.itr_loss = np.zeros(self.N_iters)
        self.loss_func = LossFunc()
        self.optimizer = AdamOptimizer(
            dim=1,
            res=self.pfm_dyn.pfm_grid.mac_bc.control_shape,
            lr=self.learning_rate,
            beta1=0.5,
        )
        self.monitor = None
        if self.use_wandb:
            self.monitor = wandb.init(
                project="DiffPFM_Wind",
                name=self.exp_name,
                config=config,
            )

        # visualization
        self.frame_energy = np.zeros(self.total_frames + 1)
        self.target_size = [int(self.res[0] * self.target_height_size / self.res[1]), self.target_height_size]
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
            # * set the initial boundary condition
            # self.pfm_dyn.pfm_grid.mac_bc.init_constant()
            self.pfm_dyn.pfm_grid.mac_bc.init_control_params()
            # self.pfm_dyn.pfm_grid.mac_bc.load_ckpts("logs/wind-256x256-square/checkpoints/control_params_39.npy")

            # * set initial grid velocity field
            init_func.zero_vel_func(self.pfm_dyn.grid_init_u)
            # init_func.leapfrog_vel_func(self.pfm_dyn.grid_init_u, self.pfm_dyn.pfm_grid.ctr_X)

            # * initialize smoke
            # init_func.sphere_func(
            #     self.pfm_dyn.init_smoke,
            #     self.pfm_dyn.pfm_grid.ctr_X,
            #     center=ti.Vector([0.5, 0.5]),
            #     radius=0.2,
            # )  # set as a sphere
            init_func.ellipse_func(
                self.pfm_dyn.init_smoke,
                self.pfm_dyn.pfm_grid.ctr_X,
                center=ti.Vector([0.5, 0.5]),
                radius_x=0.4,
                radius_y=0.1,
            )
            # set the target smoke field
            # init_func.ellipse_func(
            #     self.pfm_dyn.target_smoke,
            #     self.pfm_dyn.pfm_grid.ctr_X,
            #     center=ti.Vector([0.5, 0.5]),
            #     radius_x=0.1,
            #     radius_y=0.4,
            # )
            init_func.square_func(
                self.pfm_dyn.target_smoke,
                self.pfm_dyn.pfm_grid.ctr_X,
                center=ti.Vector([0.5, 0.5]),
                size_x=0.5,
                size_y=0.3,
            )
            # init_func.two_sphere_func(
            #     self.pfm_dyn.target_smoke,
            #     self.pfm_dyn.pfm_grid.ctr_X,
            #     center1=ti.Vector([0.5, 0.3]),
            #     center2=ti.Vector([0.5, 0.7]),
            #     radius=0.1414,
            # )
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
        # set the boundary goal velocity field
        self.pfm_dyn.pfm_grid.mac_bc.init_cosine()
        init_func.boundary_vel_func(
            self.pfm_dyn.wind_u,
            self.pfm_dyn.wind_mask,
            self.pfm_dyn.pfm_grid.ctr_X,
            self.pfm_dyn.pfm_grid.mac_bc,
            soft_size=0.2,
        )  # apply boundary condition to grid_init_u, get a much smoother velocity field
        split_central_vector(
            self.pfm_dyn.wind_u,
            self.pfm_dyn.pfm_grid.mac_ugoal.data[0],
            self.pfm_dyn.pfm_grid.mac_ugoal.data[1],
        )
        split_central_vector(
            self.pfm_dyn.wind_mask,
            self.pfm_dyn.pfm_grid.mac_umask.data[0],
            self.pfm_dyn.pfm_grid.mac_umask.data[1],
        )
        # set the initial velocity field
        split_central_vector(
            self.pfm_dyn.grid_init_u,
            self.pfm_dyn.pfm_grid.mac_u.data[0],
            self.pfm_dyn.pfm_grid.mac_u.data[1],
        )  # grid_init_u -> mac_u
        copy_to(self.pfm_dyn.pfm_grid.mac_u.data[0], self.pfm_dyn.pfm_grid.mac_umidprime.data[0])
        copy_to(self.pfm_dyn.pfm_grid.mac_u.data[1], self.pfm_dyn.pfm_grid.mac_umidprime.data[1])
        self.pfm_dyn.solver.Poisson(
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            u_bc=self.pfm_dyn.pfm_grid.mac_bc,
        )  # get mac_umidprime
        get_central_vector(
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.grid_u,
        )  # visualize div-free velo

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

        # * Initialize the smoke field
        copy2D_to_with_time(self.pfm_dyn.init_smoke, self.pfm_dyn.smoke, 0)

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

        # * Optimize initial velocity
        # recover the temporary variables
        # split_central_vector(self.pfm_dyn.grid_init_u, self.pfm_dyn.pfm_grid.mac_u.data[0], self.pfm_dyn.pfm_grid.mac_u.data[1])  # get mac_u
        # copy_to(self.pfm_dyn.pfm_grid.mac_u.data[0], self.pfm_dyn.pfm_grid.mac_umidprime.data[0])
        # copy_to(self.pfm_dyn.pfm_grid.mac_u.data[1], self.pfm_dyn.pfm_grid.mac_umidprime.data[1])
        # self.pfm_dyn.solver.Poisson(
        #     self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
        #     self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
        #     u_bc=self.pfm_dyn.pfm_grid.mac_bc,
        # )  # get mac_umidprime

        # m_a0 -> mac_umidprime
        # self.pfm_dyn.init_particles_imp.grad(
        #     self.pfm_dyn.pfm_particle.m_a,
        #     self.pfm_dyn.pfm_particle.x0,
        #     self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
        #     self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
        #     self.pfm_dyn.dx,
        #     -1,
        # )

        # mac_umidprime -> mac_u, mac_bc
        # self.pfm_dyn.grad_solver.Poisson_grad(
        #     self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
        #     self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
        #     self.pfm_dyn.pfm_grid.mac_u.data[0],
        #     self.pfm_dyn.pfm_grid.mac_u.data[1],
        #     self.pfm_dyn.pfm_grid.mac_bc,
        # )  # ! mac_bc is the optimize variable

        # mac_u -> grid_init_u
        # split_central_vector.grad(
        #     self.pfm_dyn.grid_init_u,
        #     self.pfm_dyn.pfm_grid.mac_u.data[0],
        #     self.pfm_dyn.pfm_grid.mac_u.data[1],
        # )

        # mac_ugoal -> wind_u
        split_central_vector.grad(
            self.pfm_dyn.wind_u,
            self.pfm_dyn.pfm_grid.mac_ugoal.data[0],
            self.pfm_dyn.pfm_grid.mac_ugoal.data[1],
        )

        # wind_u -> mac_bc
        init_func.boundary_vel_func.grad(
            self.pfm_dyn.wind_u,
            self.pfm_dyn.wind_mask,
            self.pfm_dyn.pfm_grid.ctr_X,
            self.pfm_dyn.pfm_grid.mac_bc,
            soft_size=0.2,
        )

        # mac_bc -> ux_init, uy_init
        self.pfm_dyn.pfm_grid.mac_bc.init_cosine.grad()

        # * Optimize initial smoke position
        # copy2D_to_with_time.grad(self.pfm_dyn.init_smoke, self.pfm_dyn.smoke, 0)

        # # init_smoke -> init_smoke_pos
        # init_func.sphere_func.grad(
        #     self.pfm_dyn.init_smoke,
        #     self.pfm_dyn.pfm_grid.ctr_X,
        #     center=self.pfm_dyn.init_smoke_pos,
        #     radius=0.2,
        # )

        if self.backward_verbose:
            print("[Backprop] Done with initialization\n")

    ############################
    ### Visualization Phase ###
    ############################

    @ti.ad.grad_replaced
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
        u_numpy = self.pfm_dyn.grid_u.to_numpy()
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
            # write_image2D(
            #     u_numpy,
            #     self.griddir,
            #     frame_idx,
            #     target_size=self.target_size,
            # )
            np.save(
                os.path.join(self.griddir, f"grid_velocity_{frame_idx}.npy"),
                {"u": u_numpy, "vort": w_numpy},
            )

        # output the checkpoint: mac velocity
        if self.use_save_ckpt:
            # np.save(
            #     os.path.join(self.ckptdir, "vel_x_numpy_" + str(frame_idx)),
            #     self.pfm_dyn.pfm_grid.mac_umidprime.data[0].to_numpy(),
            # )
            # np.save(
            #     os.path.join(self.ckptdir, "vel_y_numpy_" + str(frame_idx)),
            #     self.pfm_dyn.pfm_grid.mac_umidprime.data[1].to_numpy(),
            # )
            self.pfm_dyn.pfm_grid.mac_bc.save_ckpts(
                os.path.join(self.ckptdir, "control_params_" + str(frame_idx) + ".npy"),
            )

        # output the smoke field
        if self.use_save_smoke:
            smoke_np = self.pfm_dyn.smoke.to_numpy()
            target_smoke_np = self.pfm_dyn.target_smoke.to_numpy() / 8
            output_smoke = smoke_np + target_smoke_np
            # output_smoke = smoke_np
            write_image3D(
                output_smoke[i],
                self.smokedir,
                frame_idx,
                target_size=self.target_size,
            )

        if self.use_gradient_descent:
            print("[Visualize] Output Iteration: ", frame_idx, "\n", flush=True)
        else:
            print("[Visualize] Output frame: ", frame_idx, "\n", flush=True)

    @ti.ad.grad_for(visualize_forward)
    def visualize_forward_grad(self, frame_idx, i: int):
        pass

    def visualize_loss(self):
        plt.figure()
        plt.plot(self.itr_loss, label="Loss")
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        plt.title("Loss over Iterations")
        plt.legend()
        # plt.show()
        plt.savefig(os.path.join(self.lossdir, "loss.png"))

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

        if i % self.visualize_every == 0:
            # grid_u <- u_grad_x, u_grad_y
            get_central_vector(
                self.pfm_dyn.pfm_grid.mac_uprime.data[0].grad,
                self.pfm_dyn.pfm_grid.mac_uprime.data[1].grad,
                self.pfm_dyn.grid_u,
            )
            uprime_numpy = self.pfm_dyn.grid_u.to_numpy()

            get_central_vector(
                self.pfm_dyn.pfm_grid.mac_u.data[0].grad,
                self.pfm_dyn.pfm_grid.mac_u.data[1].grad,
                self.pfm_dyn.grid_u,
            )
            u_numpy = self.pfm_dyn.grid_u.to_numpy()

            # save grid_u
            np.save(
                os.path.join(self.backdir, f"mac_u_grad_{i}.npy"),
                {"u_prime_grad": uprime_numpy, "u_grad": u_numpy},
            )

            # save mac_uprime.data[0/1].grad
            np.save(
                os.path.join(self.backdir, f"mac_uprime_gradx_{i}.npy"),
                self.pfm_dyn.pfm_grid.mac_uprime.data[0].grad.to_numpy(),
            )
            np.save(
                os.path.join(self.backdir, f"mac_uprime_grady_{i}.npy"),
                self.pfm_dyn.pfm_grid.mac_uprime.data[1].grad.to_numpy(),
            )

            print(f"[Debug] Output gradient of frame {i}.\n")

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
        curr_dt = self.fixed_dt
        if self.use_CFL:
            self.pfm_dyn.calc_max_speed()
            curr_dt = self.CFL * self.pfm_dyn.dx / self.pfm_dyn.max_speed[None]
            # print(f"[CFL] Current dt: {curr_dt}")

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

        # * Advect smoke
        self.pfm_dyn.advection_smoke(curr_dt, i)

        # * Main simulation step: Advection => P2G => Poisson => G2P(Reinitialization).
        self.pfm_dyn.advection(curr_dt, i, reinit_long_flag, reinit_short_flag)

    @ti.ad.grad_for(one_step)
    def one_step_grad(self, i: int, iL: int, iS: int, reinit_long_flag: bool, reinit_short_flag: bool):
        if self.backward_verbose:
            print("[Backprop] Running step: ", i, flush=True)
        start_time = time.time()

        # Recover the numerical value of the temporary variables
        self.pfm_dyn.particle_to_grid(i, iL, iS)
        curr_dt = self.fixed_dt
        if self.use_CFL:
            self.pfm_dyn.calc_max_speed()
            curr_dt = self.CFL * self.pfm_dyn.dx / self.pfm_dyn.max_speed[None]
        if reinit_long_flag:
            self.pfm_dyn.reinit_long_map(i, iL, iS)
        elif reinit_short_flag:
            self.pfm_dyn.reinit_short_map(i, iS)
        self.pfm_dyn.advection_smoke(curr_dt, i)
        self.pfm_dyn.advection(curr_dt, i, reinit_long_flag, reinit_short_flag)
        if self.backward_verbose:
            print("[Backprop] Recovered the numerical value of the temporary variables")

        # Backpropagate the loss
        self.pfm_dyn.advection_grad(curr_dt, i, reinit_long_flag, reinit_short_flag)
        self.pfm_dyn.advection_smoke_grad(curr_dt, i)

        if reinit_long_flag:
            self.pfm_dyn.reinit_long_map_grad(i, iL, iS)
        elif reinit_short_flag:
            self.pfm_dyn.reinit_short_map_grad(i, iS)

        self.pfm_dyn.particle_to_grid_grad(i, iL, iS)
        if self.backward_verbose:
            print("[Backprop] Backpropagated the loss")

        # ? Debug visualization
        if self.use_visualize_grad_debug:
            self.visualize_debug(i, iL, iS)

        # clear temporary variables grad
        self.pfm_dyn.clear_temporary_grad()

        end_time = time.time()
        step_time = end_time - start_time
        if self.backward_verbose:
            print(f"[Timing] Step gradient computation time: {step_time:.6f} seconds")

        print("[Backprop] Done with step: ", i, "\n", flush=True)

    def forward(self, iter=-1):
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
            elif reinit_short_flag:
                iS += 1

            # * Visualization
            # Gradient descent mode: only output the last frame
            if self.use_gradient_descent and self.use_visualization and i == self.total_steps - 1:
                self.visualize_forward(iter, i)
            # Normal mode: output every visualize_every frames
            if (
                frame_idx >= self.from_frame
                and frame_idx < self.total_frames
                and i % self.visualize_every == 0
                and self.use_visualization
                and not self.use_gradient_descent
            ):
                frame_idx += 1
                self.visualize_forward(frame_idx, i)

    def clear_grad(self):
        # clear the gradient of bc
        self.pfm_dyn.pfm_grid.mac_bc.clear_grad()

        # clear the gradient of constant variable in pfm_dynamics
        self.pfm_dyn.clear_constant_grad()

        # clear the gradient of temporary variables
        self.pfm_dyn.clear_temporary_grad()

    def compute_loss(self, iter, verbose=False):
        # * Compute loss
        self.loss_func.reset()
        # velocity loss
        # self.loss_func.compute(
        #     self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
        #     self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
        # )
        # smoke MSE loss
        # self.loss_func.compute_smoke_MSE(
        #     self.pfm_dyn.smoke,
        #     self.pfm_dyn.target_smoke,
        #     self.total_steps,
        # )
        # MSE loss = smoke MSE + smoke mass center penalty
        self.loss_func.compute_loss(
            self.pfm_dyn.smoke,
            self.pfm_dyn.target_smoke,
            self.pfm_dyn.pfm_grid.ctr_X,
            self.pfm_dyn.pfm_grid.mac_bc.u_cosine,
            self.total_steps,
        )

        self.itr_loss[iter] = self.loss_func.loss[None]
        if verbose:
            print(f"[Loss] get the {iter}-th loss: {self.loss_func.loss[None]}")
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
                    # * forward simulation
                    self.forward(iter=iter)

                    # * compute loss
                    self.compute_loss(iter, verbose=True)

                # * gradient descent
                self.optimizer.step(self.pfm_dyn.pfm_grid.mac_bc.u_cosine)

                # * clear the gradient
                self.clear_grad()

                if self.use_visualize_grad:
                    self.visualize_backward(iter)

                print(f"[Iter] Done with iteration {iter}\n")

            # Visualization
            if self.use_visualize_loss:
                self.visualize_loss()

    def run_grid(self):

        # grid
        grid_res = [10, 10]
        ux_domain = [0.0, 1.0]
        uy_domain = [0.0, 1.0]
        ux_range = np.linspace(ux_domain[0], ux_domain[1], grid_res[0])
        uy_range = np.linspace(uy_domain[0], uy_domain[1], grid_res[1])

        grid_loss = np.zeros((grid_res[0], grid_res[1]))
        for i in range(grid_res[0]):
            for j in range(grid_res[1]):
                # set the parameter
                ui, uj = ux_range[i], uy_range[j]
                self.pfm_dyn.initial_vel[None] = [ui, uj]

                # initialize the scene
                self.init_scene()

                # forward simulation
                self.forward()

                # compute loss
                self.compute_loss(0, verbose=True)
                grid_loss[i, j] = self.loss_func.loss[None]

                print(f"[Grid] Done with grid point ({ui}, {uj}), loss: {grid_loss[i, j]}")

        # visualization
        write_image1D(grid_loss, self.logsdir, "grid_loss", target_size=[512, 512])
