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
from mac_field import MacField
from write_vtk import write_particle_vtk, write_grid_vtk, write_mac_grid_vtk, write_scalar_field_vtk

import matplotlib.pyplot as plt
import os
import json
import wandb


@ti.data_oriented
class Simulator:
    def __init__(self, config):
        # Load all config values automatically
        for key, value in config.items():
            setattr(self, key, value)

        # Interval steps between two checkpoints
        self.episodes_num = self.total_steps // self.reinit_every + 1
        self.steps_shape = (
            self.reinit_every + 2,  # +2 for robustness
            self.episodes_num + 2,
        )
        print("Total steps:", self.total_steps, "inner steps num:", self.reinit_every, "episodes num:", self.episodes_num)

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
                "use_APIC": self.use_APIC,
            }
        )

        # backward optimization
        self.loss_list = []
        self.loss_func = LossFunc(dim=self.dim)
        self.optimizer = TorchAdamOptimizer(
            params_list=self.pfm_dyn.level_set.get_parameter(),
            # params_list=self.pfm_dyn.pfm_wind.get_parameter(),
            lr=self.learning_rate,
            betas=(0.9, 0.999),
        )
        self.monitor = None
        if self.use_wandb:
            self.monitor = wandb.init(
                project="DiffLPFM",  # TODO: Need to be set each time
                name=self.exp_name,
                config=config,
            )

        # visualization
        self.frame_energy = np.zeros(self.total_steps + 1)

        # * Initialize the scene
        self.load_initial_state()

    ############################
    ### Initialization Phase ###
    ############################

    def load_initial_state(self):
        print("[LOAD] Loading the initial state")
        # * set initial velocity controller
        self.pfm_dyn.pfm_wind.init_control_params()

        # * set initial level set controller
        self.pfm_dyn.level_set.init_control_params()

        # * set goal smoke color
        # init_func.square_func_with_time(
        #     qf=self.pfm_dyn.pfm_grid.grid_c_goal,
        #     pf=self.pfm_dyn.pfm_grid.ctr_X0,
        #     col=ti.Vector([0.5, 0.0, 0.0]),
        #     center=ti.Vector([0.5, 0.4]),
        #     size=ti.Vector([0.2, 0.2]),
        #     time_step=0,
        # )  # 4*1
        # init_func.sphere_func_with_time(
        #     qf=self.pfm_dyn.pfm_grid.grid_c_goal,
        #     pf=self.pfm_dyn.pfm_grid.ctr_X0,
        #     col=ti.Vector([0.5, 0.0, 0.0]),
        #     center=ti.Vector([0.5, 0.5]),
        #     radius=0.12,
        #     time_step=0,
        # )
        # init_func.sphere_func_with_time(
        #     qf=self.pfm_dyn.pfm_grid.grid_c_goal,
        #     pf=self.pfm_dyn.pfm_grid.ctr_X0,
        #     col=ti.Vector([0.5, 0.0, 0.0]),
        #     center=ti.Vector([0.5, 0.6]),
        #     radius=0.08,
        #     time_step=0,
        # )
        # init_func.square_func_with_time(
        #     qf=self.pfm_dyn.pfm_grid.grid_c_goal,
        #     pf=self.pfm_dyn.pfm_grid.ctr_X0,
        #     col=ti.Vector([0.0, 0.5, 0.0]),
        #     center=ti.Vector([0.5, 0.75]),
        #     size=ti.Vector([1.0, 0.5]),
        #     time_step=0,
        # )
        # self.pfm_dyn.apply_smoke_boundary2D(
        #     self.pfm_dyn.pfm_grid.grid_c_goal,
        #     self.pfm_dyn.level_set.cell_type[0],
        #     value=ti.Vector([0.25, 0.25, 0.0]),
        #     tU=0,
        # )

        print("[LOAD] Done\n")

    @ti.ad.grad_replaced
    def init_scene(self):
        print("[INIT] Start initialization")
        # * Initialize the levelset
        self.pfm_dyn.level_set.init_levelset()

        # * Initialize the smoke color
        init_func.square_func_with_time(
            qf=self.pfm_dyn.pfm_grid.grid_c,
            pf=self.pfm_dyn.pfm_grid.ctr_X0,
            col=ti.Vector([0.5, 0.0, 0.0]),
            center=ti.Vector([2.0, 0.25]),
            size=ti.Vector([4.0, 0.5]),
            time_step=0,
        )  # 4*1
        init_func.square_func_with_time(
            qf=self.pfm_dyn.pfm_grid.grid_c,
            pf=self.pfm_dyn.pfm_grid.ctr_X0,
            col=ti.Vector([0.0, 0.5, 0.0]),
            center=ti.Vector([2.0, 0.75]),
            size=ti.Vector([4.0, 0.5]),
            time_step=0,
        )
        self.pfm_dyn.apply_smoke_boundary2D(
            self.pfm_dyn.pfm_grid.grid_c,
            self.pfm_dyn.level_set.cell_type[0],
            value=ti.Vector([0.25, 0.25, 0.0]),
            tU=0,
        )

        # * Initialize the velocity
        # init grid_init_u
        self.pfm_dyn.pfm_wind.init_initial_velocity(
            ctr_X0=self.pfm_dyn.pfm_grid.ctr_X0,
        )

        # grid_init_u -> mac_u 0(0)
        split_central_vector2D_with_time(
            central=self.pfm_dyn.pfm_wind.grid_init_u,
            horizontal=self.pfm_dyn.pfm_grid.mac_u.data[0],
            vertical=self.pfm_dyn.pfm_grid.mac_u.data[1],
            t=0,
        )

        # Poisson solver to get mac_uprime 0(0)
        copy2D_with_time(self.pfm_dyn.pfm_grid.mac_u.data[0], self.pfm_dyn.pfm_grid.mac_uprime.data[0], 0, 0)
        copy2D_with_time(self.pfm_dyn.pfm_grid.mac_u.data[1], self.pfm_dyn.pfm_grid.mac_uprime.data[1], 0, 0)
        self.pfm_dyn.solver.Poisson(
            mac_u=self.pfm_dyn.pfm_grid.mac_uprime,
            pressure=self.pfm_dyn.pfm_grid.mac_p,
            t=0,
        )

        # Save to the checkpoint: mac_uprime 0(0) -> mac_uprime_ckpt 0(0)
        self.pfm_dyn.save_checkpoint(tU=0, tC=0)

        # * Output the initial state
        if self.use_visualization and not self.use_gradient_descent:
            print("[INIT] Output the initial state")
            self.visualize_forward(frame_idx=-1, inner_idx=0)
        print("[INIT] Done\n")

    @ti.ad.grad_for(init_scene)
    def init_scene_grad(self):
        if self.backward_verbose:
            print("[Backprop] Running initialization")

        # * Recover the initial state
        self.pfm_dyn.pfm_wind.init_initial_velocity(
            ctr_X0=self.pfm_dyn.pfm_grid.ctr_X0,
        )
        split_central_vector2D_with_time(
            central=self.pfm_dyn.pfm_wind.grid_init_u,
            horizontal=self.pfm_dyn.pfm_grid.mac_u.data[0],
            vertical=self.pfm_dyn.pfm_grid.mac_u.data[1],
            t=0,
        )
        copy2D_with_time(self.pfm_dyn.pfm_grid.mac_u.data[0], self.pfm_dyn.pfm_grid.mac_uprime.data[0], 0, 0)
        copy2D_with_time(self.pfm_dyn.pfm_grid.mac_u.data[1], self.pfm_dyn.pfm_grid.mac_uprime.data[1], 0, 0)
        self.pfm_dyn.solver.Poisson(
            mac_u=self.pfm_dyn.pfm_grid.mac_uprime,
            pressure=self.pfm_dyn.pfm_grid.mac_p,
            t=0,
        )

        # * Backpropagation of the initial state
        # mac_uprime_ckpt.grad 0(0) -> mac_uprime 0(0)
        self.pfm_dyn.save_checkpoint_grad(tU=0, tC=0)

        # mac_uprime.grad 0(0) -> mac_u 0(0)
        self.pfm_dyn.solver_adjoint.Poisson_adjoint(
            mac_uprime=self.pfm_dyn.pfm_grid.mac_uprime,
            mac_u=self.pfm_dyn.pfm_grid.mac_u,
            pressure=self.pfm_dyn.pfm_grid.mac_p,
            t=0,
            use_update_alpha=True,  # TODO: whether update alpha?
        )

        # ? case1: wind optimization
        # mac_u.grad 0(0) -> grid_init_u.grad 0(0)
        # split_central_vector2D_with_time.grad(
        #     central=self.pfm_dyn.pfm_wind.grid_init_u,
        #     horizontal=self.pfm_dyn.pfm_grid.mac_u.data[0],
        #     vertical=self.pfm_dyn.pfm_grid.mac_u.data[1],
        #     t=0,
        # )

        # grid_init_u.grad 0(0) -> controller.grad
        # self.pfm_dyn.pfm_wind.init_initial_velocity_grad(
        #     ctr_X0=self.pfm_dyn.pfm_grid.ctr_X0,
        # )

        # ? case2: karman vortex street optimization
        # mac_alpha.grad -> controller.grad
        self.pfm_dyn.level_set.init_levelset_grad()

        if self.backward_verbose:
            print("[Backprop] Done with initialization\n")

    ############################
    ### Visualization Phase ###
    ############################

    def visualize_forward(self, frame_idx: int, inner_idx: int):
        # * output the energy of the frame
        get_central_vector2D_with_time(
            horizontal=self.pfm_dyn.pfm_grid.mac_uprime.data[0],
            vertical=self.pfm_dyn.pfm_grid.mac_uprime.data[1],
            central=self.pfm_dyn.pfm_grid.grid_u,
            t=inner_idx,
        )

        # compute the energy of the frame
        u_np = self.pfm_dyn.pfm_grid.mac_uprime.to_numpy(inner_idx)
        energy = np.sum(u_np[0] ** 2) / ((self.res[0] + 1) * self.pfm_dyn.res[1]) + np.sum(u_np[1] ** 2) / (
            self.pfm_dyn.res[0] * (self.pfm_dyn.res[1] + 1)
        )
        self.frame_energy[frame_idx] = energy
        np.save(f"{self.energydir}/energy.npy", self.frame_energy)
        print(f"energy of frame {frame_idx} is {energy}")

        # * output the particles
        if self.use_save_particles:
            write_particle_vtk(
                self.pfm_dyn.pfm_particle.x.to_numpy()[inner_idx],
                {
                    "num": self.pfm_dyn.pfm_particle.num,
                    "m0": self.pfm_dyn.pfm_particle.m.to_numpy()[0],
                    "m1": self.pfm_dyn.pfm_particle.m.to_numpy()[1],
                },
                self.particlesdir + "/pfm_particle_" + str(frame_idx),
            )

        # * output the grid velocity, vorticity and pressure
        if self.use_save_grid:
            # grid vorticity and grid velocity
            curl2D(self.pfm_dyn.pfm_grid.grid_u, self.pfm_dyn.pfm_grid.grid_w, self.pfm_dyn.dx)
            write_grid_vtk(
                self.pfm_dyn.pfm_grid.res,
                self.pfm_dyn.pfm_grid.dx,
                {
                    "u": self.pfm_dyn.pfm_grid.grid_u,
                    "vort": self.pfm_dyn.pfm_grid.grid_w,
                    # ? Smoke
                    "c": self.pfm_dyn.pfm_grid.grid_c.to_numpy()[inner_idx],
                },
                self.griddir + "/cell_" + str(frame_idx),
            )

            # mac pressure
            # write_mac_grid_vtk(
            #     self.pfm_dyn.pfm_grid.res,
            #     self.pfm_dyn.pfm_grid.dx,
            #     [
            #         {
            #             "p": self.pfm_dyn.pfm_grid.mac_p.data[d].to_numpy()[inner_idx],
            #         }
            #         for d in range(self.dim)
            #     ],
            #     [self.griddir + f"/pressure{d}_" + str(frame_idx) for d in range(self.dim)],
            # )

            # mac velocity
            # write_mac_grid_vtk(
            #     self.pfm_dyn.pfm_grid.res,
            #     self.pfm_dyn.pfm_grid.dx,
            #     [
            #         {
            #             "mac_u": self.pfm_dyn.pfm_grid.mac_u.data[d].to_numpy()[inner_idx],
            #             "mac_uprime": self.pfm_dyn.pfm_grid.mac_uprime.data[d].to_numpy()[inner_idx],
            #         }
            #         for d in range(self.dim)
            #     ],
            #     [self.griddir + f"/mac{d}_" + str(frame_idx) for d in range(self.dim)],
            # )

        # * output the checkpoint: mac velocity
        if self.use_save_ckpt:

            if self.use_gradient_descent:
                # save control parameters
                # self.pfm_dyn.pfm_wind.save_ckpts(
                #     os.path.join(self.ckptdir, f"ckpt_{frame_idx}.npy"),
                # )
                self.pfm_dyn.level_set.save_ckpts(
                    os.path.join(self.ckptdir, f"ckpt_{frame_idx}.npy"),
                )
            else:
                # save grid_u
                np.save(
                    os.path.join(self.ckptdir, f"ckpt_{frame_idx}.npy"),
                    self.pfm_dyn.pfm_grid.grid_u.to_numpy(),
                )

        # * output the phi (SDF) field
        if self.use_save_levelset:
            self.pfm_dyn.level_set.save_levelset(
                base_dir=self.levelsetdir,
                idx=frame_idx,
            )

        if self.use_gradient_descent:
            print("[Visualize] Output Iteration: ", frame_idx, "\n", flush=True)
        else:
            print("[Visualize] Output frame: ", frame_idx, "\n", flush=True)

    def visualize_gradient(self, i: int, inner_idx: int):

        write_mac_grid_vtk(
            self.pfm_dyn.pfm_grid.res,
            self.pfm_dyn.pfm_grid.dx,
            [
                {
                    "mac_u": self.pfm_dyn.pfm_grid.mac_u.data[d].grad.to_numpy()[inner_idx],
                    "mac_uprime": self.pfm_dyn.pfm_grid.mac_uprime.data[d].grad.to_numpy()[inner_idx],
                    "mac_alpha": self.pfm_dyn.level_set.mac_alpha[0].data[d].grad.to_numpy(),
                }
                for d in range(self.dim)
            ],
            [self.backdir + f"/mac_grad{d}_" + str(i) for d in range(self.dim)],
        )

        write_grid_vtk(
            self.pfm_dyn.pfm_grid.res,
            self.pfm_dyn.pfm_grid.dx,
            {
                "c": self.pfm_dyn.pfm_grid.grid_c.grad.to_numpy()[inner_idx],
            },
            self.backdir + "/cell_grad_" + str(i),
        )

        write_particle_vtk(
            self.pfm_dyn.pfm_particle.x.to_numpy()[0],
            {
                "num": self.pfm_dyn.particle_num,
                "x": self.pfm_dyn.pfm_particle.x.grad.to_numpy()[inner_idx],
                # "c": self.pfm_dyn.pfm_particle.c.grad.to_numpy(),
            },
            self.backdir + "/particle_" + str(i),
        )

        print(f"[Grad] Output gradient of frame {i}.\n")

    def visualize_loss(self):
        plt.figure()
        plt.plot(self.loss_list, label="Loss")
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        plt.title("Loss over Iterations")
        plt.legend()
        plt.savefig(os.path.join(self.lossdir, "loss.png"))

    ############################
    ### Simulation Phase ###
    ############################
    @ti.ad.grad_replaced
    def one_episode(self, episode_idx: int, frame_idx: list):
        """
        G2P -> Advect(0~n-1) -> P2G
        """

        def visualize_inner(inner_idx: int):
            total_idx = episode_idx * self.reinit_every + inner_idx
            print(f"[Forward] Start episode {episode_idx}, total idx {total_idx}, inner steps {inner_idx}.\n")

            if not self.use_visualization:
                return

            # Mode1: Backward simulation
            if self.use_gradient_descent and total_idx == self.total_steps:
                self.visualize_forward(frame_idx=frame_idx[0], inner_idx=inner_idx + 1)

            # Mode2: Forward simulation
            if not self.use_gradient_descent and total_idx % self.visualize_every == 0:
                self.visualize_forward(frame_idx=frame_idx[0], inner_idx=inner_idx + 1)
                frame_idx[0] += 1

        # Load the checkpoint: mac_uprime_ckpt episode_idx -> mac_uprime 0(0)
        self.pfm_dyn.load_checkpoint(tU=0, tC=episode_idx)

        # * CFL Condition: inner step in the same episode uses the same dt
        dt = self.fixed_dt if not self.use_CFL else self.pfm_dyn.calculate_CFL(tU=0, CFL=self.CFL)

        # * G2P
        self.pfm_dyn.G2P()

        # * Advect: 0~n-1, total n steps
        inner_steps = min(self.reinit_every, self.total_steps - episode_idx * self.reinit_every + 1)
        for inner_idx in range(0, inner_steps):
            self.pfm_dyn.advection(
                dt=dt,
                tU=inner_idx,
                tP=inner_idx,
            )

            # Visualization
            visualize_inner(inner_idx)

        # * P2G: m, grad_m 0(0), x, T n(n) -> mac_uprime n(n+1)
        if inner_steps == self.reinit_every:
            self.pfm_dyn.P2G(N=self.reinit_every)

            # Save the checkpoint: mac_uprime n(n+1) -> mac_uprime_ckpt episode_idx+1
            self.pfm_dyn.save_checkpoint(tU=self.reinit_every + 1, tC=episode_idx + 1)

            # * Compute the intermediate loss
            if self.use_gradient_descent and self.use_intermediate_loss:
                episode_offset = episode_idx - self.intermediate_loss_start
                if episode_offset >= 0 and episode_offset % self.intermediate_loss_every == 0:
                    # self.loss_func.compute_smokeAB_MSE2D(
                    #     smoke_a=self.pfm_dyn.pfm_grid.grid_c_ckpt,
                    #     smoke_b=self.pfm_dyn.pfm_grid.grid_c_goal,
                    #     A_step=episode_idx + 1,
                    #     B_step=0,
                    # )
                    self.loss_func.compute_smoke_MSE2D(
                        smoke=self.pfm_dyn.pfm_grid.grid_c_ckpt,
                        time_step=episode_idx + 1,
                    )
                    # self.loss_func.compute_U_MSE2D(
                    #     self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data[0],
                    #     self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data[1],
                    #     ux_alpha=self.pfm_dyn.level_set.mac_alpha[0].data[0],
                    #     uy_alpha=self.pfm_dyn.level_set.mac_alpha[0].data[1],
                    #     time_step=episode_idx + 1,
                    # )

        ti.sync()  # synchronize the Taichi kernel
        print_gpu_memory("forward")

    @ti.ad.grad_for(one_episode)
    def one_episode_grad(self, episode_idx: int, frame_idx: list):

        def visualize_inner_grad(inner_idx: int):
            total_idx = episode_idx * self.reinit_every + inner_idx
            print(f"[Backprop] Start episode {episode_idx}, total idx {total_idx}, inner steps {inner_idx}.\n")
            if self.use_visualize_grad and total_idx % self.visualize_every == 0:
                self.visualize_gradient(i=total_idx, inner_idx=inner_idx)

        # dt should be fixed for the whole episode
        dt = self.fixed_dt if not self.use_CFL else self.pfm_dyn.calculate_CFL(tU=0, CFL=self.CFL)

        # * Recover intermediate state
        self.pfm_dyn.load_checkpoint(tU=0, tC=episode_idx)
        self.pfm_dyn.G2P()
        inner_steps = min(self.reinit_every, self.total_steps - episode_idx * self.reinit_every)
        for inner_idx in range(0, inner_steps):
            self.pfm_dyn.advection(
                dt=dt,
                tU=inner_idx,
                tP=inner_idx,
            )
        if inner_steps == self.reinit_every:
            self.pfm_dyn.P2G(N=self.reinit_every)

        # * Backpropagation of the dynamics
        start_time = time.time()

        if inner_steps == self.reinit_every:
            # intermediate loss
            if self.use_intermediate_loss:
                episode_offset = episode_idx - self.intermediate_loss_start
                if episode_offset >= 0 and episode_offset % self.intermediate_loss_every == 0:
                    # self.loss_func.compute_smokeAB_MSE2D.grad(
                    #     smoke_a=self.pfm_dyn.pfm_grid.grid_c_ckpt,
                    #     smoke_b=self.pfm_dyn.pfm_grid.grid_c_goal,
                    #     A_step=episode_idx + 1,
                    #     B_step=0,
                    # )
                    self.loss_func.compute_smoke_MSE2D.grad(
                        smoke=self.pfm_dyn.pfm_grid.grid_c_ckpt,
                        time_step=episode_idx + 1,
                    )
                    # self.loss_func.compute_U_MSE2D.grad(
                    #     self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data[0],
                    #     self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data[1],
                    #     ux_alpha=self.pfm_dyn.level_set.mac_alpha[0].data[0],
                    #     uy_alpha=self.pfm_dyn.level_set.mac_alpha[0].data[1],
                    #     time_step=episode_idx + 1,
                    # )

            # mac_uprime_ckpt.grad episode_idx+1 -> mac_uprime n(n+1)
            self.pfm_dyn.save_checkpoint_grad(tU=self.reinit_every + 1, tC=episode_idx + 1)

            self.pfm_dyn.P2G_grad(N=self.reinit_every)

        Trick_flag = False
        if Trick_flag and inner_steps == self.reinit_every:
            # ! Special mode
            self.pfm_dyn.Overload_grad(N=self.reinit_every, dt=dt)

            # Visualization
            for inner_idx in range(inner_steps - 1, 0, -1):
                visualize_inner_grad(inner_idx)
        else:
            # ! Uniform mode
            # n-1 ~ 0 steps, total n steps; the first two steps are special
            for inner_idx in range(inner_steps - 1, -1, -1):
                self.pfm_dyn.advection_grad(
                    dt=dt,
                    tU=inner_idx,
                    tP=inner_idx,
                )

                # Visualization
                if inner_idx > 0:  # the 0 step is visualized after the G2P_grad
                    visualize_inner_grad(inner_idx)

        self.pfm_dyn.G2P_grad()
        # Visualization
        visualize_inner_grad(0)

        # mac_uprime.grad 0(0) -> mac_uprime_ckpt.grad episode_idx
        self.pfm_dyn.load_checkpoint_grad(tU=0, tC=episode_idx)

        end_time = time.time()
        print(f"[Backprop] Episode {episode_idx} took {end_time - start_time:.4f} seconds.\n")

        # * Clear the temporary gradient of dynamics
        self.pfm_dyn.clear_temporary_grad()

        ti.sync()  # synchronize the Taichi kernel
        print_gpu_memory("backward")

    def forward(self, iter=-1):
        """
        iter: int, iteration number for gradient descent
        """
        # * Initialize the scene
        self.init_scene()

        frame_idx = [0] if iter == -1 else [iter]  # use iter as frame_idx for backward simulation

        for episode_idx in range(self.episodes_num):
            # * Run several steps of the simulation
            start_time = time.time()
            self.one_episode(
                episode_idx,
                frame_idx,
            )
            end_time = time.time()
            print(f"[Forward] Episode {episode_idx} took {end_time - start_time:.2f} seconds.\n")

    def clear_grad(self):
        # clear the global gradient of dynamics
        self.pfm_dyn.clear_global_grad()

    def compute_loss(self, verbose=False):
        # self.loss_func.compute_smokeAB_MSE2D(
        #     smoke_a=self.pfm_dyn.pfm_grid.grid_c_ckpt,
        #     smoke_b=self.pfm_dyn.pfm_grid.grid_c_goal,
        #     A_step=self.episodes_num - 1,
        #     B_step=0,
        # )
        # self.loss_func.compute_U_MSE2D(
        #     self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data[0],
        #     self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data[1],
        #     ux_alpha=self.pfm_dyn.level_set.mac_alpha[0].data[0],
        #     uy_alpha=self.pfm_dyn.level_set.mac_alpha[0].data[1],
        #     time_step=self.episodes_num - 1,
        # )
        # self.loss_func.compute_UV_MSE2D(
        #     ux=self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data[0],
        #     uy=self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data[1],
        #     vx=self.pfm_dyn.pfm_wind.mac_goal_u.data[0],
        #     vy=self.pfm_dyn.pfm_wind.mac_goal_u.data[1],
        #     u_step=self.episodes_num - 1,
        #     v_step=0,
        # )
        # self.loss_func.compute_smoke_MSE2D(
        #     smoke=self.pfm_dyn.pfm_grid.grid_c_ckpt,
        #     time_step=self.episodes_num - 1,
        # )
        # * Calculated in intermediate steps

        # compute the final loss
        self.loss_func.compute_loss(
            # param_list=self.pfm_dyn.pfm_wind.get_parameter(),
            param_list=self.pfm_dyn.level_set.get_parameter(),
            verbose=verbose,
            save_path=self.lossdir,
        )  # TODO: Need to be set each time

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

                # reset the loss first because we apply the intermediate loss
                self.loss_func.reset()

                with ti.ad.Tape(loss=self.loss_func.loss, validation=False):
                    # * forward simulation
                    self.forward(iter=iter)

                    # * compute loss
                    self.compute_loss(verbose=True)

                # * gradient descent
                self.optimizer.step()

                # * clear the gradient
                self.clear_grad()

                print(f"[Iter] Done with iteration {iter}\n")

            # Visualization
            if self.use_visualize_loss:
                self.visualize_loss()

        # ? debug
        # print("Grid RK4:", self.pfm_dyn.time_list["Grid RK4"])
        # print("Particle RK4:", self.pfm_dyn.time_list["Particle RK4"])
        # print("Pressure Project:", self.pfm_dyn.time_list["Pressure Project"])
        # print("G2P:", self.pfm_dyn.time_list["G2P"])
        # print("P2G:", self.pfm_dyn.time_list["P2G"])

    def grid_search(self):
        pass
