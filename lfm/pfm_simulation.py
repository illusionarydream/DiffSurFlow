import taichi as ti
import numpy as np

from pfm_dynamics import PfmDynamics
from loss_func import LossFunc
from optimizer import TorchAdamOptimizer, AdamOptimizer
import init_func

from taichi_utils import *
from mgpcg import *
from io_utils import *

from intp import GridInterpolator
from mac_field import MacField
from write_vtk import write_particle_vtk, write_grid_vtk, write_mac_grid_vtk, write_scalar_field_vtk

import matplotlib.pyplot as plt
from typing import Callable, Tuple, Dict, Optional
from skopt import Optimizer as BO_Optimizer
from skopt.space import Real as BO_Real
import cma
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
                "N": self.reinit_every,
                "steps_shape": self.steps_shape,
                "use_gradient_descent": self.use_gradient_descent,
                "use_extrapolation": self.use_extrapolation,
                "use_gathering": self.use_gathering,
                "use_update_alpha": self.use_update_alpha,
                # ? debug
                "coarse_scale": self.coarse_scale,
            }
        )

        # backward optimization
        self.loss_list = []
        self.loss_func = LossFunc(dim=self.dim)
        self.intermediate_loss_idx = 0
        self.intermediate_loss_list = []

        self.optimizer = TorchAdamOptimizer(
            # params_list=self.pfm_dyn.level_set.get_parameter(),  # TODO: Need to be set each time
            params_list=self.pfm_dyn.pfm_wind.get_parameter(),
            lr=self.learning_rate,
            betas=(0.9, 0.999),
            warmup_steps=self.N_iters * 0.1,
            smoothing_K=0,
            sigma=0.001,
        )
        self.monitor = None
        if self.use_wandb:
            self.monitor = wandb.init(
                project="DiffLFM",
                name=self.exp_name,
                config=config,
            )

        # visualization
        self.frame_energy = np.zeros(max(self.total_steps + 1, self.N_iters + 1))

    ############################
    ### Initialization Phase ###
    ############################

    def load_initial_state(self, params_list=None):
        print("[LOAD] Loading the initial state")
        # * set initial velocity controller
        self.pfm_dyn.pfm_wind.init_control_params(ctr_X0=self.pfm_dyn.pfm_grid.ctr_X0)
        # self.pfm_dyn.pfm_wind.load_ckpts("logs/difflfm_test3D_diff4/checkpoints/ckpt_60.npz")
        # self.pfm_dyn.pfm_wind.load_ckpts_low_res("logs/difflfm_test3D_diff_32^3/checkpoints/ckpt_99.npz")

        # ? debug
        if self.file_path is not None:
            self.pfm_dyn.pfm_wind.load_ckpts_low_res(self.file_path)

        # * set initial level set controller
        self.pfm_dyn.level_set.init_control_params()

        # * set goal smoke color
        # init_func.load_smoke_from_image(
        #     self.pfm_dyn.pfm_grid.grid_c_auxiliary,
        #     npy_path="dataset/R_bold.npy",
        # )
        # copy3D_with_dst_time(self.pfm_dyn.pfm_grid.grid_c_auxiliary, self.pfm_dyn.pfm_grid.grid_c_goal, 0)

        print("[LOAD] Done\n")

    @ti.ad.grad_replaced
    def init_scene(self):
        print("[INIT] Start initialization")
        # * Initialize the levelset
        self.pfm_dyn.level_set.init_levelset()

        # * Initialize the smoke color
        init_func.load_smoke_from_image(
            self.pfm_dyn.pfm_grid.grid_c_auxiliary,
            img_path="dataset/character_transform/dragon0.png",
        )
        copy2D_with_dst_time(self.pfm_dyn.pfm_grid.grid_c_auxiliary, self.pfm_dyn.pfm_grid.grid_c, 0)

        # * Initialize the velocity
        # init grid_init_u
        self.pfm_dyn.pfm_wind.init_initial_velocity(
            ctr_X0=self.pfm_dyn.pfm_grid.ctr_X0,
        )
        # grid_init_u -> mac_u 0(0)
        split_central_vector2D_with_time(
            # split_central_vector3D_with_time
            self.pfm_dyn.pfm_wind.grid_init_u,
            *self.pfm_dyn.pfm_grid.mac_u.data,
            t=0,
        )

        # Poisson solver to get mac_uprime 0(0)
        for d in range(self.dim):
            copy2D_with_time(self.pfm_dyn.pfm_grid.mac_u.data[d], self.pfm_dyn.pfm_grid.mac_uprime.data[d], 0, 0)
            # copy3D_with_time(self.pfm_dyn.pfm_grid.mac_u.data[d], self.pfm_dyn.pfm_grid.mac_uprime.data[d], 0, 0)
        self.pfm_dyn.solver.Poisson(
            mac_u=self.pfm_dyn.pfm_grid.mac_uprime,
            pressure=self.pfm_dyn.pfm_grid.grid_p,
            t=0,
        )
        self.pfm_dyn.extrap_velocity(self.pfm_dyn.pfm_grid.mac_uprime, 0)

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
            # split_central_vector3D_with_time(
            self.pfm_dyn.pfm_wind.grid_init_u,
            *self.pfm_dyn.pfm_grid.mac_u.data,
            t=0,
        )
        for d in range(self.dim):
            copy2D_with_time(self.pfm_dyn.pfm_grid.mac_u.data[d], self.pfm_dyn.pfm_grid.mac_uprime.data[d], 0, 0)
            # copy3D_with_time(self.pfm_dyn.pfm_grid.mac_u.data[d], self.pfm_dyn.pfm_grid.mac_uprime.data[d], 0, 0)
        self.pfm_dyn.solver.Poisson(
            mac_u=self.pfm_dyn.pfm_grid.mac_uprime,
            pressure=self.pfm_dyn.pfm_grid.grid_p,
            t=0,
        )
        self.pfm_dyn.extrap_velocity(self.pfm_dyn.pfm_grid.mac_uprime, 0)

        # * Backpropagation of the initial state
        # mac_uprime_ckpt.grad 0(0) -> mac_uprime 0(0)
        self.pfm_dyn.save_checkpoint_grad(tU=0, tC=0)


        # mac_uprime.grad 0(0) -> mac_u 0(0)
        self.pfm_dyn.extrap_velocity_adjoint(self.pfm_dyn.pfm_grid.mac_uprime, 0)  # NOTE: ignore
        self.pfm_dyn.solver.Poisson_adjoint(
            mac_uprime=self.pfm_dyn.pfm_grid.mac_uprime,
            mac_u=self.pfm_dyn.pfm_grid.mac_u,
            pressure=self.pfm_dyn.pfm_grid.grid_p,
            t=0,
            use_update_alpha=True,  # TODO: whether update alpha?
        )

        # ? case1: wind optimization
        # mac_u.grad 0(0) -> grid_init_u.grad 0(0)
        split_central_vector2D_with_time.grad(
            # split_central_vector3D_with_time.grad(
            self.pfm_dyn.pfm_wind.grid_init_u,
            *self.pfm_dyn.pfm_grid.mac_u.data,
            t=0,
        )

        # grid_init_u.grad 0(0) -> controller.grad
        self.pfm_dyn.pfm_wind.init_initial_velocity_grad(
            ctr_X0=self.pfm_dyn.pfm_grid.ctr_X0,
        )

        # ? case2: karman vortex street optimization
        # mac_alpha.grad -> controller.grad
        # self.pfm_dyn.level_set.init_levelset_grad()

        if self.backward_verbose:
            print("[Backprop] Done with initialization\n")

    ############################
    ### Visualization Phase ###
    ############################

    def visualize_forward(self, frame_idx: int, inner_idx: int):
        # * output the energy of the frame
        get_central_vector2D_with_time_and_alpha(
            # get_central_vector3D_with_time_and_alpha(
            *self.pfm_dyn.pfm_grid.mac_uprime.data,
            self.pfm_dyn.pfm_grid.grid_u,
            *self.pfm_dyn.level_set.mac_alpha[0].data,
            t=inner_idx,
        )

        # compute the energy of the frame
        u_np = self.pfm_dyn.pfm_grid.mac_uprime.to_numpy(inner_idx)
        if self.dim == 2:
            energy = np.sum(u_np[0] ** 2) / ((self.pfm_dyn.res[0] + 1) * self.pfm_dyn.res[1]) + np.sum(u_np[1] ** 2) / (
                self.pfm_dyn.res[0] * (self.pfm_dyn.res[1] + 1)
            )
        else:
            energy = (
                np.sum(u_np[0] ** 2) / ((self.pfm_dyn.res[0] + 1) * self.pfm_dyn.res[1] * self.pfm_dyn.res[2])
                + np.sum(u_np[1] ** 2) / (self.pfm_dyn.res[0] * (self.pfm_dyn.res[1] + 1) * self.pfm_dyn.res[2])
                + np.sum(u_np[2] ** 2) / (self.pfm_dyn.res[0] * self.pfm_dyn.res[1] * (self.pfm_dyn.res[2] + 1))
            )
        self.frame_energy[frame_idx] = energy
        np.save(f"{self.energydir}/energy.npy", self.frame_energy)
        print(f"energy of frame {frame_idx} is {energy}")

        # * output the grid velocity, vorticity and pressure
        if self.use_save_grid:
            # grid vorticity and grid velocity
            if self.dim == 2:
                curl2D(self.pfm_dyn.pfm_grid.grid_u, self.pfm_dyn.pfm_grid.grid_w, self.pfm_dyn.dx)
            else:
                curl3D(self.pfm_dyn.pfm_grid.grid_u, self.pfm_dyn.pfm_grid.grid_w, self.pfm_dyn.dx)
            write_grid_vtk(
                self.pfm_dyn.pfm_grid.res,
                self.pfm_dyn.pfm_grid.dx,
                {
                    "u": self.pfm_dyn.pfm_grid.grid_u,
                    "vort": self.pfm_dyn.pfm_grid.grid_w,
                    "p": self.pfm_dyn.pfm_grid.grid_p.to_numpy()[inner_idx],
                },
                self.griddir + "/cell_" + str(frame_idx),
            )

            # smoke filed
            write_grid_vtk(
                self.pfm_dyn.pfm_grid.c_res,
                self.pfm_dyn.pfm_grid.c_dx,
                {
                    "c": self.pfm_dyn.pfm_grid.grid_c.to_numpy()[inner_idx],
                },
                self.griddir + "/smoke_" + str(frame_idx),
            )

            # ? debug: for divergence free grid init u
            # if frame_idx == -1:
            #     np.savez(
            #         os.path.join(self.griddir, "ckpt_-1.npz"),
            #         grid_init_u=self.pfm_dyn.pfm_grid.grid_u.to_numpy(),
            #     )

            # ? debug: smoke field at checkpoint times
            # write_grid_vtk(
            #     self.pfm_dyn.pfm_grid.c_res,
            #     self.pfm_dyn.pfm_grid.c_dx,
            #     {
            #         "c_100": self.pfm_dyn.pfm_grid.grid_c_ckpt.to_numpy()[11],
            #         "c_200": self.pfm_dyn.pfm_grid.grid_c_ckpt.to_numpy()[21],
            #         "c_300": self.pfm_dyn.pfm_grid.grid_c_ckpt.to_numpy()[31],
            #         "c_400": self.pfm_dyn.pfm_grid.grid_c_ckpt.to_numpy()[41],
            #     },
            #     self.griddir + "/smoke_ckpt_" + str(frame_idx),
            # )

            # ? debug: grid_init_u and grid_delta_u
            # write_grid_vtk(
            #     self.pfm_dyn.pfm_grid.res,
            #     self.pfm_dyn.pfm_grid.dx,
            #     {
            #         "grid_init_u": self.pfm_dyn.pfm_wind.grid_init_u.to_numpy(),
            #         "grid_delta_u0": self.pfm_dyn.pfm_wind.grid_delta_u[0].to_numpy(),
            #         "grid_delta_u1": self.pfm_dyn.pfm_wind.grid_delta_u[1].to_numpy(),
            #         "grid_delta_u2": self.pfm_dyn.pfm_wind.grid_delta_u[2].to_numpy(),
            #     },
            #     self.griddir + "/grid_u_" + str(frame_idx),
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
                # TODO: Need to be set each time
                # save control parameters
                self.pfm_dyn.pfm_wind.save_ckpts(
                    os.path.join(self.ckptdir, f"ckpt_{frame_idx}.npz"),
                )
                # self.pfm_dyn.level_set.save_ckpts(
                #     os.path.join(self.ckptdir, f"ckpt_{frame_idx}.npz"),
                # )
            else:
                # save grid_u
                np.save(
                    os.path.join(self.ckptdir, f"ckpt_{frame_idx}.npz"),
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
            self.pfm_dyn.pfm_grid.c_res,
            self.pfm_dyn.pfm_grid.c_dx,
            {
                "c": self.pfm_dyn.pfm_grid.grid_c.grad.to_numpy()[inner_idx],
            },
            self.backdir + "/smoke_grad_" + str(i),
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

        def visualize_inner(inner_idx: int):
            total_idx = episode_idx * self.reinit_every + inner_idx
            print(f"[Forward] Start episode {episode_idx}, total idx {total_idx}, inner steps {inner_idx}.\n")

            if not self.use_visualization:
                return

            # Mode1: Backward simulation
            if not self.use_total_time:
                # use total steps
                if self.use_gradient_descent and total_idx == self.total_steps:
                    self.visualize_forward(frame_idx=frame_idx[0], inner_idx=inner_idx + 1)
            else:
                # use total time
                if self.use_gradient_descent and (total_idx + 1) % self.reinit_every == 0 and self.pfm_dyn.accumulated_dt >= self.total_time:
                    self.visualize_forward(frame_idx=frame_idx[0], inner_idx=inner_idx + 1)

            # Mode2: Forward simulation
            if not self.use_gradient_descent and total_idx % self.visualize_every == 0:
                self.visualize_forward(frame_idx=frame_idx[0], inner_idx=inner_idx + 1)
                frame_idx[0] += 1

        def compute_dt():
            # use total step
            dt = self.fixed_dt if not self.use_CFL else self.pfm_dyn.calculate_CFL(tU=0, CFL=self.CFL)

            # use total time
            if self.use_total_time:
                time_mark = self.total_time
                if self.use_gradient_descent and self.use_intermediate_loss:
                    time_mark = min(
                        time_mark,
                        self.intermediate_loss_start + self.intermediate_loss_idx * self.intermediate_loss_every,
                    )
                if self.pfm_dyn.accumulated_dt + dt * self.reinit_every > time_mark:
                    dt = (time_mark - self.pfm_dyn.accumulated_dt) / self.reinit_every + 1e-5

            self.pfm_dyn.curr_dt[episode_idx] = dt
            return dt

        start_time = time.time()
        # Load the checkpoint: mac_uprime_ckpt episode_idx -> mac_uprime 0(0)
        self.pfm_dyn.load_checkpoint(tU=0, tC=episode_idx)

        # * CFL Condition: inner step in the same episode uses the same dt
        dt = compute_dt()
        inner_steps = self.reinit_every
        if not self.use_total_time:  # use total steps
            inner_steps = min(inner_steps, self.total_steps - episode_idx * self.reinit_every + 1)
        self.pfm_dyn.accumulated_dt += dt * inner_steps  # accumulated dt
        print(f"[Time] accumulated dt: {self.pfm_dyn.accumulated_dt}.\n")

        # * Advect: 0~n-1, total n steps
        for inner_idx in range(0, inner_steps):
            self.pfm_dyn.advection(dt=dt, tU=inner_idx)

            # Visualization
            visualize_inner(inner_idx)

        # * March Flowmap and BFECC
        if inner_steps == self.reinit_every:
            self.pfm_dyn.march_flowmap(dt=dt, N=self.reinit_every)

            self.pfm_dyn.BFECC(dt=dt, N=self.reinit_every)

            # Save the checkpoint: mac_uprime n(n+1) -> mac_uprime_ckpt episode_idx+1
            self.pfm_dyn.save_checkpoint(tU=self.reinit_every + 1, tC=episode_idx + 1)

            # compute intermediate loss
            if self.use_gradient_descent and self.use_intermediate_loss:
                self.compute_intermediate_loss(episode_idx, True)
            # TODO: when use grid_delta_u
            # self.compute_intermediate_loss(episode_idx, True)
        else:
            # Save the checkpoint: mac_uprime n(n+1) -> mac_uprime_ckpt episode_idx+1
            self.pfm_dyn.save_checkpoint(tU=self.reinit_every + 1, tC=episode_idx + 1)

        ti.sync()
        end_time = time.time()
        print(f"[Forward] Episode {episode_idx} took {end_time - start_time:.4f} seconds.\n")
        self.pfm_dyn.time_list["Forward"].append((end_time - start_time) / inner_steps)

    @ti.ad.grad_for(one_episode)
    def one_episode_grad(self, episode_idx: int, frame_idx: list):

        def visualize_inner_grad(inner_idx: int):
            total_idx = episode_idx * self.reinit_every + inner_idx
            print(f"[Backprop] Start episode {episode_idx}, total idx {total_idx}, inner steps {inner_idx}.\n")
            if self.use_visualize_grad and total_idx % self.visualize_every == 0:
                self.visualize_gradient(i=total_idx, inner_idx=inner_idx)

        # * Recover intermediate state
        start_time = time.time()
        self.pfm_dyn.load_checkpoint(tU=0, tC=episode_idx, use_fast_recover=self.use_fast_recover)
        dt = self.pfm_dyn.curr_dt[episode_idx]
        inner_steps = self.reinit_every
        if not self.use_total_time:  # use total steps
            inner_steps = min(inner_steps, self.total_steps - episode_idx * self.reinit_every + 1)
        for inner_idx in range(0, inner_steps):
            self.pfm_dyn.advection(dt=dt, tU=inner_idx, use_fast_recover=self.use_fast_recover)
        if inner_steps == self.reinit_every:
            self.pfm_dyn.march_flowmap(dt=dt, N=self.reinit_every)
            self.pfm_dyn.BFECC(dt=dt, N=self.reinit_every, use_fast_recover=self.use_fast_recover)
        ti.sync()
        end_time = time.time()
        print(f"[Backprop] Recover episode {episode_idx} took {end_time - start_time:.4f} seconds.\n")
        self.pfm_dyn.time_list["Recover"].append((end_time - start_time) / inner_steps)

        # * Backpropagation of the dynamics
        start_time = time.time()
        Trick_flag = self.use_trick and inner_steps == self.reinit_every

        if inner_steps == self.reinit_every:
            # intermediate loss
            if self.use_intermediate_loss:
                self.compute_intermediate_loss_grad(episode_idx, True)

            # mac_uprime_ckpt.grad episode_idx+1 -> mac_uprime n(n+1)
            self.pfm_dyn.save_checkpoint_grad(tU=self.reinit_every + 1, tC=episode_idx + 1)

            self.pfm_dyn.BFECC_grad(dt=dt, N=self.reinit_every)

        if Trick_flag:
            # ! Special mode
            self.pfm_dyn.Overload_grad(dt=dt, N=self.reinit_every)
            for inner_idx in range(inner_steps - 1, -1, -1):
                visualize_inner_grad(inner_idx)
        else:
            # ! Uniform mode
            if inner_steps == self.reinit_every:
                self.pfm_dyn.march_flowmap_grad(dt=dt, N=self.reinit_every)

            # n-1 ~ 0 steps, total n steps; the first two steps are special
            for inner_idx in range(inner_steps - 1, -1, -1):
                self.pfm_dyn.advection_grad(dt=dt, tU=inner_idx)
                visualize_inner_grad(inner_idx)

        # mac_uprime.grad 0(0) -> mac_uprime_ckpt.grad episode_idx
        self.pfm_dyn.load_checkpoint_grad(tU=0, tC=episode_idx)

        ti.sync()
        end_time = time.time()
        print(f"[Backprop] Episode {episode_idx} took {end_time - start_time:.4f} seconds.\n")
        self.pfm_dyn.time_list["Backward"].append((end_time - start_time) / inner_steps)

        # * Clear the temporary gradient of dynamics
        self.pfm_dyn.clear_temporary_grad()

    def forward(self, iter=-1):
        """
        iter: int, iteration number for gradient descent
        """
        # * Initialize the scene
        self.init_scene()

        frame_idx = [0] if iter == -1 else [iter]  # use iter as frame_idx for backward simulation
        self.pfm_dyn.accumulated_dt = 0.0
        self.intermediate_loss_idx = 0
        self.intermediate_loss_list = []

        # ! Total Steps
        if not self.use_total_time:
            for episode_idx in range(self.episodes_num):
                # * Run several steps of the simulation
                self.one_episode(
                    episode_idx,
                    frame_idx,
                )

            # * compute loss
            if self.use_gradient_descent:
                self.compute_loss(self.episodes_num - 1, verbose=True)

        # ! Total Time
        if self.use_total_time:
            episode_idx = 0
            while self.pfm_dyn.accumulated_dt < self.total_time:
                # * Run several steps of the simulation
                self.one_episode(
                    episode_idx,
                    frame_idx,
                )
                episode_idx += 1

            # * compute loss
            if self.use_gradient_descent:
                self.compute_loss(episode_idx - 1, verbose=True)

    def clear_grad(self):
        # clear the global gradient of dynamics
        self.pfm_dyn.clear_global_grad()

    def compute_intermediate_loss(self, episode_idx: int, verbose: bool):
        flag = False
        if not self.use_total_time:
            # use total steps
            episode_offset = episode_idx - self.intermediate_loss_start
            if episode_offset >= 0 and episode_offset % self.intermediate_loss_every == 0:
                flag = True
        else:
            # use total time
            if self.pfm_dyn.accumulated_dt >= self.intermediate_loss_start + self.intermediate_loss_idx * self.intermediate_loss_every:
                flag = True

        if flag:
            # self.loss_func.compute_U_MSE3D(
            #     *self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data,
            #     *self.pfm_dyn.level_set.mac_alpha[0].data,
            #     time_step=episode_idx + 1,
            # )
            # self.loss_func.compute_pressure3D(
            #     self.pfm_dyn.pfm_grid.grid_p,
            #     *self.pfm_dyn.level_set.mac_alpha[0].data,
            #     *self.pfm_dyn.level_set.mac_types[0].data,
            #     self.pfm_dyn.level_set.cell_index,
            #     self.pfm_dyn.level_set.cell_normal,
            #     delta_t=self.pfm_dyn.curr_dt[episode_idx],
            #     P_step=self.reinit_every // 2 + 1,
            #     loss_idx=self.intermediate_loss_idx,
            # )
            file_path = "dragon1"
            init_func.load_smoke_from_image(
                self.pfm_dyn.pfm_grid.grid_c_auxiliary,
                img_path=f"dataset/character_transform/{file_path}.png",
            )
            # file_path_list = ["R_bold", "A_bold", "P_bold", "H_bold"]
            # file_path = file_path_list[self.intermediate_loss_idx]
            # init_func.load_smoke_from_image(
            #     self.pfm_dyn.pfm_grid.grid_c_auxiliary,
            #     img_path=f"dataset/character_transform/{file_path}.png",
            # )
            print(f"[LOSS] Load goal smoke {file_path}.\n")
            copy2D_with_dst_time(self.pfm_dyn.pfm_grid.grid_c_auxiliary, self.pfm_dyn.pfm_grid.grid_c_goal, 0)
            self.loss_func.compute_smokeAB_MSE2D(
                smoke_a=self.pfm_dyn.pfm_grid.grid_c_ckpt,
                smoke_b=self.pfm_dyn.pfm_grid.grid_c_goal,
                A_step=episode_idx + 1,
                B_step=0,
                loss_idx=self.intermediate_loss_idx,
            )

            # ? debug: add grid_delta_u
            add_central_vector2D_with_time(
                self.pfm_dyn.pfm_wind.grid_delta_u[self.intermediate_loss_idx],
                *self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data,
                factor=0.5,
                t=episode_idx + 1,
            )

            self.intermediate_loss_idx += 1
            self.intermediate_loss_list.append(episode_idx)
            if verbose:
                print(
                    f"[Loss] Compute intermediate loss at time {self.intermediate_loss_start + (self.intermediate_loss_idx - 1) * self.intermediate_loss_every}, episode {episode_idx}.\n"
                )

    def compute_intermediate_loss_grad(self, episode_idx: int, verbose: bool):
        if episode_idx in self.intermediate_loss_list:
            # ? debug: add grid_delta_u
            add_central_vector2D_with_time_adjoint(
                self.pfm_dyn.pfm_wind.grid_delta_u[self.intermediate_loss_list.index(episode_idx)],
                *self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data,
                factor=0.5,
                t=episode_idx + 1,
            )

            # self.loss_func.compute_U_MSE3D.grad(
            #     *self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data,
            #     *self.pfm_dyn.level_set.mac_alpha[0].data,
            #     time_step=episode_idx + 1,
            # )
            # self.loss_func.compute_pressure3D.grad(
            #     self.pfm_dyn.pfm_grid.grid_p,
            #     *self.pfm_dyn.level_set.mac_alpha[0].data,
            #     *self.pfm_dyn.level_set.mac_types[0].data,
            #     self.pfm_dyn.level_set.cell_index,
            #     self.pfm_dyn.level_set.cell_normal,
            #     delta_t=self.pfm_dyn.curr_dt[episode_idx],
            #     P_step=self.reinit_every // 2 + 1,
            #     loss_idx=self.intermediate_loss_list.index(episode_idx),
            # )
            file_path = "dragon1"
            init_func.load_smoke_from_image(
                self.pfm_dyn.pfm_grid.grid_c_auxiliary,
                img_path=f"dataset/character_transform/{file_path}.png",
            )
            # file_path_list = ["R_bold", "A_bold", "P_bold", "H_bold"]
            # file_path = file_path_list[self.intermediate_loss_list.index(episode_idx)]
            # init_func.load_smoke_from_image(
            #     self.pfm_dyn.pfm_grid.grid_c_auxiliary,
            #     img_path=f"dataset/character_transform/{file_path}.png",
            # )
            print(f"[LOSS] Load goal smoke {file_path}.\n")
            copy2D_with_dst_time(self.pfm_dyn.pfm_grid.grid_c_auxiliary, self.pfm_dyn.pfm_grid.grid_c_goal, 0)
            self.loss_func.compute_smokeAB_MSE2D.grad(
                smoke_a=self.pfm_dyn.pfm_grid.grid_c_ckpt,
                smoke_b=self.pfm_dyn.pfm_grid.grid_c_goal,
                A_step=episode_idx + 1,
                B_step=0,
                loss_idx=self.intermediate_loss_list.index(episode_idx),
            )

            if verbose:
                print(f"[Backprop] Compute intermediate loss grad at episode {episode_idx}.\n")

    def compute_loss(self, episode_idx: int, verbose=False):
        # self.loss_func.compute_smokeAB_MSE3D(
        #     smoke_a=self.pfm_dyn.pfm_grid.grid_c_ckpt,
        #     smoke_b=self.pfm_dyn.pfm_grid.grid_c_goal,
        #     A_step=episode_idx,
        #     B_step=0,
        # )
        # self.loss_func.compute_smoke_MSE2D(
        #     smoke=self.pfm_dyn.pfm_grid.grid_c_ckpt,
        #     time_step=episode_idx,
        # )
        # self.loss_func.compute_U_MSE2D(
        #     *self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data,
        #     *self.pfm_dyn.level_set.mac_alpha[0].data
        #     time_step=episode_idx,
        # )
        # self.loss_func.compute_UV_MSE3D(
        #     *self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data,
        #     *self.pfm_dyn.pfm_wind.mac_goal_u.data,
        #     u_step=episode_idx,
        #     v_step=0,
        # )
        # self.loss_func.compute_U_MSE3D(
        #     *self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data,
        #     *self.pfm_dyn.level_set.mac_alpha[0].data,
        #     time_step=episode_idx,
        # )
        # self.loss_func.compute_pressure3D(
        #     self.pfm_dyn.pfm_grid.grid_p,
        #     *self.pfm_dyn.level_set.mac_alpha[0].data,
        #     *self.pfm_dyn.level_set.mac_types[0].data,
        #     self.pfm_dyn.level_set.cell_index,
        #     self.pfm_dyn.level_set.cell_normal,
        #     delta_t=self.fixed_dt,
        #     P_step=self.reinit_every // 2 + 1,
        #     loss_idx=0,
        # )
        # self.intermediate_loss_list.append(episode_idx)

        # self.loss_func.compute_pressure_final3D(
        #     N=len(self.intermediate_loss_list),
        # )

        # * Calculated in intermediate steps

        # compute the final loss
        self.loss_func.compute_loss(
            # param_list=self.pfm_dyn.level_set.get_parameter(),
            param_list=self.pfm_dyn.pfm_wind.get_parameter(),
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
        # * Initialize the scene
        self.load_initial_state()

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

                # * gradient descent
                self.optimizer.step()

                # * clear the gradient
                self.clear_grad()

                print(f"[Iter] Done with iteration {iter}\n")

            # Visualization
            if self.use_visualize_loss:
                self.visualize_loss()

        # ? debug: save time
        time_path = os.path.join(self.logsdir, "time_list.json")
        with open(time_path, "w", encoding="utf-8") as f:
            json.dump(self.pfm_dyn.time_list, f, indent=4, ensure_ascii=False)

        # ? debug: save mem
        mem_path = os.path.join(self.logsdir, "mem_list.json")
        with open(mem_path, "w", encoding="utf-8") as f:
            json.dump(self.pfm_dyn.mem_dict, f, indent=4, ensure_ascii=False)

    def sim_fn(self, params_list: list[np.ndarray], mode: str = "0-order"):
        # * Initialize the scene
        self.load_initial_state(params_list)

        # * Simulation process
        if mode == "0-order":
            self.loss_func.reset()
            self.forward()

            return self.loss_func.loss[None]

        elif mode == "1-order":
            self.clear_grad()
            self.loss_func.reset()
            with ti.ad.Tape(loss=self.loss_func.loss, validation=False):
                self.forward()

            return self.loss_func.loss[None], [l.grad.to_numpy() for l in self.optimizer.params_list]

        else:
            raise ValueError(f"Unknown mode: {mode}")

    def grid_search(self):
        """
        Grid search different initial state.
        """
        param_list = np.linspace(-1.4, 1.6, 20)
        # param_list = [-0.77, 0.0]  # 2.05955679 2.06094183
        print("Grid search parameters:", param_list)

        for param in param_list:
            print(f"[Search] Start parameter {param}\n")

            # ? debug
            self.diy1 = param

            self.load_initial_state()

            self.loss_func.reset()

            self.forward()

        print("Grid search parameters:", param_list)

    def run_grid(self):
        N = 20
        top_k = 4
        save_path = os.path.join(self.ckptdir, "grid_search_topk.json")

        top_results = []

        for rand_seed in range(N):
            loss = self.sim_fn([rand_seed], mode="0-order")

            # save top k params
            top_results.append({"seed": rand_seed, "loss": float(loss)})
            top_results = sorted(top_results, key=lambda x: x["loss"])[:top_k]
            with open(save_path, "w") as f:
                json.dump(top_results, f, indent=2)

    def run_cma_es(self):
        # -----------------------------
        # 1. Flatten initial parameters
        # -----------------------------
        init_params_list = self.optimizer.params_list
        flat_params = [p.to_numpy().ravel() for p in init_params_list]
        shapes = [p.shape for p in init_params_list]
        sizes = [np.prod(p.shape) for p in init_params_list]

        init_mean = np.concatenate(flat_params)

        # -----------------------------
        # 2. CMA-ES hyperparameters
        # -----------------------------
        sigma = 0.3
        max_iter = 25
        popsize = 8
        seed = 42
        bounds = None

        # -----------------------------
        # 3. Define objective function
        # -----------------------------
        def evaluate(x_flat: np.ndarray):
            new_params_list = []
            cursor = 0
            for shape, size in zip(shapes, sizes):
                new_params_list.append(x_flat[cursor : cursor + size].reshape(shape))
                cursor += size
            loss = self.sim_fn(new_params_list, mode="0-order")
            return float(loss)

        # -----------------------------
        # 4. Initialize CMA-ES
        # -----------------------------
        options = {
            "maxiter": max_iter,
            "popsize": popsize,
            "seed": seed,
            "verb_disp": 1,
            "bounds": bounds,
        }
        es = cma.CMAEvolutionStrategy(init_mean, sigma, options)

        # -----------------------------
        # 5. Prepare log arrays
        # -----------------------------
        mean_history = []
        sigma_history = []
        best_f_history = []
        cov_diag_history = []

        # -----------------------------
        # 6. Optimization loop
        # -----------------------------
        best_x, best_f = None, float("inf")
        gen = 0

        while not es.stop():
            candidates = es.ask()
            fitnesses = [evaluate(np.array(c)) for c in candidates]
            es.tell(candidates, fitnesses)

            # record info
            mean = np.copy(es.result.xbest)
            sigma = es.sigma
            f_min = min(fitnesses)
            cov_diag = np.diag(es.C)

            mean_history.append(mean)
            sigma_history.append(sigma)
            best_f_history.append(f_min)
            cov_diag_history.append(cov_diag)

            # save incremental log
            log_data = {
                "sigma_history": sigma_history,
                "best_f_history": best_f_history,
                "mean_history": [m.tolist() for m in mean_history],
                "cov_diag_history": [c.tolist() for c in cov_diag_history],
            }

            with open(self.ckptdir + "/cma_es_log.json", "w") as f:
                json.dump(log_data, f, indent=2)

            if f_min < best_f:
                best_f = f_min
                best_x = np.array(candidates[int(np.argmin(fitnesses))])

            print(f"[Gen {gen}] best_f = {f_min:.6f}, sigma = {sigma:.4f}")
            gen += 1
            es.disp()

        es.result_pretty()

        # -----------------------------
        # 7. Write back best parameters
        # -----------------------------
        cursor = 0
        for p, shape, size in zip(self.optimizer.params_list, shapes, sizes):
            arr = best_x[cursor : cursor + size].reshape(shape)
            p.from_numpy(arr)
            cursor += size

        print(f"\n✅ CMA-ES finished. Best loss = {best_f:.6f}")

    def run_bo(self):
        # -----------------------------
        # 1. Flatten parameter structure
        # -----------------------------
        init_params_list = self.optimizer.params_list
        flat_params = [p.to_numpy().ravel() for p in init_params_list]
        shapes = [p.shape for p in init_params_list]
        sizes = [np.prod(p.shape) for p in init_params_list]

        total_dim = sum(sizes)
        init_point = np.concatenate(flat_params)

        # -----------------------------
        # 2. Define parameter bounds
        # -----------------------------
        # TODO: Need to be set each time
        space = [BO_Real(-3.14, 3.14, name=f"x{i}") for i in range(total_dim)]

        # -----------------------------
        # 3. Initialize BO optimizer
        # -----------------------------
        optimizer = BO_Optimizer(
            dimensions=space,
            base_estimator="GP",  # Gaussian Process
            acq_func="EI",  # Expected Improvement
            acq_optimizer="auto",
            random_state=42,
        )

        # -----------------------------
        # 4. Hyperparameters
        # -----------------------------
        n_initial_points = 8
        n_iter = 100
        save_dir = self.ckptdir
        os.makedirs(save_dir, exist_ok=True)
        json_path = os.path.join(save_dir, "bo_log.json")

        # -----------------------------
        # 5. Define evaluation function
        # -----------------------------
        def evaluate(x_flat: np.ndarray):
            new_params_list = []
            cursor = 0
            for shape, size in zip(shapes, sizes):
                new_params_list.append(x_flat[cursor : cursor + size].reshape(shape))
                cursor += size
            loss = self.sim_fn(new_params_list, mode="0-order")
            return float(loss)

        # -----------------------------
        # 6. Main optimization loop
        # -----------------------------
        loss_history = []
        best_f, best_x = float("inf"), None

        for step in range(n_iter):
            x_next = optimizer.ask()  # suggest next point
            y_next = evaluate(np.array(x_next))

            if np.isnan(y_next):
                print(f"[BO] Step {step+1}: ⚠️ loss = NaN, skipping...")
                continue

            optimizer.tell(x_next, y_next)
            loss_history.append(y_next)

            if y_next < best_f:
                best_f = y_next
                best_x = np.array(x_next)

            print(f"[BO] Step {step+1}/{n_iter}, loss={y_next:.6f}, best={best_f:.6f}")

            # -----------------------------
            # Save JSON progress
            # -----------------------------
            log_data = {
                "step": step + 1,
                "loss_history": loss_history,
                "current_loss": y_next,
                "best_f": best_f,
                "best_x": best_x.tolist() if best_x is not None else None,
            }
            with open(json_path, "w") as f:
                json.dump(log_data, f, indent=2)

        # -----------------------------
        # 7. Write back best parameters
        # -----------------------------
        if best_x is not None:
            cursor = 0
            for p, shape, size in zip(self.optimizer.params_list, shapes, sizes):
                arr = best_x[cursor : cursor + size].reshape(shape)
                p.from_numpy(arr)
                cursor += size

        print(f"\n✅ BO finished. Best loss = {best_f:.6f}")

    def run_hybrid_bo(self):
        def unflatten(x_flat, shapes, sizes):
            res, cursor = [], 0
            for shape, size in zip(shapes, sizes):
                res.append(x_flat[cursor : cursor + size].reshape(shape))
                cursor += size
            return res

        # =============================
        # 1. Setup
        # =============================
        n_global = 20  # Global BO iterations
        n_local = 3  # Local leap loops per global step
        n_grad = 10  # Gradient descent steps
        pop_size = 8  # Candidates per local step

        # Flatten parameter structure
        init_params_list = self.optimizer.params_list
        flat_params = [p.to_numpy().ravel() for p in init_params_list]
        shapes = [p.shape for p in init_params_list]
        sizes = [np.prod(p.shape) for p in init_params_list]
        total_dim = sum(sizes)
        init_mean = np.concatenate(flat_params)

        # Initialize GP-based optimizer
        space = [(-3.14, 3.14)] * total_dim
        bo = BO_Optimizer(space, base_estimator="GP", acq_func="EI", random_state=42)

        best_x, best_f = init_mean, float("inf")

        # =============================
        # 2. Global Search loop
        # =============================
        for n in range(n_global):
            x_next = bo.ask()  # BO propose
            f_next = self.sim_fn(unflatten(x_next, shapes, sizes), mode="0-order")
            bo.tell(x_next, f_next)
            if f_next < best_f:
                best_x, best_f = np.array(x_next), f_next
            print(f"[Global {n}] BO suggest loss = {f_next:.6f}")

            # =============================
            # 3. Semi-local refinement
            # =============================
            for i in range(n_local):
                # (1) sample around best_x
                candidates = best_x + 0.1 * np.random.randn(pop_size, total_dim)
                losses = [self.sim_fn(unflatten(c, shapes, sizes), mode="0-order") for c in candidates]
                s1 = candidates[np.argmin(losses)]  # pick best candidate

                # (2) gradient descent refinement
                s = np.copy(s1)
                prev_loss = float("inf")
                for j in range(n_grad):
                    loss, grads = self.sim_fn(unflatten(s, shapes, sizes), mode="1-order")
                    grad_flat = np.concatenate([g.ravel() for g in grads])
                    s -= 0.05 * grad_flat  # learning rate = 0.05
                    if abs(prev_loss - loss) < 1e-4:
                        break
                    prev_loss = loss

                if loss < best_f:
                    best_x, best_f = s, loss

                print(f"  [Local {i}] refined loss = {loss:.6f}")

        # =============================
        # 4. Write back best params
        # =============================
        cursor = 0
        for p, shape, size in zip(self.optimizer.params_list, shapes, sizes):
            arr = best_x[cursor : cursor + size].reshape(shape)
            p.from_numpy(arr)
            cursor += size

        print(f"\n✅ Hybrid BO finished. Best loss = {best_f:.6f}")

    def test(self):
        # basic fields
        u_x0, u_y0, u_z0 = (
            self.pfm_dyn.pfm_grid.mac_u.data[0],
            self.pfm_dyn.pfm_grid.mac_u.data[1],
            self.pfm_dyn.pfm_grid.mac_u.data[2],
        )
        psi_x = self.pfm_dyn.pfm_grid.mac_phi.data[0]
        T_x = self.pfm_dyn.pfm_grid.mac_F.data[0]
        dt = self.fixed_dt
        tU_in = 0
        tU_mid = 0
        tU_out = 1

        # timing
        import tqdm

        iters = 100

        # * forward RK4_grid
        self.pfm_dyn.RK4_grid(
            psi_x,
            T_x,
            u_x0,
            u_y0,
            u_z0,
            dt,
            tU_in,
            tU_mid,
            tU_out,
        )
        ti.sync()
        start_time = time.time()
        for i in tqdm.tqdm(range(iters)):
            self.pfm_dyn.RK4_grid(
                psi_x,
                T_x,
                u_x0,
                u_y0,
                u_z0,
                dt,
                tU_in,
                tU_mid,
                tU_out,
            )
        ti.sync()
        end_time = time.time()
        avg_time1 = (end_time - start_time) / iters
        print(f"[Test] RK4_grid average time over {iters} iterations: {avg_time1:.6f} seconds.\n")

        # * backward RK4_grid
        self.pfm_dyn.RK4_grid_adjoint(
            psi_x,
            T_x,
            u_x0,
            u_y0,
            u_z0,
            dt,
            tU_in,
            tU_mid,
            tU_out,
        )
        ti.sync()
        start_time = time.time()
        for i in tqdm.tqdm(range(iters)):
            self.pfm_dyn.RK4_grid_adjoint(
                psi_x,
                T_x,
                u_x0,
                u_y0,
                u_z0,
                dt,
                tU_in,
                tU_mid,
                tU_out,
            )
        ti.sync()
        end_time = time.time()
        avg_time2 = (end_time - start_time) / iters
        print(f"[Test] RK4_grid_adjoint average time over {iters} iterations: {avg_time2:.6f} seconds.\n")
        print("Ratio (adjoint / forward): ", avg_time2 / avg_time1)

        # * backward RK4_grid
        self.pfm_dyn.RK4_grid_adjoint_reduced(
            psi_x,
            T_x,
            u_x0,
            u_y0,
            u_z0,
            dt,
            tU_in,
            tU_mid,
            tU_out,
        )
        ti.sync()
        start_time = time.time()
        for i in tqdm.tqdm(range(iters)):
            self.pfm_dyn.RK4_grid_adjoint_reduced(
                psi_x,
                T_x,
                u_x0,
                u_y0,
                u_z0,
                dt,
                tU_in,
                tU_mid,
                tU_out,
            )
        ti.sync()
        end_time = time.time()
        avg_time3 = (end_time - start_time) / iters
        print(f"[Test] RK4_grid_adjoint average time over {iters} iterations: {avg_time3:.6f} seconds.\n")
        print("Ratio (adjoint / forward): ", avg_time3 / avg_time1)
