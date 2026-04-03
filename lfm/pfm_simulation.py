import taichi as ti
import numpy as np

from pfm_dynamics import PfmDynamics
from loss_func import LossFunc
from optimizer import TorchAdamOptimizer, TorchSGDOptimizer, AdamOptimizer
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
        # self.optimizer = TorchSGDOptimizer(
        #     # params_list=self.pfm_dyn.level_set.get_parameter(),  # TODO: Need to be set each time
        #     params_list=self.pfm_dyn.pfm_wind.get_parameter(),
        #     total_steps=self.N_iters,
        #     lr=self.learning_rate,
        #     momentum=0.9,
        #     dampening=0.0,
        #     weight_decay=0.0,
        #     nesterov=False,
        #     warmup_steps=int(self.N_iters * 0.1),
        # )

        # visualization
        self.frame_energy = np.zeros(max(self.total_steps + 1, self.N_iters + 1))

    ############################
    ### Initialization Phase ###
    ############################

    def load_initial_state(self, params_list=None):
        print("[LOAD] Loading the initial state")
        # * set initial velocity controller
        self.pfm_dyn.pfm_wind.init_control_params(ctr_X0=self.pfm_dyn.pfm_grid.ctr_X0)
        # ? debug
        if self.file_path is not None:
            # self.pfm_dyn.pfm_wind.load_ckpts(self.file_path)
            self.pfm_dyn.pfm_wind.load_ckpts_low_res(self.file_path)

        # * set initial level set controller
        self.pfm_dyn.level_set.init_control_params()

        print("[LOAD] Done\n")

    @ti.ad.grad_replaced
    def init_scene(self):
        print("[INIT] Start initialization")
        # * Initialize the levelset
        self.pfm_dyn.level_set.init_levelset()

        # ? ensure the goal velocity field is divergence-free
        self.pfm_dyn.solver.Poisson(
            mac_u=self.pfm_dyn.pfm_wind.mac_goal_u,
            pressure=self.pfm_dyn.pfm_grid.grid_p,
            t=0,
        )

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
        # ? debug: directly copy mac_init_u to mac_u
        # for d in range(self.dim):
        #     copy2D_with_time(self.pfm_dyn.pfm_wind.mac_init_u.data[d], self.pfm_dyn.pfm_grid.mac_u.data[d], 0, 0)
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
        # ? debug: directly copy mac_init_u to mac_u
        # for d in range(self.dim):
        #     copy2D_with_time(self.pfm_dyn.pfm_wind.mac_init_u.data[d], self.pfm_dyn.pfm_grid.mac_u.data[d], 0, 0)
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

        # ? debug: directly copy mac_init_u to mac_u
        # for d in range(self.dim):
        #     copy2D_with_time.grad(self.pfm_dyn.pfm_wind.mac_init_u.data[d], self.pfm_dyn.pfm_grid.mac_u.data[d], 0, 0)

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
            # np.savez(
            #     os.path.join(self.griddir, f"grid_{frame_idx}.npz"),
            #     mac_ux = self.pfm_dyn.pfm_grid.mac_uprime.data[0].to_numpy()[inner_idx],
            #     mac_uy = self.pfm_dyn.pfm_grid.mac_uprime.data[1].to_numpy()[inner_idx],
            # )

            # ? debug: save the goal grid velocity field
            get_central_vector2D_with_time_and_alpha(
                *self.pfm_dyn.pfm_wind.mac_goal_u.data,
                self.pfm_dyn.pfm_grid.grid_u,
                *self.pfm_dyn.level_set.mac_alpha[0].data,
                t=0,
            )
            curl2D(self.pfm_dyn.pfm_grid.grid_u, self.pfm_dyn.pfm_grid.grid_w, self.pfm_dyn.dx)
            write_grid_vtk(
                self.pfm_dyn.pfm_grid.res,
                self.pfm_dyn.pfm_grid.dx,
                {
                    "u": self.pfm_dyn.pfm_grid.grid_u,
                    "vort": self.pfm_dyn.pfm_grid.grid_w,
                },
                self.griddir + "/grid_goal_u_" + str(frame_idx),
            )

            # ? debug: save the initial velocity field
            # get_central_vector2D_with_time_and_alpha(
            #     *self.pfm_dyn.pfm_wind.mac_init_u.data,
            #     self.pfm_dyn.pfm_grid.grid_u,
            #     *self.pfm_dyn.level_set.mac_alpha[0].data,
            #     t=0,
            # )
            copy_to(self.pfm_dyn.pfm_wind.grid_init_u, self.pfm_dyn.pfm_grid.grid_u) # use grid_init_u directly
            curl2D(self.pfm_dyn.pfm_grid.grid_u, self.pfm_dyn.pfm_grid.grid_w, self.pfm_dyn.dx)
            write_grid_vtk(
                self.pfm_dyn.pfm_grid.res,
                self.pfm_dyn.pfm_grid.dx,
                {
                    "u": self.pfm_dyn.pfm_grid.grid_u,
                    "vort": self.pfm_dyn.pfm_grid.grid_w,
                },
                self.griddir + "/grid_init_u_" + str(frame_idx),
            )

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

        # write_grid_vtk(
        #     self.pfm_dyn.pfm_grid.c_res,
        #     self.pfm_dyn.pfm_grid.c_dx,
        #     {
        #         "c": self.pfm_dyn.pfm_grid.grid_c.grad.to_numpy()[inner_idx],
        #     },
        #     self.backdir + "/smoke_grad_" + str(i),
        # )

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
            # self.loss_func.compute_vort_ctr_MSE2D(
            #     self.pfm_dyn.pfm_grid.vortex_locations,
            #     self.pfm_dyn.pfm_wind.vortex_locations_goal,
            #     time_step=episode_idx + 1,
            # )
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
            self.intermediate_loss_idx += 1
            self.intermediate_loss_list.append(episode_idx)
            if verbose:
                print(
                    f"[Loss] Compute intermediate loss at time {self.intermediate_loss_start + (self.intermediate_loss_idx - 1) * self.intermediate_loss_every}, episode {episode_idx}.\n"
                )

    def compute_intermediate_loss_grad(self, episode_idx: int, verbose: bool):
        if episode_idx in self.intermediate_loss_list:
            # self.loss_func.compute_vort_ctr_MSE2D.grad(
            #     self.pfm_dyn.pfm_grid.vortex_locations,
            #     self.pfm_dyn.pfm_wind.vortex_locations_goal,
            #     time_step=episode_idx + 1,
            # )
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
        # self.loss_func.compute_vort_ctr_MSE2D(
        #     self.pfm_dyn.pfm_grid.vortex_locations,
        #     self.pfm_dyn.pfm_wind.vortex_locations_goal,
        #     time_step=episode_idx,
        # )
        self.loss_func.compute_UV_MSE2D(
            *self.pfm_dyn.pfm_grid.mac_uprime_ckpt.data,
            *self.pfm_dyn.pfm_wind.mac_goal_u.data,
            u_step=episode_idx,
            v_step=0,
        )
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