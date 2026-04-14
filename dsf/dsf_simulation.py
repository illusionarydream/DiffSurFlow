import taichi as ti
import numpy as np

from dsf_dynamics import DsfDynamics
from loss_func import LossFunc
from optimizer import TorchAdamOptimizer

from taichi_utils import *
from mgpcg import *
from io_utils import *

from write_vtk import write_grid_vtk

import matplotlib.pyplot as plt
import os
import json


@ti.data_oriented
class Simulator:
    def __init__(self, config):
        # Load all config values automatically
        for key, value in config.items():
            setattr(self, key, value)

        # TODO: Need to be set each time
        # Parameter extensions
        self.coarse_scale = int(self.diy1 + eps)
        self.learning_rate = self.diy2

        # Interval steps between two checkpoints
        assert self.total_steps % self.reinit_every == 0, "total_steps should be divisible by reinit_every"
        self.episodes_num = self.total_steps // self.reinit_every
        self.steps_shape = (
            self.reinit_every + 2,  # +2 for robustness
            self.episodes_num + 2,
        )
        print("Total steps:", self.total_steps, "reinit every num:", self.reinit_every, "episodes num:", self.episodes_num)

        # * ================== START INITIALIZATION ================== * #
        # Forward simulation
        self.dsf_dyn = DsfDynamics(
            {
                "dim": self.dim,
                "res": self.res,
                "N": self.reinit_every,
                "steps_shape": self.steps_shape,
                "use_gradient_descent": self.use_gradient_descent,
                #
                # TODO: Need to be set for each time
                "boundary_type": "no inlet",
                "velocity_type": "coarse_grid_control + 2x2 checkerboard",
                "shape_type": "dirichlet",
                #
                # Whether to do shape optimization or velocity control
                "use_update_alpha": self.use_update_alpha,
                # Used for multi-resolution velocity control
                "coarse_scale": self.coarse_scale,
            }
        )

        # Backward optimization
        self.loss_list = []
        self.loss_func = LossFunc(dim=self.dim)
        self.intermediate_loss_idx = 0
        self.intermediate_loss_list = []

        if self.use_update_alpha:
            # ? Case1: Shape optimization
            provider = self.dsf_dyn.level_set.get_parameter()
        else:
            # ? Case2: Velocity control
            provider = self.dsf_dyn.dsf_wind.get_parameter()
        self.optimizer = TorchAdamOptimizer(
            params_list=provider,
            lr=self.learning_rate,
            betas=(0.9, 0.999),
            warmup_steps=self.N_iters * 0.1,
            smoothing_K=0,
            sigma=0.001,
        )

        # Visualization
        self.frame_energy = np.zeros(max(self.total_steps + 1, self.N_iters + 1))

        # Define function dimension
        if self.dim == 2:
            self.split_central_vector_with_time = split_central_vector2D_with_time
            self.split_central_vector_with_time_adjoint = split_central_vector2D_with_time_adjoint
            self.copy_with_time = copy2D_with_time
            self.get_central_vector_with_time_and_alpha = get_central_vector2D_with_time_and_alpha
            self.curl = curl2D
        elif self.dim == 3:
            self.split_central_vector_with_time = split_central_vector3D_with_time
            self.split_central_vector_with_time_adjoint = split_central_vector3D_with_time_adjoint
            self.copy_with_time = copy3D_with_time
            self.get_central_vector_with_time_and_alpha = get_central_vector3D_with_time_and_alpha
            self.curl = curl3D

    ############################
    ### Initialization Phase ###
    ############################

    def load_initial_state(self, params_list=None):
        print("[LOAD] Loading the initial state")
        # * Set initial velocity controller
        self.dsf_dyn.dsf_wind.init_control_params(ctr_X0=self.dsf_dyn.dsf_grid.ctr_X0)

        # * Set initial level set controller
        self.dsf_dyn.level_set.init_control_params()

        if self.file_path is not None:
            if self.use_update_alpha:
                # ? Case1: Load the shape optimization checkpoint
                self.dsf_dyn.level_set.load_ckpts(self.file_path)
            else:
                # ? Case2: Load the velocity control checkpoint
                # self.dsf_dyn.dsf_wind.load_ckpts(self.file_path)
                self.dsf_dyn.dsf_wind.load_ckpts_low_res(self.file_path)

        print("[LOAD] Done\n")

    @ti.ad.grad_replaced
    def init_scene(self):
        print("[INIT] Start initialization")
        # * Initialize the levelset
        self.dsf_dyn.level_set.init_levelset()

        # TODO: Need to be set each time
        # ? Ensure the goal velocity field is divergence-free
        self.split_central_vector_with_time(
            self.dsf_dyn.dsf_wind.grid_goal_u,
            *self.dsf_dyn.dsf_wind.mac_goal_u.data,
            t=0,
        )
        self.dsf_dyn.solver.Poisson(
            mac_u=self.dsf_dyn.dsf_wind.mac_goal_u,
            pressure=self.dsf_dyn.dsf_grid.grid_p,
            t=0,
            p_t=0,
        )

        # * Initialize the velocity
        # Initialize grid_init_u
        self.dsf_dyn.dsf_wind.init_initial_velocity(
            ctr_X0=self.dsf_dyn.dsf_grid.ctr_X0,
        )
        # grid_init_u -> mac_u*[0]
        self.split_central_vector_with_time(
            self.dsf_dyn.dsf_wind.grid_init_u,
            *self.dsf_dyn.dsf_grid.mac_u.data,
            t=0,
        )
        # Poisson solve to get mac_u[0]
        self.dsf_dyn.solver.Poisson(
            mac_u=self.dsf_dyn.dsf_grid.mac_u,
            pressure=self.dsf_dyn.dsf_grid.grid_p,
            t=0,
            p_t=0,
        )

        # Save to the checkpoint: mac_u[0] -> mac_u_ckpt[0]
        self.dsf_dyn.save_checkpoint(tU=0, tC=0)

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
        self.dsf_dyn.dsf_wind.init_initial_velocity(
            ctr_X0=self.dsf_dyn.dsf_grid.ctr_X0,
        )
        self.split_central_vector_with_time(
            self.dsf_dyn.dsf_wind.grid_init_u,
            *self.dsf_dyn.dsf_grid.mac_u.data,
            t=0,
        )
        self.dsf_dyn.solver.Poisson(
            mac_u=self.dsf_dyn.dsf_grid.mac_u,
            pressure=self.dsf_dyn.dsf_grid.grid_p,
            t=0,
            p_t=0,
        )

        # * Backpropagation of the initial state
        # mac_u_staging[0].grad -> mac_u_adj[out]
        self.dsf_dyn.save_checkpoint_grad()

        # mac_u_adj[out] -> upstream controller adjoints
        self.dsf_dyn.solver.Poisson_adjoint(
            mac_u=self.dsf_dyn.dsf_grid.mac_u,
            mac_u_adj=self.dsf_dyn.dsf_grid.mac_u_adj,
            pressure=self.dsf_dyn.dsf_grid.grid_p,
            t=0,
            p_t=0,
            adj_t=self.dsf_dyn.mac_u_adj_out,
            use_update_alpha=self.use_update_alpha,
        )

        if self.use_update_alpha:
            # ? Case1: Shape optimization
            # mac_alpha.grad -> controller.grad
            self.dsf_dyn.level_set.init_levelset_grad()
        else:
            # ? Case2: Velocity control
            # mac_u_adj[out] -> grid_init_u.grad
            self.split_central_vector_with_time_adjoint(
                self.dsf_dyn.dsf_wind.grid_init_u,
                *self.dsf_dyn.dsf_grid.mac_u_adj.data,
                t=self.dsf_dyn.mac_u_adj_out,
            )

            # grid_init_u.grad -> controller.grad
            self.dsf_dyn.dsf_wind.init_initial_velocity_grad(
                ctr_X0=self.dsf_dyn.dsf_grid.ctr_X0,
            )

        if self.backward_verbose:
            print("[Backprop] Done with initialization\n")

    ###########################
    ### Visualization Phase ###
    ###########################

    def visualize_forward(self, frame_idx: int, inner_idx: int):
        # * Output the grid velocity and vorticity
        self.get_central_vector_with_time_and_alpha(
            *self.dsf_dyn.dsf_grid.mac_u.data,
            self.dsf_dyn.dsf_grid.grid_u,
            *self.dsf_dyn.level_set.mac_alpha[0].data,
            t=inner_idx,
        )
        self.curl(
            self.dsf_dyn.dsf_grid.grid_u,
            self.dsf_dyn.dsf_grid.grid_w,
            self.dsf_dyn.dx,
        )

        # * Output the energy of the frame
        u_np = self.dsf_dyn.dsf_grid.mac_u.to_numpy(inner_idx)
        if self.dim == 2:
            energy = np.sum(u_np[0] ** 2) / ((self.dsf_dyn.res[0] + 1) * self.dsf_dyn.res[1]) + np.sum(u_np[1] ** 2) / (
                self.dsf_dyn.res[0] * (self.dsf_dyn.res[1] + 1)
            )
        else:
            energy = (
                np.sum(u_np[0] ** 2) / ((self.dsf_dyn.res[0] + 1) * self.dsf_dyn.res[1] * self.dsf_dyn.res[2])
                + np.sum(u_np[1] ** 2) / (self.dsf_dyn.res[0] * (self.dsf_dyn.res[1] + 1) * self.dsf_dyn.res[2])
                + np.sum(u_np[2] ** 2) / (self.dsf_dyn.res[0] * self.dsf_dyn.res[1] * (self.dsf_dyn.res[2] + 1))
            )
        self.frame_energy[frame_idx] = energy
        np.save(f"{self.energydir}/energy.npy", self.frame_energy)
        print(f"energy of frame {frame_idx} is {energy}")

        # * Output the grid velocity, vorticity, and pressure
        if self.use_save_grid:
            # Grid vorticity and grid velocity
            write_grid_vtk(
                self.dsf_dyn.dsf_grid.res,
                self.dsf_dyn.dsf_grid.dx,
                {
                    "u": self.dsf_dyn.dsf_grid.grid_u,
                    "vort": self.dsf_dyn.dsf_grid.grid_w,
                    "p": self.dsf_dyn.dsf_grid.grid_p.to_numpy()[inner_idx],
                },
                self.griddir + "/cell_" + str(frame_idx),
            )

            # TODO: Need to be set each time
            # ? Debug: Save the goal grid velocity field
            # copy_to(self.dsf_dyn.dsf_wind.grid_goal_u, self.dsf_dyn.dsf_grid.grid_u)
            # self.curl(self.dsf_dyn.dsf_grid.grid_u, self.dsf_dyn.dsf_grid.grid_w, self.dsf_dyn.dx)
            # write_grid_vtk(
            #     self.dsf_dyn.dsf_grid.res,
            #     self.dsf_dyn.dsf_grid.dx,
            #     {
            #         "u": self.dsf_dyn.dsf_grid.grid_u,
            #         "vort": self.dsf_dyn.dsf_grid.grid_w,
            #     },
            #     self.griddir + "/grid_goal_u_" + str(frame_idx),
            # )

            # ? Debug: Save the initial velocity field
            # copy_to(self.dsf_dyn.dsf_wind.grid_init_u, self.dsf_dyn.dsf_grid.grid_u)
            # self.curl(self.dsf_dyn.dsf_grid.grid_u, self.dsf_dyn.dsf_grid.grid_w, self.dsf_dyn.dx)
            # write_grid_vtk(
            #     self.dsf_dyn.dsf_grid.res,
            #     self.dsf_dyn.dsf_grid.dx,
            #     {
            #         "u": self.dsf_dyn.dsf_grid.grid_u,
            #         "vort": self.dsf_dyn.dsf_grid.grid_w,
            #     },
            #     self.griddir + "/grid_init_u_" + str(frame_idx),
            # )

        # * Output the checkpoint: MAC velocity
        if self.use_save_ckpt:

            if self.use_gradient_descent:
                if self.use_update_alpha:
                    # ? Case1: Save the shape optimization checkpoint
                    self.dsf_dyn.level_set.save_ckpts(
                        os.path.join(self.ckptdir, f"ckpt_{frame_idx}.npz"),
                    )
                else:
                    # ? Case2: Save the velocity control checkpoint
                    # Save control parameters
                    self.dsf_dyn.dsf_wind.save_ckpts(
                        os.path.join(self.ckptdir, f"ckpt_{frame_idx}.npz"),
                    )
            else:
                # Save grid_u
                np.save(
                    os.path.join(self.ckptdir, f"ckpt_{frame_idx}.npz"),
                    self.dsf_dyn.dsf_grid.grid_u.to_numpy(),
                )

        # * Output the phi (SDF) field
        if self.use_save_levelset:
            self.dsf_dyn.level_set.save_levelset(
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

    ########################
    ### Simulation Phase ###
    ########################

    @ti.ad.grad_replaced
    def one_episode(self, episode_idx: int, frame_idx: list):
        def visualize_inner(inner_idx: int):
            total_idx = episode_idx * self.reinit_every + inner_idx
            print(f"[Forward] Start episode {episode_idx}, total idx {total_idx}, inner steps {inner_idx}.\n")

            if not self.use_visualization:
                return

            # Mode1: Backward simulation
            if self.use_gradient_descent and total_idx + 1 == self.total_steps:
                self.visualize_forward(frame_idx=frame_idx[0], inner_idx=inner_idx + 1)

            # Mode2: Forward simulation
            if not self.use_gradient_descent and total_idx % self.visualize_every == 0:
                self.visualize_forward(frame_idx=frame_idx[0], inner_idx=inner_idx + 1)
                frame_idx[0] += 1

        def compute_dt():
            # Use the total step
            dt = self.fixed_dt if not self.use_CFL else self.dsf_dyn.calculate_CFL(tU=0, CFL=self.CFL)

            self.dsf_dyn.curr_dt[episode_idx] = dt
            return dt

        start_time = time.time()

        # Load the checkpoint: mac_u_ckpt[episode_idx] -> mac_u[0]
        self.dsf_dyn.load_checkpoint(tU=0, tC=episode_idx)

        # * CFL Condition: inner step in the same episode uses the same dt
        dt = compute_dt()
        self.dsf_dyn.accumulated_dt += dt * self.reinit_every  # Accumulated dt
        print(f"[Time] accumulated dt: {self.dsf_dyn.accumulated_dt}.\n")

        # * Stage1: Velocity Advance.
        for inner_idx in range(0, self.reinit_every):
            self.dsf_dyn.advection(dt=dt, tU=inner_idx)

            # Visualization
            visualize_inner(inner_idx)

        # * Stage2: Flow Map Evolution
        self.dsf_dyn.march_flowmap(dt=dt, N=self.reinit_every)

        # * Stage3: Reinitialization
        self.dsf_dyn.BFECC(dt=dt, N=self.reinit_every)

        # Compute intermediate loss
        if self.use_gradient_descent:
            self.compute_intermediate_loss(episode_idx, True)

        # Save the checkpoint: mac_u[reinit_every + 1] -> mac_u_ckpt[episode_idx + 1]
        self.dsf_dyn.save_checkpoint(tU=self.reinit_every + 1, tC=episode_idx + 1)

        ti.sync()
        end_time = time.time()
        print(f"[Forward] Episode {episode_idx} took {end_time - start_time:.4f} seconds.\n")
        self.dsf_dyn.time_list["Forward"].append((end_time - start_time) / self.reinit_every)

    @ti.ad.grad_for(one_episode)
    def one_episode_grad(self, episode_idx: int, frame_idx: list):

        def recover(dt):
            self.dsf_dyn.load_checkpoint(tU=0, tC=episode_idx, use_fast_recover=self.use_fast_recover)
            for inner_idx in range(0, self.reinit_every):
                self.dsf_dyn.advection(dt=dt, tU=inner_idx, use_fast_recover=self.use_fast_recover)
            if not self.use_fast_recover:  # Fast recover also restores the flow-map fields.
                self.dsf_dyn.march_flowmap(dt=dt, N=self.reinit_every)
            self.dsf_dyn.BFECC(dt=dt, N=self.reinit_every, use_fast_recover=self.use_fast_recover)

        def backward(dt):
            # mac_u_staging[0].grad -> mac_u_adj[out]
            self.dsf_dyn.save_checkpoint_grad()

            # Intermediate loss
            self.compute_intermediate_loss_grad(episode_idx, True)

            # * PASS1: final velocity -> initial velocity, flow-map-related variables
            self.dsf_dyn.BFECC_grad(dt=dt, N=self.reinit_every)

            # * PASS2: final velocity -> flow-map-related variables -> initial velocity
            self.dsf_dyn.Overload_grad(dt=dt, N=self.reinit_every)

            # mac_u_adj[init] -> mac_u_staging[0].grad
            self.dsf_dyn.load_checkpoint_grad()

        # * Recover intermediate state
        start_time = time.time()
        recover(dt=self.dsf_dyn.curr_dt[episode_idx])
        ti.sync()
        end_time = time.time()
        print(f"[Backprop] Recover episode {episode_idx} took {end_time - start_time:.4f} seconds.\n")
        self.dsf_dyn.time_list["Recover"].append((end_time - start_time) / self.reinit_every)

        # * Backpropagation of the dynamics
        start_time = time.time()
        backward(dt=self.dsf_dyn.curr_dt[episode_idx])
        ti.sync()
        end_time = time.time()
        print(f"[Backprop] Episode {episode_idx} took {end_time - start_time:.4f} seconds.\n")
        self.dsf_dyn.time_list["Backward"].append((end_time - start_time) / self.reinit_every)

        # * Clear the temporary gradient of dynamics
        self.dsf_dyn.clear_temporary_grad()

    def forward(self, iter=-1):
        """
        iter: int, iteration number for gradient descent
        """
        # * Initialize the scene
        self.init_scene()

        frame_idx = [0] if iter == -1 else [iter]  # Use iter as frame_idx for backward simulation
        self.dsf_dyn.accumulated_dt = 0.0
        self.intermediate_loss_idx = 0
        self.intermediate_loss_list = []

        # ! Total Steps
        for episode_idx in range(self.episodes_num):
            # * Run several steps of the simulation
            self.one_episode(
                episode_idx,
                frame_idx,
            )

        # * Compute loss
        if self.use_gradient_descent:
            self.compute_loss(self.episodes_num - 1, verbose=True)

    def clear_grad(self):
        # Clear the global gradient of dynamics
        self.dsf_dyn.clear_global_grad()

    #############################
    ### Loss Computation Loop ###
    #############################

    def compute_intermediate_loss(self, episode_idx: int, verbose: bool):
        episode_offset = episode_idx - self.intermediate_loss_start
        if episode_offset >= 0 and episode_offset % self.intermediate_loss_every == 0:
            # Copy mac_u[reinit_every + 1] to mac_u_staging[0] for loss computation
            for d in range(self.dim):
                self.dsf_dyn.copy_with_time(
                    self.dsf_dyn.dsf_grid.mac_u.data[d],
                    self.dsf_dyn.dsf_grid.mac_u_staging.data[d],
                    self.reinit_every + 1,
                    0,
                )

            # TODO: Need to be set each time
            # self.loss_func.compute_U_MSE2D(
            #     *self.dsf_dyn.dsf_grid.mac_u.data,
            #     *self.dsf_dyn.level_set.mac_alpha[0].data,
            #     time_step=self.reinit_every + 1,
            # )
            self.loss_func.compute_UV_MSE2D(
                *self.dsf_dyn.dsf_grid.mac_u_staging.data,
                *self.dsf_dyn.dsf_wind.mac_goal_u.data,
                u_step=0,
                v_step=0,
            )
            # self.loss_func.compute_U_MSE3D(
            #     *self.dsf_dyn.dsf_grid.mac_u.data,
            #     *self.dsf_dyn.level_set.mac_alpha[0].data,
            #     time_step=self.reinit_every + 1,
            # )
            # self.loss_func.compute_pressure3D(
            #     self.dsf_dyn.dsf_grid.grid_p,
            #     *self.dsf_dyn.level_set.mac_alpha[0].data,
            #     *self.dsf_dyn.level_set.mac_types[0].data,
            #     self.dsf_dyn.level_set.cell_index,
            #     self.dsf_dyn.level_set.cell_normal,
            #     delta_t=self.dsf_dyn.curr_dt[episode_idx],
            #     P_step=self.reinit_every // 2,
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
            # Copy mac_u[reinit_every + 1] to mac_u_staging[0] for loss grad computation, and clear the staging grad for safety.
            for d in range(self.dim):
                self.dsf_dyn.copy_with_time(
                    self.dsf_dyn.dsf_grid.mac_u.data[d],
                    self.dsf_dyn.dsf_grid.mac_u_staging.data[d],
                    self.reinit_every + 1,
                    0,
                )
                self.dsf_dyn.dsf_grid.mac_u_staging.data[d].grad.fill(0.0)

            # TODO: Need to be set each time
            self.loss_func.compute_UV_MSE2D.grad(
                *self.dsf_dyn.dsf_grid.mac_u_staging.data,
                *self.dsf_dyn.dsf_wind.mac_goal_u.data,
                u_step=0,
                v_step=0,
            )

            # Copy gradients from mac_u_staging[0] to mac_u_adj[out].
            for d in range(self.dim):
                self.dsf_dyn.copy_with_src_grad(
                    self.dsf_dyn.dsf_grid.mac_u_staging.data[d],
                    self.dsf_dyn.dsf_grid.mac_u_adj.data[d],
                    0,
                    self.dsf_dyn.mac_u_adj_out,
                )
                self.dsf_dyn.dsf_grid.mac_u_staging.data[d].grad.fill(0.0)

            if verbose:
                print(f"[Backprop] Compute intermediate loss grad at episode {episode_idx} via mac_u_staging.\n")

    def compute_loss(self, episode_idx: int, verbose=False):
        # NOTE: Compute the final loss from intermediate losses.
        # TODO: Need to be set each time
        # self.loss_func.compute_pressure_final3D(
        #     N=len(self.intermediate_loss_list),
        # )

        self.loss_func.compute_loss(
            # param_list=self.dsf_dyn.level_set.get_parameter(),
            param_list=self.dsf_dyn.dsf_wind.get_parameter(),
            verbose=verbose,
            save_path=self.lossdir,
        )

        self.loss_list.append(self.loss_func.loss[None])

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

                # Reset the loss first because we apply the intermediate loss
                self.loss_func.reset()

                with ti.ad.Tape(loss=self.loss_func.loss, validation=False):
                    # * Forward simulation
                    self.forward(iter=iter)

                # * Gradient descent
                self.optimizer.step()

                # * Clear the gradient
                self.clear_grad()

                print(f"[Iter] Done with iteration {iter}\n")

            # Visualization
            if self.use_visualize_loss:
                self.visualize_loss()

        # ? Debug: Save time
        time_path = os.path.join(self.logsdir, "time_list.json")
        with open(time_path, "w", encoding="utf-8") as f:
            json.dump(self.dsf_dyn.time_list, f, indent=4, ensure_ascii=False)

        # ? Debug: Save memory usage
        mem_path = os.path.join(self.logsdir, "mem_list.json")
        with open(mem_path, "w", encoding="utf-8") as f:
            json.dump(self.dsf_dyn.mem_dict, f, indent=4, ensure_ascii=False)
