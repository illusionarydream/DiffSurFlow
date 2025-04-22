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
                "particles_per_cell_axis": self.particles_per_cell_axis,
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
            beta1=0.5,
        )
        self.monitor = None
        if self.use_wandb:
            self.monitor = wandb.init(
                project="DiffPFM_Karman",
                name=self.exp_name,
                config=config,
            )

        # visualization
        self.frame_energy = np.zeros(self.total_frames + 1)
        self.target_size = [int(self.res[0] * self.target_height_size / self.res[1]), self.target_height_size]

        # * Initialize the scene
        self.load_initial_state()

    ############################
    ### Initialization Phase ###
    ############################

    def load_initial_state(self):
        print("[LOAD] Loading the initial state")
        if self.from_frame <= 0:
            print("[LOAD] Set the initial state")
            # * set the initial boundary condition
            self.pfm_dyn.pfm_grid.mac_bc.init_constant()

            # * set initial grid velocity field
            init_func.constant_vel_func(self.pfm_dyn.grid_init_u, ti.Vector([0.0, 0.0]))

            # * set initial level set
            self.pfm_dyn.level_set.init_control_params()
            # self.pfm_dyn.level_set.load_ckpts("logs/wind-256x256-Karman-base/checkpoints/ckpt_3.npz")
        else:
            print("[LOAD] Load the initial state from checkpoint")
            assert False, "Not supported yet"
        print("[LOAD] Done\n")

    @ti.ad.grad_replaced
    def init_scene(self):
        print("[INIT] Start initialization")
        # * Initialize the levelset variables
        self.pfm_dyn.level_set.init_levelset(self.pfm_dyn.pfm_grid.mac_bc)

        # * Initialize the grid phase
        split_central_vector(
            self.pfm_dyn.grid_init_u,
            self.pfm_dyn.pfm_grid.mac_u.data[0],
            self.pfm_dyn.pfm_grid.mac_u.data[1],
        )
        copy_to(self.pfm_dyn.pfm_grid.mac_u.data[0], self.pfm_dyn.pfm_grid.mac_umidprime.data[0])
        copy_to(self.pfm_dyn.pfm_grid.mac_u.data[1], self.pfm_dyn.pfm_grid.mac_umidprime.data[1])
        self.pfm_dyn.solver.Poisson(
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            u_alpha=self.pfm_dyn.level_set.mac_alpha,
            u_solid=self.pfm_dyn.level_set.mac_usolid,
            pressure=self.pfm_dyn.pfm_grid.mac_p,
        )  # get mac_umidprime
        get_central_vector(
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.grid_u,
        )  # visualize div-free velocity field

        # * Initialize particles phase
        # init x
        self.pfm_dyn.init_particles_pos_uniform(
            self.pfm_dyn.pfm_particle.x,
            self.res[0],
            self.particles_per_cell_axis,
            self.pfm_dyn.dist_between_neighbor,
            0,
        )
        # init resident x
        self.pfm_dyn.init_particles_pos_uniform_resident(
            self.pfm_dyn.pfm_particle.x_resident,
            self.res[0],
            1,
            self.pfm_dyn.dx,
            0,
        )
        # np.save(
        #     "logs/alpha_0.npy",
        #     self.pfm_dyn.pfm_particle.x_resident.to_numpy()[0],
        # )
        # assert False, "Debugging"
        #
        copy_from_with_time(self.pfm_dyn.pfm_particle.x, self.pfm_dyn.pfm_particle.x0, 0)  # x0 is constant
        copy_from_with_time(self.pfm_dyn.pfm_particle.x_resident, self.pfm_dyn.pfm_particle.x0_resident, 0)  # resident x0 is constant
        #
        # init T_ab, T_bc, T_bc0
        fill_with_time2D(self.pfm_dyn.pfm_particle.T_ab, ti.Matrix.diag(self.dim, 1), 0)
        fill_with_time2D(self.pfm_dyn.pfm_particle.T_bc, ti.Matrix.diag(self.dim, 1), 0)
        self.pfm_dyn.pfm_particle.T_bc0.fill(ti.Matrix.diag(self.dim, 1))
        #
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
        # init resident grad_m
        self.pfm_dyn.init_particles_imp_grad_m_at_long_reinit(
            self.pfm_dyn.pfm_particle.x0_resident,
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.pfm_particle.grad_m_resident,
            self.pfm_dyn.dx,
            0,
            -1,
        )
        #
        # init m_a
        self.pfm_dyn.init_particles_imp(
            self.pfm_dyn.pfm_particle.m_a,
            self.pfm_dyn.pfm_particle.x0,
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.dx,
            -1,
        )
        # init resident m
        self.pfm_dyn.init_particles_imp(
            self.pfm_dyn.pfm_particle.m_resident,
            self.pfm_dyn.pfm_particle.x0_resident,
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.dx,
            -1,
        )

        # * Output the initial state
        # only will use in the normal mode (forward simulation)
        if self.use_visualization and not self.use_gradient_descent:
            print("[INIT] Output the initial state")
            self.visualize_forward(self.from_frame, -1)

        print("[INIT] Done\n")

    @ti.ad.grad_for(init_scene)
    def init_scene_grad(self, from_frame=0):
        if self.backward_verbose:
            print("[Backprop] Running initialization")
        # recover temporary variables
        split_central_vector(
            self.pfm_dyn.grid_init_u,
            self.pfm_dyn.pfm_grid.mac_u.data[0],
            self.pfm_dyn.pfm_grid.mac_u.data[1],
        )
        copy_to(self.pfm_dyn.pfm_grid.mac_u.data[0], self.pfm_dyn.pfm_grid.mac_umidprime.data[0])
        copy_to(self.pfm_dyn.pfm_grid.mac_u.data[1], self.pfm_dyn.pfm_grid.mac_umidprime.data[1])
        self.pfm_dyn.solver.Poisson(
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            u_alpha=self.pfm_dyn.level_set.mac_alpha,
            u_solid=self.pfm_dyn.level_set.mac_usolid,
            pressure=self.pfm_dyn.pfm_grid.mac_p,
        )  # get mac_umidprime

        # m_a.grad -> mac_umidprime.grad
        self.pfm_dyn.init_particles_imp.grad(
            self.pfm_dyn.pfm_particle.m_a,
            self.pfm_dyn.pfm_particle.x0,
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.dx,
            -1,
        )
        # resident m.grad -> mac_umidprime.grad
        self.pfm_dyn.init_particles_imp.grad(
            self.pfm_dyn.pfm_particle.m_resident,
            self.pfm_dyn.pfm_particle.x0_resident,
            self.pfm_dyn.pfm_grid.mac_umidprime.data[0],
            self.pfm_dyn.pfm_grid.mac_umidprime.data[1],
            self.pfm_dyn.dx,
            -1,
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
        )
        # mac_alpha or cell_alpha -> phi -> radius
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

        # compute the energy of the frame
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
            w_max, w_min = w_numpy.max(), w_numpy.min()
            write_field(
                w_numpy,
                self.vortdir,
                frame_idx,
                x_numpy[i] / self.pfm_dyn.dx,
                vmin=w_min,
                vmax=w_max,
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
            np.save(
                os.path.join(self.griddir, f"grid_velocity_{frame_idx}.npy"),
                {"u": u_numpy, "vort": w_numpy},
            )
            np.save(
                os.path.join(self.griddir, f"pressure_{frame_idx}.npy"),
                {
                    "p0": self.pfm_dyn.pfm_grid.mac_p.data[0].to_numpy(),
                    "p1": self.pfm_dyn.pfm_grid.mac_p.data[1].to_numpy(),
                    "pmid0": self.pfm_dyn.pfm_grid.mac_pmid.data[0].to_numpy(),
                    "pmid1": self.pfm_dyn.pfm_grid.mac_pmid.data[1].to_numpy(),
                },
            )

        # output the checkpoint: mac velocity
        if self.use_save_ckpt:
            self.pfm_dyn.level_set.save_ckpts(
                os.path.join(self.ckptdir, f"ckpt_{frame_idx}.npz"),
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
        plt.plot(self.loss_list, label="Loss")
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
        w_max, w_min = w_numpy.max(), w_numpy.min()

        # output the vorticity field
        write_field(
            w_numpy,
            self.backdir,
            itr,
            x_numpy[0] / self.pfm_dyn.dx,
            vmin=w_min,
            vmax=w_max,
            plot_particles=self.use_plot_particles,
            dpi=self.dpi_vor,
        )

    def visualize_debug(self, i, iL, iS):

        if i % self.visualize_every == 0:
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
        # # * P2G: Particle to Grid
        self.pfm_dyn.particle_to_grid(i, iL, iS)

        # * Determine dt by CFL condition
        curr_dt = self.fixed_dt
        if self.use_CFL:
            self.pfm_dyn.calc_max_speed()
            curr_dt = self.CFL * self.pfm_dyn.dx / self.pfm_dyn.max_speed[None]
        elif self.use_dt_list:
            curr_dt = self.dt_list[i // 1000]

        # * Reinitialize long&short flow map and resident particles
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
        # reinitialization resident particles
        self.pfm_dyn.reinit_resident_particles(i)

        # * Main simulation step: Advection => P2G => Poisson => G2P(Reinitialization).
        self.pfm_dyn.advection(curr_dt, i, reinit_long_flag, reinit_short_flag)

        # * Main loss step: compute intermediate loss
        if self.use_intermediate_loss and i % self.intermediate_loss_every == 0 and i > self.intermediate_loss_start:
            self.pfm_dyn.compute_intermediate_loss(self.loss_func)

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
        self.pfm_dyn.reinit_resident_particles(i)
        self.pfm_dyn.advection(curr_dt, i, reinit_long_flag, reinit_short_flag)
        if self.use_intermediate_loss and i % self.intermediate_loss_every == 0 and i > self.intermediate_loss_start:
            self.pfm_dyn.compute_intermediate_loss(self.loss_func)
        if self.backward_verbose:
            print("[Backprop] Recovered the numerical value of the temporary variables")

        # Backpropagate the loss
        if self.use_intermediate_loss and i % self.intermediate_loss_every == 0 and i > self.intermediate_loss_start:
            self.pfm_dyn.compute_intermediate_loss_grad(self.loss_func)  # add intermediate loss grad to the solver to get better smooth gradient

        self.pfm_dyn.advection_grad(curr_dt, i, reinit_long_flag, reinit_short_flag)

        self.pfm_dyn.reinit_resident_particles_grad(i)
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

        # clear variables grad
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

        # clear the level set gradient
        self.pfm_dyn.level_set.clear_grad()

        # clear the temporary gradient of dynamics
        self.pfm_dyn.clear_temporary_grad()

        # clear the constant gradient of dynamics
        self.pfm_dyn.clear_constant_grad()

        # optimizer
        self.optimizer.zero_grad(self.pfm_dyn.level_set.get_parameter())

    def compute_loss(self, verbose=False):
        # * Compute loss
        self.loss_func.compute_loss(
            # grid_u=self.pfm_dyn.grid_final_u,
            # grid_w=self.pfm_dyn.grid_final_w,
            # cell_type=self.pfm_dyn.level_set.cell_type[0],
            # cell_alpha=self.pfm_dyn.level_set.cell_alpha,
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

                if self.use_visualize_grad:
                    self.visualize_backward(iter)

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
