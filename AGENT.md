# The Task Guide

## AGENT MUST TO KNOW

Project Target: In this project, we differentiate one fluid simulation method (flow map method) to build a differentiable fluid simulator.
We reduce the backpropagation process through a surrogate strategy.

### Basic Instruction

Environment: Please run `conda activate DiffSurFlow` to activate the conda environment before development.

Run: Please run `bash run.sh` to start the training. You can modify the `run.sh` to adjust the training configuration (e.g., `--diy1`, `--diy2`, `--diy3`).

### Main Execution Flow

- Entry: `dsf/main_dsf.py::main()`
- Build config by `define_config()` and CLI args (`--diy1`, `--diy2`, `--diy3`), then create `Simulator(config)`.
- Runtime loop: `Simulator.run()`
- Initialization: `load_initial_state()` and `init_scene()`
- Forward dynamics per episode: `one_episode()`
- Backward dynamics (surrogate adjoint): `one_episode_grad()`
- Optimization step: `TorchAdamOptimizer.step()`

### Surrogate Strategy Mapping (Paper -> Code)

- Flow map forward evolution: `DsfDynamics.march_flowmap()`
- Error-correction/reinitialization: `DsfDynamics.BFECC()`
- Backward pass 1 (BFECC path): `DsfDynamics.BFECC_grad()`
- Backward pass 2 (surrogate overload): `DsfDynamics.Overload_grad()`
- Pressure projection adjoint: `MGPCG_2/3.Poisson_adjoint()`

### Core Classes And Main Functions

- `Simulator` (`dsf/dsf_simulation.py`)
- Role: top-level orchestration for init, forward, loss, backward, and optimization.
- Main functions: `run()`, `forward()`, `one_episode()`, `one_episode_grad()`, `init_scene()`, `compute_intermediate_loss()`, `compute_loss()`.

- `DsfDynamics` (`dsf/dsf_dynamics.py`)
- Role: core fluid dynamics and manual adjoint kernels.
- Main functions: `advection()`, `march_flowmap()`, `BFECC()`, `BFECC_grad()`, `Overload_grad()`, `save_checkpoint()`, `load_checkpoint()`, `clear_temporary_grad()`, `clear_global_grad()`.

- `DsfGrid` (`dsf/dsf_grid.py`)
- Role: all simulation fields and checkpoint buffers.
- Main functions: constructor setup + `define_checkpoint_fields()`, `define_coarsest_level_solution_caching()`, `define_auxiliary_fields()`.

- `MacField` (`dsf/mac_field.py`)
- Role: reusable MAC-grid container (2D/3D, scalar/vector/matrix, optional time dimension).
- Main functions: `reset()`, `to_numpy()`, `load_ckpts()`, `save_ckpts()`.

- `DsfWind` (`dsf/dsf_wind.py`)
- Role: velocity controller and target velocity generation.
- Main functions: `init_control_params()`, `init_initial_velocity()`, `init_initial_velocity_grad()`, `get_parameter()`, `load_ckpts_low_res()`.

- `NeuralLevelSet2D` / `NeuralLevelSet3D` (`dsf/level_set.py`)
- Role: obstacle geometry -> `mac_types`, `mac_alpha`, `cell_type`, `mac_usolid`.
- Main functions: `init_levelset()`, `init_levelset_grad()`, `init_mac_type()`, `init_mac_alpha()`, `init_cell_type()`, `get_parameter()`, `load_ckpts()`, `save_ckpts()`.

- `MGPCG`, `MGPCG_2`, `MGPCG_3` (`dsf/mgpcg.py`)
- Role: pressure projection solver and adjoint on staggered grid.
- Main functions: `Poisson()`, `Poisson_adjoint()`, `solve_pressure_MGPCG()`, plus base `solve()`.

- `GridInterpolator` (`dsf/intp.py`)
- Role: high-order interpolation for MAC velocity/control and analytic adjoints.
- Main functions: `interp_u_MAC_grad*()`, `interp_u_MAC_grad*_adjoint()`, `interp_ctr*()`.

- `LossFunc` (`dsf/loss_func.py`)
- Role: objective construction and final loss aggregation.
- Main functions: `compute_UV_MSE2D/3D()`, `compute_pressure3D()`, `compute_param_L2()`, `compute_loss()`.

- `TorchAdamOptimizer` (`dsf/optimizer.py`)
- Role: bridge Taichi fields to Torch Adam updates.
- Main functions: `step()`, `sync_grad_from_taichi()`, `sync_param_to_taichi()`.

### Important Utility Modules

- `dsf/hyperparameters.py`: default experiment config (`define_config`).
- `dsf/init_func.py`: initial field/control generation and resampling helpers.
- `dsf/taichi_utils.py`: sampling/copy/split helpers and many low-level kernels.
- `dsf/write_vtk.py`: VTK export for grid/MAC/particle fields.
- `dsf/io_utils.py`: image I/O and utility logging.
- `dsf/gpu_monitor.py`: background GPU memory monitor during runs.

## Task1

General Target: reduce the mac_u_adj buffer from N time steps to 4 steps. Because I find that reducing it to 3 steps is wrong!!!

1. My velocity advection process (`RK2_advect2D/3D`) leverages Leapfrog scheme. mac_u[N-1], mac_u[N] -> mac_u[N+1]. This adjoint process need 3 temporal fields.
2. My BFECC process (`BFECC2D/3D`) will directly transfer gradient to mac_u_adj[0]. Therefore, another more field is needed.

Therefore, 4 mac_u_adj is needed!

1. mac_u_adj_prev
2. mac_u_adj_curr
3. mac_u_adj_out
4. mac_u_adj_init