import os

exp_name = "wind-256x256-2sphere-move-tmp"

config = {
    # Basic Settings
    "exp_name": exp_name,
    #
    # Simulation Hyperparameters
    "dim": 2,
    # "res": [1024, 256],
    "res": [256, 256],
    # "res": [256, 64],
    "total_steps": 200,
    "reinit_every": 10,
    "reinit_every_grad_m": 4,
    "use_midpoint_vel": True,
    "use_APIC": True,
    "use_grad_T": False,
    "use_CFL": False,
    "CFL": 1.0,
    "fixed_dt": 0.005,
    "forward_verbose": False,
    #
    # Particle and Grid Initialization Hyperparameters
    "particles_per_cell": 4,
    "total_particles_num_ratio": 1,
    "cell_max_particle_num_ratio": 2.0,
    "min_particles_per_cell_ratio": 1,
    "max_particles_per_cell_ratio": 1.6,
    "max_delete_particle_try_num": 100000,
    #
    # Time and Visualization Settings
    "use_visualization": True,
    "visualize_every": 5,
    "use_save_particles": False,
    "use_save_grid": True,
    "use_save_vorticity": False,
    "use_save_ckpt": True,
    "use_save_smoke": True,
    "use_plot_particles": False,  # if plot particles when visualize vorticity
    "use_wandb": False,
    "target_height_size": 256,
    "dpi_vor": 512 if False else 512 // 8,
    # "visualize_dt": 0.1,
    "from_frame": 0,
    "total_frames": 5000,
    #
    # Backpropagation and Optimization Settings
    "use_gradient_descent": False,
    "N_iters": 40,
    "learning_rate": 1e-1,
    "use_visualize_grad": False,
    "use_visualize_loss": True,
    "use_visualize_grad_debug": False,
    "backward_verbose": False,
    #
    # Directories
    "logsdir": os.path.join("logs", exp_name),
    "ckptdir": os.path.join("logs", exp_name, "checkpoints"),
    "energydir": os.path.join("logs", exp_name, "energy"),
    "vortdir": os.path.join("logs", exp_name, "vorticity"),
    "particlesdir": os.path.join("logs", exp_name, "particles"),
    "griddir": os.path.join("logs", exp_name, "grid"),
    "smokedir": os.path.join("logs", exp_name, "smoke"),
    "backdir": os.path.join("logs", exp_name, "backward"),
    "lossdir": os.path.join("logs", exp_name, "loss"),
    "json_file": os.path.join("logs", exp_name, "config.json"),
}
