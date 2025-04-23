import os

exp_name = "wind-256x256-Karman-tmp"

config = {
    # Basic Settings
    "exp_name": exp_name,
    #
    # Simulation Hyperparameters
    "dim": 2,
    # "res": [1024, 256],
    "res": [128, 128],
    "total_steps": 1001,
    "reinit_every": 10,
    "reinit_every_grad_m": 4,
    "use_midpoint_vel": True,
    "use_APIC": True,
    "use_grad_T": False,
    "fixed_dt": 0.006,
    "use_CFL": False,
    "CFL": 1.0,
    "use_dt_list": True,
    "time_interval": 500,
    "dt_list": [0.017, 0.006, 0.006, 0.006, 0.006, 0.006, 0.006],  # each 1000 steps
    "forward_verbose": False,
    #
    # Particle and Grid Initialization Hyperparameters
    "particles_per_cell": 4,
    #
    # Time and Visualization Settings
    "use_visualization": True,
    "visualize_every": 50,
    "use_save_particles": False,
    "use_save_grid": True,
    "use_save_vorticity": False,
    "use_save_ckpt": True,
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
    "N_iters": 30,
    "learning_rate": 3e-2,
    "use_intermediate_loss": True,
    "intermediate_loss_start": 500,
    "intermediate_loss_every": 10,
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
    "backdir": os.path.join("logs", exp_name, "backward"),
    "lossdir": os.path.join("logs", exp_name, "loss"),
    "json_file": os.path.join("logs", exp_name, "config.json"),
}
