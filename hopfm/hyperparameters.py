import os


def define_config(exp_name="diffpfm"):

    config = {
        # Basic Settings
        "exp_name": exp_name,
        #
        # Simulation Hyperparameters
        "dim": 2,
        "res": [128, 128],
        "total_steps": 101,
        "reinit_every": 10,
        "reinit_every_grad_m": 10,
        "use_midpoint_vel": True,
        "use_APIC": True,
        "use_grad_T": False,
        "forward_verbose": False,
        #
        # Time Step and CFL Settings
        "fixed_dt": 0.02,
        "use_CFL": False,
        "CFL": 1.0,
        #
        # Particle and Grid Initialization Hyperparameters
        "particles_per_cell_axis": 2,
        "protected_region": 2,
        #
        # Time and Visualization Settings
        "use_visualization": True,
        "visualize_every": 10,
        "use_save_particles": False,
        "use_save_grid": True,
        "use_save_ckpt": True,
        "use_save_levelset": True,
        "use_plot_particles": False,  # if plot particles when visualize vorticity
        "use_wandb": False,
        "dpi_vor": 512 if False else 512 // 8,
        # "visualize_dt": 0.1,
        #
        # Backpropagation and Optimization Settings
        "use_gradient_descent": False,
        "N_iters": 20,
        "learning_rate": 3e-2,
        "use_intermediate_loss": True,
        "intermediate_loss_start": 0,
        "intermediate_loss_every": 100,  # select a irregular interval
        "use_visualize_loss": True,
        "use_visualize_grad": False,
        "backward_verbose": False,
        #
        # Directories
        "logsdir": os.path.join("logs", exp_name),
        "ckptdir": os.path.join("logs", exp_name, "checkpoints"),
        "energydir": os.path.join("logs", exp_name, "energy"),
        "particlesdir": os.path.join("logs", exp_name, "particles"),
        "griddir": os.path.join("logs", exp_name, "grid"),
        "backdir": os.path.join("logs", exp_name, "backward"),
        "lossdir": os.path.join("logs", exp_name, "loss"),
        "levelsetdir": os.path.join("logs", exp_name, "levelset"),
        "json_file": os.path.join("logs", exp_name, "config.json"),
    }
    return config
