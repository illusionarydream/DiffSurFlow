import os


def define_config(exp_name="diffpfm"):

    config = {
        # Basic Settings
        "exp_name": exp_name,
        #
        # Simulation Hyperparameters
        "dim": 3,
        "res": [128, 64, 64],
        "total_steps": 1501,
        "reinit_every": 10,
        "forward_verbose": False,
        #
        # Time Step and CFL Settings
        "fixed_dt": 0.02,
        "use_CFL": True,
        "CFL": 0.5,  # LFM should use 2dt
        #
        # Fixed Simulation Time
        "use_total_time": True,
        "total_time": 15,
        # Time and Visualization Settings
        "use_visualization": True,
        "visualize_every": 10,
        "use_save_grid": True,
        "use_save_ckpt": True,
        "use_save_levelset": False,
        "use_wandb": False,
        "dpi_vor": 512 if False else 512 // 8,
        #
        # Backpropagation and Optimization Settings
        "use_gradient_descent": False,
        "N_iters": 30,
        "learning_rate": 5e-3,
        "use_intermediate_loss": True,
        "intermediate_loss_start": 10,
        "intermediate_loss_every": 1,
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
