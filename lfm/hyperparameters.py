import os


def define_config(exp_name="diffpfm"):

    config = {
        # Basic Settings
        "exp_name": exp_name,
        #
        # Simulation Hyperparameters
        "dim": 3,
        "res": [128, 128, 128],
        "total_steps": 211,
        "reinit_every": 10,
        "use_extrapolation": False,
        "forward_verbose": False,
        #
        # Time Step and CFL Settings
        "fixed_dt": 0.03,
        "use_CFL": False,  # LFM seems to have problems with CFL
        "CFL": 0.5,  # LFM should use 2dt
        #
        # Fixed Simulation Time
        "use_total_time": False,
        "total_time": 15,
        #
        # Visualization Settings
        "use_visualization": True,
        "visualize_every": 10,
        "use_save_grid": True,
        "use_save_ckpt": True,
        "use_save_levelset": False,
        "use_wandb": False,
        "dpi_vor": 512 if False else 512 // 8,
        #
        # Backpropagation and Optimization Settings
        "use_gradient_descent": True,
        "N_iters": 1,
        "learning_rate": 1e-3,
        "use_gathering": True,
        "use_update_alpha": False,
        "use_intermediate_loss": True,
        "intermediate_loss_start": 5,
        "intermediate_loss_every": 20,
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
