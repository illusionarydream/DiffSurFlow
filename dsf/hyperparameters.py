import os


def define_config(exp_name="DiffSurFlow"):

    config = {
        # Basic Settings
        "exp_name": exp_name,
        #
        # Simulation Hyperparameters
        "dim": 2,
        "res": [256, 256],
        "total_steps": 200,
        "reinit_every": 10,
        "forward_verbose": False,
        #
        # Time Step and CFL Settings
        "fixed_dt": 0.02,
        "use_CFL": False,
        "CFL": 0.5,  # DSF should use 2dt
        #
        # Visualization Settings
        "use_visualization": True,
        "visualize_every": 10,
        "use_save_grid": True,
        "use_save_ckpt": True,
        "use_save_levelset": False,
        "use_wandb": False,
        #
        # Optimization Settings
        "use_gradient_descent": True,
        "N_iters": 100,
        "learning_rate": 1e-2,
        "coarse_scale": 1,  # used for multi-resolution velocity control
        "use_update_alpha": False,  # shape optimization or velocity control
        "backward_verbose": False,
        #
        # Loss Settings
        # TODO: Need to be set for each time
        "intermediate_loss_start": 19,
        "intermediate_loss_every": 1e6,  # 1e6 means no intermediate loss
        "use_visualize_loss": True,
        #
        # Directories
        "logsdir": os.path.join("logs", exp_name),
        "ckptdir": os.path.join("logs", exp_name, "checkpoints"),
        "energydir": os.path.join("logs", exp_name, "energy"),
        "particlesdir": os.path.join("logs", exp_name, "particles"),
        "griddir": os.path.join("logs", exp_name, "grid"),
        "lossdir": os.path.join("logs", exp_name, "loss"),
        "levelsetdir": os.path.join("logs", exp_name, "levelset"),
        "json_file": os.path.join("logs", exp_name, "config.json"),
    }
    return config
