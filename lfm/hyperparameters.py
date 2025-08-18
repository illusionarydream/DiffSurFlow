import os


def define_config(exp_name="diffpfm", use_trick=False):

    config = {
        # Basic Settings
        "exp_name": exp_name,
        #
        # Simulation Hyperparameters
        "dim": 2,
        "res": [256, 256],
        "total_steps": 201,
        "reinit_every": 10,
        "forward_verbose": False,
        #
        # Time Step and CFL Settings
        "fixed_dt": 0.015,
        "use_CFL": True,
        "CFL": 1.0,
        #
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
        "use_gradient_descent": True,
        "N_iters": 2,
        "learning_rate": 5e-2,
        "use_trick": use_trick,
        "use_intermediate_loss": False,
        "intermediate_loss_start": 60,
        "intermediate_loss_every": 1,  # select a irregular interval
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
