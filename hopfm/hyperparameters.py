import os

exp_name = "2D_leapfrog_1024x256_reinit-20-8"

config = {
    # Basic Settings
    "exp_name": exp_name,
    #
    # Simulation Hyperparameters
    "dim": 2,
    "res": [1024, 256],
    "total_steps": 2,
    "reinit_every": 20,
    "reinit_every_grad_m": 8,
    "CFL": 1.0,
    "use_midpoint_vel": True,
    "use_APIC": True,
    "use_grad_T": False,
    #
    # Particle and Grid Initialization Hyperparameters
    "particles_per_cell": 16,
    "total_particles_num_ratio": 1,
    "cell_max_particle_num_ratio": 2.0,
    "min_particles_per_cell_ratio": 1,
    "max_particles_per_cell_ratio": 1.6,
    "max_delete_particle_try_num": 100000,
    #
    # Time and Visualization Settings
    "plot_particles": False,
    "save_ckpt": True,
    "save_frame_each_step": True,
    "ckpt_every": 1,
    "output_every": 1,
    "dpi_vor": 512 if False else 512 // 8,
    "visualize_dt": 0.1,
    "from_frame": 0,
    "total_frames": 5000,
    #
    # Backpropagation and Optimization Settings
    "N_iters": 100,
    "learning_rate": 1e-3,
    "use_gradient_descent": False,
    #
    # Directories
    "logsdir": os.path.join("logs", exp_name),
    "ckptdir": os.path.join("logs", exp_name, "checkpoints"),
    "energy_dir": os.path.join("logs", exp_name, "energy"),
    "vortdir": os.path.join("logs", exp_name, "vorticity"),
    "particles_dir": os.path.join("logs", exp_name, "particles"),
    "json_file": os.path.join("logs", exp_name, "config.json"),
}
