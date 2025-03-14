# some hyperparameters
dim = 2
# use_neural = False
save_ckpt = True
save_frame_each_step = True
# use_BFECC = False
use_midpoint_vel = True
use_APIC = True
# forward_update_T = True
plot_particles = False
# use_reseed_particles = False
# reinit_particle_pos = True
use_grad_T = False

dpi_vor = 512 if plot_particles else 512 // 8

# encoder hyperparameters
# min_res = (128, 32)
# num_levels = 4
# feat_dim = 2
# activate_threshold = 0.03
# neural buffer hyperparameters
# N_iters = 2000
# N_batch = 40000 #25000
# success_threshold = 3.e-8
# simulation hyperparameters
res_x = 1024  # grid resolution x-axis
res_y = 256  # grid resolution y-axis
# res_x = 256
# res_y = 64
reinit_every = 20  # long map reinit
reinit_every_grad_m = 8  # short map reinit
ckpt_every = 1
CFL = 1.0

# time phase, mainly for visualization
visualize_dt = 0.1  # visualize per viusalize_dt
from_frame = 0
total_frames = 5000

# step phase, mainly for simulation
use_total_steps = True
total_steps = 12
long_total_steps = (total_steps - 1) // reinit_every + 1
short_total_steps = long_total_steps * ((reinit_every - 1) // reinit_every_grad_m + 1)
total_steps_shape = (
    total_steps + 1,
    short_total_steps + 1,
    long_total_steps + 1,
)  # total steps, short reinit total steps, long reinit total steps
exp_name = "2D_leapfrog_1024x256_reinit-20-8"

particles_per_cell = 16
# particles_per_cell = 4
total_particles_num_ratio = 1
cell_max_particle_num_ratio = 2.0
# min_particles_per_cell_ratio = 0.75
# min_particles_per_cell = int(particles_per_cell * min_particles_per_cell_ratio)
min_particles_per_cell_ratio = 1
min_particles_per_cell = int(particles_per_cell * min_particles_per_cell_ratio)
max_particles_per_cell_ratio = 1.6
max_particles_per_cell = int(particles_per_cell * max_particles_per_cell_ratio)

particles_per_cell_axis = int(particles_per_cell ** (1.0 / dim))
print(particles_per_cell_axis)

max_delete_particle_try_num = 100000
