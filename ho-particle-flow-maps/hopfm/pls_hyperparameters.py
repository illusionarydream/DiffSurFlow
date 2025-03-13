dim = 2

save_frame_each_step = False

res_x = 256
res_y = 256
res=[res_x,res_y]
visualize_dt = 0.01

CFL = 1.0
from_frame = 0
total_frames = 1000
use_total_steps = False
total_steps = 1
exp_name = "2D_single_vortex_256x256"

particles_per_cell = 16
total_particles_num_ratio = 1
cell_max_particle_num_ratio = 2.0
# min_particles_per_cell_ratio = 0.75
# min_particles_per_cell = int(particles_per_cell * min_particles_per_cell_ratio)
min_particles_per_cell_ratio = 1
min_particles_per_cell = int(particles_per_cell * min_particles_per_cell_ratio)
max_particles_per_cell_ratio = 1.6
max_particles_per_cell = int(particles_per_cell * max_particles_per_cell_ratio)

particles_per_cell_axis = int(particles_per_cell**(1./dim))
print(particles_per_cell_axis)

max_delete_particle_try_num = 100000

# initialization
init_single_vortex = False
init_cubic_droplet = True
init_capsule_droplet = False
init_droplet_bridge = False

# geometry form
use_level_set_only = True
use_particle_level_set = False

# surface tension form
use_grid_surface_tension = False
use_explicit_surface_tension = False
use_particle_surface_tension = False
use_area_surface_tension = True
sigma = 7.28e-2

search_kernel=2.0