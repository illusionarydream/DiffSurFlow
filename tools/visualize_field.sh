# python visualize_field.py \
#     -d /mnt/data/quanyuhao/ho-particle-flow-maps/hopfm/logs/wind-256x256-Karman-tmp \
#     -f grid/grid_velocity\
#     -l u \
#     -i 0
# python visualize_field.py \
#     -d /mnt/data/quanyuhao/ho-particle-flow-maps/hopfm/logs/wind-256x256-Karman-tmp \
#     -f backward/mac_grad \
#     -l mac_uprime0 \
#     -i 800
# python visualize_field.py \
#     -d /mnt/data/quanyuhao/ho-particle-flow-maps/hopfm/logs/wind-256x256-Karman-tmp \
#     -f phi/phi\
#     -l phi \
#     -i 0
python visualize_field.py \
    -d /mnt/data/quanyuhao/ho-particle-flow-maps/hopfm/logs/ \
    -f alpha \
    -l cell3 \
    -i 0