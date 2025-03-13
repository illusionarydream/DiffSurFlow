import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load the array
files = [
    '../2D/logs/2D_leapfrog_1024x256_reinit-20-8_bkup/energy/energy.npy',
    # './logs/2D_leapfrog_1024x256_reinit-20-8-bkup/energy/energy.npy',
    './logs/2D_leapfrog_1024x256_reinit-20-8-gradTdt-rk4/energy/energy.npy',
    # './logs/2D_leapfrog_1024x256_reinit-20-8-N3/energy/energy.npy',
    # './logs/2D_leapfrog_1024x256_reinit-20-8-N3-gradTdt-rk4-new/energy/energy.npy',
    './logs/2D_leapfrog_1024x256_reinit-20-8-newN3/energy/energy.npy',
    './logs/2D_leapfrog_1024x256_reinit-20-8-newN3-gradTdt-rk4/energy/energy.npy',

    # './logs/2D_leapfrog_1024x256_reinit-20-4/energy/energy.npy',
    './logs/2D_leapfrog_1024x256_reinit-20-8-grad_edge/energy/energy.npy',
    # './logs/2D_leapfrog_1024x256_reinit-20-16/energy/energy.npy',
    # './logs/2D_leapfrog_1024x256_reinit-20-18/energy/energy.npy',
    './logs/2D_leapfrog_1024x256_reinit-20-20-grad_edge/energy/energy.npy',
    # './logs/2D_leapfrog_1024x256_reinit-20-30/energy/energy.npy',
    './logs/2D_leapfrog_1024x256_reinit-20-8-addE/energy/energy.npy',
    './logs/2D_leapfrog_1024x256_reinit-20-10-addE/energy/energy.npy',
    './logs/2D_leapfrog_1024x256_reinit-20-4-addE/energy/energy.npy',
    './logs/2D_leapfrog_1024x256_reinit-20-12-addE/energy/energy.npy',
    ]

names = [
    # 'pfm',
    'pfm 20/8',
    r'pfm with $\nabla\mathcal{T}$ 20/8',
    # r'pfm N3',
    # r'pfm N3 with $\nabla\mathcal{T}$-RK4',
    r'pfm with cubic intp 20/8',
    r'pfm with $\nabla\mathcal{T}$ and cubic intp 20/8',
    # r'pfm with $\nabla\mathcal{T}$ on edge 20/4',
    r'pfm with $\nabla\mathcal{T}$ on edge 20/8',
    # r'pfm with $\nabla\mathcal{T}$ on edge 20/16',
    # r'pfm with $\nabla\mathcal{T}$ on edge 20/18',
    r'pfm with $\nabla\mathcal{T}$ on edge 20/20',
    # r'pfm with $\nabla\mathcal{T}$ on edge 20/30',
    r'pfm with $\nabla\mathcal{T}$ on addE 20/8',
    r'pfm with $\nabla\mathcal{T}$ on addE 20/10',
    r'pfm with $\nabla\mathcal{T}$ on addE 20/4',
    r'pfm with $\nabla\mathcal{T}$ on addE 20/12',
]

for i in range(len(files)):
    array = np.load(files[i])

    for fi in range(len(array)):
        if array[fi]==0:
            array[fi:]=array[fi-1]
            break

    array=array[0:4500]

    # Step 2: Plot the array as a curve
    plt.plot(array, alpha=0.7, label=names[i])
plt.xlabel('Frame')   # Label for x-axis
plt.ylabel('Energy')   # Label for y-axis
plt.title('Energy over time')
plt.legend()
plt.grid(True)        # Add gridlines for better readability
plt.show()