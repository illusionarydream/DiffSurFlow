
```
> cd hopfm
> python main_pls.py
```

The cell and particle .vtk data will be generated in `logs/2D_leapfrog_1024x256_reinit-20-8/ckpts`. You can check them with Paraview. See [paraview-tutorial](https://gitlab.com/wanghehv/paraview-tutorial)

The vorticity visualization will be generated in `logs/2D_leapfrog_1024x256_reinit-20-8/vorticity`.


## DiffPFM Pressure Solver Part

The forward pressure solver governing equation is:
$$
\begin{cases}
    \Delta p = \nabla \cdot u \\
    u^* = u - \nabla p
\end{cases}
$$
$u$ is any velocity field, $u^*$ is the divergence-free velocity field. The backward pressure solver governing equation is:
$$
\begin{cases}
    \Delta y = \nabla \cdot \frac{\partial J}{\partial u^*} \\
    \frac{\partial J}{\partial u} = \frac{\partial J}{\partial u^*} - \nabla y
\end{cases}
$$
From the above equations, We can find that the forward and backward processes have perfect symmetry. Thus, we can directly use the forward pressure solver to solve the backward pressure solver. All this equations are referred to the paper [NeuralFluid](https://arxiv.org/abs/2405.14903).

The backward pressure solver is implemented in `hopfm/mgpcg.py`. The test code is in `hopfm/test_pressure_solver.py`. I have designed a simple test code that initializes an arbitrary velocity field (which may have divergence), performs a single pressure projection to obtain a divergence-free field, and specifies any velocity field as the optimization target (MSE loss). Currently, this simple test can execute normally in any velocity field optimization problem.

## DiffPFM Other Part
When will the hard drive be fixed? (っ╥╯﹏╰╥c)