## Main Loop
More details please refer to the [DiffPFM](./DiffPFM.pdf)


## Task
1. Split the main loop from origin code.
2. Define the gradient variables.
3. Tune the pipeline and remove the mac_u.
4. Design the advance process: t -> t+1.
5. Change to the particle viewspace.
6. Change the interpolation code implementation.
7. Debug and fix the bug.


## Problem and Solution
1. Stack overflow caused by the recursive function.
    - Solution: circular expansion by using *ti.static()*.
2. The simulation method of alternating time steps can seem to reduce numerical dissipation better
3. The large mac_u gradient will cause the unstablity of the optimization.
    - Solution: Normalize the gradient in each backward step.