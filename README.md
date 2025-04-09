# DiffPFM Smoke Field Optimization Task

## Basic Settings

1. Loss function:
   1. Smoke MSE: $\|C^{n} - C^{goal}\|^2_2$, where $C^{n}$ is the smoke concentration at the final time step and $C^{goal}$ is the target smoke concentration.
   2. Smoke Mass Ctr MSE: the distance square of the center of mass of the smoke concentration field to the target center of mass.
   3. Large Velocity Penalty: $\|u(u>u^{thres}) - u^{thres}\|^2_2$, where $u$ is the velocity field.
2. Optimization variables:
   1. Initial velocity field. (**Velocity Control**)
   2. Several vorticity cores (center, radius, strength). (**Vorticity Control**)
3. Problem Description:
   In `2sphere-move` scene, the goal is to move the smoke from the left sphere to the right sphere. The model need to find a appropriate initial velocity field to move the smoke. Velocity control will directly optimize the initial velocity field (high DOFs) while vorticity control will optimize several vorticity cores which used to generate the initial velocity field (low DOFs).

## Velocity Control
<img src="results/2sphere-move.gif" alt="2sphere-move" width="400">
<img src="results/2sphere-move-vel.gif" alt="2sphere-move-vel" width="400">

## Vorticity Control
<img src="results/2sphere-move-4vort.gif" alt="2sphere-move" width="400">
<img src="results/2sphere-move-4vort-vel.gif" alt="2sphere-move-vel" width="400">
<img src="results/2sphere-move-4vort-vort.gif" alt="2sphere-move-vel" width="400">