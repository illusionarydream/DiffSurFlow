## Main Loop
- CFL condition check.
  - **compute max speed**: pfm_dyn.max_speed <- pfm_grid.mac_u. 
- Reinitialize flowmap.
  - Reinitialize long term flowmap.
    - **particle position redistribution**: pfm_particle.x <- constant.
    - **particle impulse reset**: 
      - pfm_particle.m <- pfm_grid.mac_u, pfm_particle.x.
      - pfm_particle.m_a <- pfm_grid.mac_u, pfm_particle.x.
    - **particle flowmap reset**:
      - pfm_particle.psi <- constant.
      - pfm_particle.T_ac <- constant.
      - pfm_particle.T_ab <- constant.
  - Reinitialize short term flowmap.
    - **particle impulse gradient reset**: 
      - pfm_particle.m_b <- pfm_grid.mac_u, pfm_particle.x.
      - pfm_particle.grad_m_b <- pfm_grid.mac_u, pfm_particle.x.
    - **particle flowmap reset**:
      - pfm_particle.T_bc <- constant.
      - pfm_particle.T_ac <- pfm_particle.T_ab.
- Advance:
  - Advection.
    - Midpoint method:
      - **Reinitialize grid psi and T**: 
        - pfm_grid.mac_psi <- pfm_particle.x.
        - pfm_grid.mac_T <- constant.
      - **Advect grid psi and T**:
        - pfm_grid.mac_psi <- pfm_grid.mac_psi, pfm_grid.mac_u.
        - pfm_grid.mac_T <- pfm_grid.mac_T, pfm_grid.mac_u.
      - **Advect grid u**:
        - pfm_grid.mac_u <- pfm_grid.mac_u, pfm_grid.mac_psi., pfm_grid.mac_T.
      - **Poisson solve**:
        - pfm_grid.mac_u <- pfm_grid.mac_u.
    - **Update grid gradient u**:
      - pfm_grid.mac_grad_u <- pfm_grid.mac_u.
    - **Advect particle T and x**:
      - pfm_particle.T_bc <- pfm_grid.mac_u.
      - pfm_particle.x <- pfm_particle.x, pfm_grid.mac_u.
    - **Update particle gradient impulse**:
      - pfm_particle.grad_m <- pfm_particle.T_bc, pfm_particle.grad_m_b.
    - **Update particle flowmap**:
      - pfm_particle.T_ac <- pfm_particle.T_bc, pfm_particle.T_ab.
    - **Update particle impulse**:
      - pfm_particle.m <- pfm_particle.m_a, pfm_particle.T_ac.
  - P2G.
    - **transfer particle impulse to grid**:
      - pfm_grid.mac_u <- pfm_particle.m, pfm_particle.grad_m, pfm_particle.x.
    - **transfer particle psi to grid**:
      - pfm_grid.mac_psi <- pfm_particle.psi, pfm_particle.x.
  - Poisson: 
    - pfm_grid.mac_u <- pfm_grid.mac_u.

## Task
1. Split the main loop from origin code.
2. Define the gradient variables.
3. Design the advance process: t -> t+1.