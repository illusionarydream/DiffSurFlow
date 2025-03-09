from graphviz import Digraph

dot = Digraph()

# add node
# grid nodes

dot.node('mac_u', 'mac_u')
dot.node('mac_u*', 'mac_u*') # after first Poisson
dot.node('mac_umid', 'mac_umid')
dot.node('mac_umid*', 'mac_umid*') # after second Poisson

dot.node('mac_X0', 'mac_X0', shape='diamond')
dot.node('mac_psi', 'mac_psi', shape='diamond')
dot.node('mac_T', 'mac_T', shape='diamond')

# particle nodes
dot.node('x0', 'x0')
dot.node('T_bc0', 'T_bc0')
dot.node('T_ac', 'T_ac')
dot.node('m_c', 'm_c')
dot.node('grad m_c', 'grad m_c')

dot.node('x[t]', 'x[t]')
dot.node('x[t+1]', 'x[t+1]')
dot.node('T_bc[t]', 'T_bc[t]')
dot.node('T_bc[t+1]', 'T_bc[t+1]')
dot.node('T_ab[tS]', 'T_ab[tS]')
dot.node('T_ab[tS+1]', 'T_ab[tS+1]')
dot.node('m_a[tL]', 'm_a[tL]')
dot.node('m_a[tL+1]', 'm_a[tL+1]')
dot.node('grad m_b[tS]', 'grad m_b[tS]')
dot.node('grad m_b[tS+1]', 'grad m_b[tS+1]')

# judge nodes
dot.node('If Reinit Long', 'If Reinit Long')
dot.node('If Reinit Short', 'If Reinit Short')

# add edge
# P2G
dot.edge('T_ab[tS]', 'T_ac')
dot.edge('T_bc[t]', 'T_ac')

dot.edge('m_a[tL]', 'm_c')
dot.edge('T_ac', 'm_c')

dot.edge('grad_m_b[tS]', 'grad m_c')
dot.edge('T_bc[t]', 'grad m_c')

dot.edge('x[t]', 'mac_u')
dot.edge('grad m_c', 'mac_u')
dot.edge('m_c', 'mac_u')

# Poisson_solver
dot.edge('mac_u', 'mac_u*', label='Poisson')

# G2P or Reinit 
dot.edge('If Reinit Long', 'mac_u*')
dot.edge('If Reinit Long', 'x0')
dot.edge('If Reinit Long', 'T_ab[tS+1]', label='Reinit to Identity')
dot.edge('x0', 'm_a[tL+1]')
dot.edge('x0', 'grad m_b[tS+1]')
dot.edge('mac_u*', 'm_a[tL+1]')
dot.edge('mac_u*', 'grad m_b[tS+1]')

dot.edge('If Reinit Short', 'mac_u*')
dot.edge('If Reinit Short', 'x[t]')
dot.edge('If Reinit Short', 'T_ac')
dot.edge('x[t]', 'grad m_b[tS+1]')
dot.edge('mac_u*', 'grad m_b[tS+1]')
dot.edge('T_ac', 'T_ab[tS+1]')

# Midpoint
dot.edge('mac_psi', 'mac_umid')
dot.edge('mac_u*', 'mac_umid')
dot.edge('mac_T', 'mac_umid')
dot.edge('mac_X0', 'mac_umid')

dot.edge('mac_umid', 'mac_umid*', label='Poisson')

# Advection
dot.edge('T_bc[t]', 'T_bc[t+1]')
dot.edge('mac_umid*', 'T_bc[t+1]')

dot.edge('x[t]', 'x[t+1]')
dot.edge('mac_umid*', 'x[t+1]')




# show the image
dot.render('computation_graph', format='png', view=True)