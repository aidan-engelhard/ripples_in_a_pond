# Aidan Engelhard 507131
from fenics import *
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Parameters
c = 2.0         # Wave speed
gamma = 1.0     # Damping coefficient
T = 10.0        # Final time
M = 1000        # Number of time steps
dt = T / M      # Time step size

# Mesh and function space
N = 60
mesh = UnitSquareMesh(N, N)
V = FunctionSpace(mesh, 'Lagrange', 1)

# Define initial conditions
u0_expr = Expression('0.5*exp(-100*((x[0]-0.5)*(x[0]-0.5) + (x[1]-0.5)*(x[1]-0.5)))', degree=2)
u_n = interpolate(u0_expr, V)  # u at previous time step
v_n = interpolate(Constant(0.0), V)  # v at previous time step

# Define damping profile

class Damping(UserExpression):
    def eval(self, value, x):
        width = 0.15  # width of PML
        max_sigma = 5.0
        d = min(x[0], x[1], 1.0 - x[0], 1.0 - x[1])
        if d < width:
            factor = (width - d) / width
            value[0] = max_sigma * factor**2
        else:
            value[0] = 0.0
    def value_shape(self):
        return ()

    
sigma = Damping(degree=2)
sigma_func = interpolate(sigma, V)


# Current time step functions
u = Function(V)  # u at current time step
v = Function(V)  # v at current time step

# Trial and test functions
u_trial = TrialFunction(V)
v_trial = TrialFunction(V)
phi = TestFunction(V)
psi = TestFunction(V)

# Store solutions for animation
solutions = []

# Time-stepping loop using implicit Euler
for n in range(M):    
    # Solve for v implicitly
    a_v = (1 + 0.5*dt*sigma_func)*v_trial*psi*dx + 0.25*dt*c**2*dot(dt*grad(v_trial), grad(psi))*dx
    L_v = (1 - 0.5*dt*sigma_func)*v_n*psi*dx - dt*c**2*dot(grad(u_n)+0.25*dt*grad(v_n), grad(psi))*dx
    solve(a_v == L_v, v)
    
    # Step 1: Now solve for u using the computed v
    # u = u_n + dt*v (this is explicit now that we have v)
    a_u = u_trial*phi*dx
    L_u = (u_n + 0.5*dt*(v+v_n))*phi*dx
    solve(a_u == L_u, u)
    
    # Store the solution for animation
    solutions.append((u.copy(deepcopy=True), n * dt))
    
    # Update for next time step
    u_n.assign(u)
    v_n.assign(v)
    
    if n % 100 == 0:
        print(f"Time step {n}/{M}, t = {n*dt:.2f}")

print("Creating animation...")

# Create coordinate grids for 3D plotting
x = np.linspace(0, 1, N+1)
y = np.linspace(0, 1, N+1)
X, Y = np.meshgrid(x, y)

# Function to evaluate FEniCS function on regular grid
def fenics_to_grid(u_func, X, Y):
    """Convert FEniCS function to regular grid values"""
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            try:
                Z[i, j] = u_func(X[i, j], Y[i, j])
            except:
                Z[i, j] = 0  # Handle points outside domain
    return Z

# 3D Plot Setup
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')
ax.set_zlim(-1, 1)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Displacement')

# Initialize with first solution
u_init, _ = solutions[0]
Z_init = fenics_to_grid(u_init, X, Y)

# Animation update function
def update(frame):
    if frame >= len(solutions):
        return []
    
    u_sol, time = solutions[frame]
    
    # Clear the axes
    ax.clear()
    
    # Convert FEniCS function to grid
    Z = fenics_to_grid(u_sol, X, Y)
    
    # Create 3D surface plot
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8, 
                          linewidth=0, antialiased=True)
    
    # Set labels and limits
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(-0.6, 0.6)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Displacement')
    ax.set_title(f"Wave displacement at t={frame}")
    
    # Set viewing angle
    ax.view_init(elev=30, azim=45)
    
    return [surf]


ani = animation.FuncAnimation(fig, update, frames=M, 
                            interval=5, blit=False, repeat=True)

# Optional: Save animation
# ani.save('wave_animation.gif', writer='pillow', fps=20)

plt.tight_layout()
plt.show()