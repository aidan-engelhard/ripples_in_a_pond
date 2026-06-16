# Aidan Engelhard 507131
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
import scipy.sparse as sp


C = 2 # wave speed
gamma = 1 # damping coefficient

# Spatial discretization
N = 60
h = 1/N
x = np.linspace(0, 1, N)
y = np.linspace(0, 1, N)
X, Y = np.meshgrid(x, y)

# Time discretization
T = 10
M = 1005
tau = T/M

def spatial_matrix(N, h):
    """
    Constructs the sparse matrix for the 2D Laplace operator
    using a finite difference method with Neumann boundary conditions.
    """

    # 1D Laplacian with Neumann BC
    main_diag = -2 / h**2 * np.ones(N)
    off_diag = 1 / h**2 * np.ones(N - 1)

    Dx = sp.diags(
        diagonals=[off_diag, main_diag, off_diag],
        offsets=[-1, 0, 1],
        format='csr'
    )

    # Neumann BC adjustments (double the adjacent diagonal at boundaries)
    Dx = Dx.tolil()  # easier to modify individual entries
    Dx[0, 1] = 2 / h**2
    Dx[-1, -2] = 2 / h**2
    Dx = Dx.tocsr()

    Dy = Dx.copy()  # same structure in y

    I = sp.identity(N, format='csr')

    # 2D Laplacian with Kronecker products
    D = sp.kron(I, Dx) + sp.kron(Dy, I)

    return D


def initial_condition(X, Y, x0, y0):
    # A blob centered at (x0, y0)
    return 0.5*np.exp(-100* ((X - x0)**2 + (Y - y0)**2)).reshape(-1)

def damping_profile(N, width, sigma_max):
    sigma = np.zeros((N, N))
    h = 1.0 / N
    width = int(width / h)

    for i in range(N):
        for j in range(N):
            d = min(i, j, N - 1 - i, N - 1 - j)
            if d < width:
                factor = (width - d) / width
                sigma[i, j] = sigma_max * (factor ** 2)
    return sigma.flatten()

sigma = damping_profile(N, width=0.15, sigma_max=5.0)

def plot_damping_profile(sigma_flat, N):
    """
    Plots the 2D damping profile from a flattened sigma array.
    
    Parameters:
        sigma_flat (np.ndarray): Flattened 1D array of damping coefficients.
        N (int): Grid size (assumes square grid of size N x N).
    """
    sigma_2d = sigma_flat.reshape(N, N)

    plt.figure(figsize=(6, 5))
    plt.imshow(sigma_2d, extent=[0, 1, 0, 1], origin='lower', cmap='inferno')
    plt.colorbar(label='Damping Coefficient σ(x, y)')
    plt.title("Damping Profile (σ)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.show()

#plot_damping_profile(sigma, N)


D = spatial_matrix(N, h)
U0 = initial_condition(X, Y, 0.5, 0.5)
V0 = np.zeros_like(U0)

u_current = U0.copy()
v_current = V0.copy()

Sigma_diag = sp.diags(sigma)

lhs = ((sp.eye(N**2) + (tau / 2) * Sigma_diag) - (tau**2 * C**2 / 4) * D)
rhs_v = ((sp.eye(N**2) - (tau / 2) * Sigma_diag) + (tau**2 * C**2 / 4) * D)
rhs_u = tau * C**2 * D



pml_width = 10  # number of grid points in PML
boundary_start = pml_width * h
boundary_end = 1 - pml_width * h

# 3D Plot Setup
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.set_zlim(-1, 1)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

# Initial surface plot
surf = [ax.plot_surface(X, Y, U0.reshape(N, N), cmap='viridis', edgecolor='none')]

# Add dotted line showing where the damping layer begins
zline = -1  # plot this slightly below the minimum z-limit to keep it visible

# Draw rectangle: 4 edges using ax.plot
ax.plot([boundary_start, boundary_end], [boundary_start, boundary_start], zs=zline, zdir='z', linestyle='dotted', color='black')
ax.plot([boundary_end, boundary_end], [boundary_start, boundary_end], zs=zline, zdir='z', linestyle='dotted', color='black')
ax.plot([boundary_end, boundary_start], [boundary_end, boundary_end], zs=zline, zdir='z', linestyle='dotted', color='black')
ax.plot([boundary_start, boundary_start], [boundary_end, boundary_start], zs=zline, zdir='z', linestyle='dotted', color='black')

# Add text label for timestep
time_text = ax.text2D(0.05, 0.95, '', transform=ax.transAxes)

save_frames = {0,10, 50, 100, 200, 1000}

def update(frame):
    global u_current, v_current, surf
    rhs = rhs_v @ v_current + rhs_u @ u_current
    v_new = sp.linalg.spsolve(lhs, rhs)
    u_new = u_current + (tau / 2) * (v_current + v_new)

    u_current, v_current = u_new, v_new

    # Remove previous surface
    if surf[0] is not None:
        surf[0].remove()

    # Plot new surface
    surf[0] = ax.plot_surface(X, Y, u_current.reshape(N, N), cmap = 'viridis', edgecolor='none')

    # Update time step label
    time_text.set_text(f"Time step: {frame}")

    if frame in save_frames:
        fig.canvas.draw()
        plt.savefig(f"frame_{frame}.png", dpi=150)

    return surf + [time_text]

ani = animation.FuncAnimation(fig, update, frames=M, interval=5, blit=False)
plt.show()

'''

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(U0.reshape(N, N), extent=[0, 1, 0, 1], origin='lower', cmap='viridis')
plt.colorbar(im, ax=ax, label='Wave Amplitude')

# Dotted box to show start of damping layer
boundary_start = pml_width * h
boundary_end = 1 - pml_width * h
ax.plot(
    [boundary_start, boundary_end, boundary_end, boundary_start, boundary_start],
    [boundary_start, boundary_start, boundary_end, boundary_end, boundary_start],
    linestyle='dotted', color='black'
)

ax.set_title('Top-Down View of Wave Field')
ax.set_xlabel('x')
ax.set_ylabel('y')
plt.tight_layout()

# Add text label for timestep
time_text = ax.text(0.05, 0.95, '', transform=ax.transAxes)

def update(frame):
    global u_current, v_current, surf
    rhs = rhs_v @ v_current + rhs_u @ u_current
    v_new = sp.linalg.spsolve(lhs, rhs)
    u_new = u_current + (tau / 2) * (v_current + v_new)

    u_current, v_current = u_new, v_new

    # Update image and text
    im.set_array(u_current.reshape(N, N))
    time_text.set_text(f'Time step: {frame}')
    
    return [im, time_text]

ani = animation.FuncAnimation(fig, update, frames=M, interval=5, blit=False)

plt.show()
'''
