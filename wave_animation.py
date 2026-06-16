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
M = 1000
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


def initial_condition(X, Y):
    # A blob centered at center of the domain
    return 0.5*np.exp(-100 * ((X - 0.5)**2 + (Y - 0.5)**2)).reshape(-1)

D = spatial_matrix(N, h)
U0 = initial_condition(X, Y)

U1 = U0 + C**2 * tau**2 * D @ U0

U_old = U0.copy()
U_current = U1.copy()

# 3D Plot Setup
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.set_zlim(-1, 1)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

surf = [ax.plot_surface(X, Y, U0.reshape(N, N), cmap='viridis', edgecolor='none')]

# Add text label for timestep
time_text = ax.text2D(0.05, 0.95, '', transform=ax.transAxes)

def update(frame):
    global U_old, U_current, surf
    U_new = (1/(1 + (gamma * tau)/2)) * (2 * U_current + ((gamma * tau)/2 - 1)* U_old + tau**2 * C**2 * D @ U_current)
    U_old, U_current = U_current, U_new

    # Clear previous surface and plot new one
    ax.collections.clear()
    surf[0] = ax.plot_surface(X, Y, U_current.reshape(N, N), cmap='viridis', edgecolor='none')

    # Update time step label
    time_text.set_text(f"Time step: {frame}")

    return surf + [time_text]

ani = animation.FuncAnimation(fig, update, frames=M, interval=5, blit=False)
plt.show()


