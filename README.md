# Ripples in a Pond

Finite Difference and Finite Element simulations of waves in a pond. This project explores various numerical methods for solving wave equations and diffusion equations on a 2D domain.

## Overview

This repository contains several numerical simulations that demonstrate different approaches to solving PDEs using Python. The simulations model wave propagation and diffusion phenomena with 3D visualizations of the evolving solutions.

## Scripts

### Core Wave Simulations

#### `wave_animation.py`
Classic **explicit finite difference** method for the 2D wave equation with damping.
- **Method**: Explicit time-stepping with second-order centered differences in space and time
- **Physics**: Models wave propagation with damping coefficient (γ = 1) and wave speed (C = 2)
- **Grid**: 60×60 spatial points over [0,1]×[0,1]
- **Time**: 10 seconds simulated in 1000 time steps
- **Initial Condition**: Gaussian blob centered at (0.5, 0.5)
- **Boundary Conditions**: Neumann boundary conditions
- **Output**: Real-time 3D surface animation showing wave displacement evolution

#### `wave_animation_crank_nicolson.py`
**Implicit Crank-Nicolson** method for improved stability and accuracy.
- **Method**: Semi-implicit time-stepping scheme that is unconditionally stable
- **Physics**: Same wave equation with damping as above
- **Grid**: 60×60 spatial points
- **Time**: 5 seconds in 500 time steps
- **Advantages**: Better stability properties; allows larger time steps than explicit methods
- **Implementation**: Uses sparse linear solver for the implicit system at each time step
- **Output**: 3D animation showing the wave evolution with smoother dynamics

#### `wave_animation_fem.py`
**Finite Element Method (FEM)** using FEniCS for professional PDE solving.
- **Method**: Implicit Euler time-stepping with FEniCS discretization
- **Physics**: Wave equation with adaptive damping profile (incorporating "PML" boundary layers)
- **Grid**: FEniCS-generated mesh on unit square with 60×60 refinement
- **Features**: 
  - Damping profile increases near boundaries to absorb waves
  - Prevents unphysical reflections from boundary
  - Higher accuracy than finite differences
- **Time Integration**: Implicit scheme for stability
- **Output**: 3D surface animation with automatic mesh handling
- **Note**: Requires FEniCS library installation

#### `wave_animation_pml.py`
**Perfectly Matched Layer (PML)** boundary absorption technique.
- **Method**: Finite difference + implicit Crank-Nicolson with PML boundary layer
- **Physics**: Wave equation with active damping in a 15% width boundary layer around the domain edges
- **Grid**: 60×60 points with Neumann BC
- **Key Feature**: Quadratic damping profile smoothly transitions from 0 (interior) to maximum (boundaries)
  - Absorbs outgoing waves to reduce reflection artifacts
- **Frame Saving**: Saves snapshots at specific time steps (0, 10, 50, 100, 200, 1000) as PNG files
- **Output**: Real-time 3D animation + frame images showing PML effectiveness
- **Visualization**: Black dotted rectangle shows PML boundary location

### Diffusion Simulation

#### `visual_pde_wave.py`
**Reaction-diffusion equation** demonstrating pattern formation.
- **Method**: Explicit finite difference with stabilization
- **Physics**: Diffusion with weak reaction term
- **Parameters**: 
  - Diffusion coefficient: D = 5
  - Stabilization constant: C = 0.01
- **Grid**: 60×60 spatial points
- **Time**: 5 seconds in 1000 time steps
- **Initial Condition**: Same Gaussian blob as wave simulations
- **Behavior**: Shows how diffusion smooths out sharp features (contrast with wave propagation)
- **Output**: 3D animation showing progressive smoothing

## Output Files

### Animation Frames
The `wave_animation_pml.py` script generates PNG images showing the wave field at different time steps:
- `frame_0.png` - Initial condition (sharp Gaussian)
- `frame_10.png` - Early wave propagation
- `frame_50.png` - Wave spreading and damping begins
- `frame_100.png` - Further wave dissipation
- `frame_200.png` - Waves approaching boundary
- `frame_1000.png` - Late-time solution after significant damping

These frames can be combined into a video to visualize the wave absorption by the PML layer.

## Project Documentation

- **`Numerical_Waves_Project_pls.pdf`** - Detailed mathematical documentation of the numerical methods, discretization schemes, convergence analysis, and comparisons between approaches.

## Key Numerical Techniques

| Method | Stability | Accuracy | Computational Cost | Best For |
|--------|-----------|----------|-------------------|----------|
| Explicit FD | Conditional (CFL) | 2nd order | Low | Quick prototyping |
| Crank-Nicolson | Unconditional | 2nd order | Medium | Accurate, larger timesteps |
| FEM | Problem-dependent | High | High | Complex domains, professional work |
| PML | Unconditional | 2nd order | Medium-High | Open domain simulations |

## Requirements

- **NumPy** - Numerical computing
- **Matplotlib** - Visualization and animation
- **SciPy** - Sparse linear algebra
- **FEniCS** (optional) - For `wave_animation_fem.py` only

Install dependencies:
```bash
pip install numpy matplotlib scipy
# For FEM support:
conda install -c conda-forge fenics  # Recommended for FEniCS
```

## Running the Scripts

Each script is standalone and creates an interactive 3D animation:

```bash
python wave_animation.py              # Explicit finite difference
python wave_animation_crank_nicolson.py  # Implicit Crank-Nicolson
python wave_animation_fem.py          # FEM with FEniCS
python wave_animation_pml.py          # PML boundary absorption + frame saving
python visual_pde_wave.py             # Diffusion equation
```

## Physical Interpretation

These simulations solve variants of the **wave equation**:
$$\frac{\partial^2 u}{\partial t^2} + \gamma \frac{\partial u}{\partial t} = c^2 \nabla^2 u$$

Where:
- **u(x,y,t)** = displacement/amplitude at position and time
- **c** = wave speed (how fast waves propagate)
- **γ** = damping coefficient (energy dissipation)
- **∇²** = Laplacian operator (spatial spreading)

Initial ripples (Gaussian bump) spread outward as waves, diminishing due to damping. Different numerical schemes offer tradeoffs between accuracy, stability, and computational efficiency.

## Applications

These methods apply to:
- **Acoustics** - Sound wave propagation
- **Seismology** - Earthquake simulation
- **Electromagnetic waves** - Radio/light propagation
- **Water waves** - Hydrodynamic modeling
- **Structural dynamics** - Vibration analysis
