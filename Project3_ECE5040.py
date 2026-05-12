#Copyright (C) <2026> <Sean Mullins>
#This program is free software: you can redistribute it and/or modify
#it under the terms of the GNU General Public License as published by
#the Free Software Foundation, either version 3 of the License, or
#(at your option) any later version.


import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

# Constants
c = 299792458.0         # Speed of Llight in vacuum (m/s)
mu0 = 4*np.pi*1e-7      # Permeability of free space (H/m)
eps0 = 1/(mu0*c**2)     # Permittivity of free space (F/m)
f0 = 200e12             # Source Frequency: 200THz
lambda_0 = c/f0         # Free-space wavelength (~1.5 um)
dl = lambda_0 / 20      # Spatial resolution (dx = dy). 20 points per wavelength.
dt = (dl/(np.sqrt(2)*c))*0.99   # Time step slightly below Courant limit
Nx, Ny = 400, 400       # 400 x 400 cell grid
n_steps = 5000          # Total time steps

# Waveguide
n_core = 3.5            # Refractive index of the core
n_clad = 1.5            # Refractive index of the cladding
d = 500e-9              # Height & Width of Core


eps_r = np.ones((Nx, Ny))*n_clad**2 # Updated eps_r 

ic, jc = Nx//2, Ny//2   # Center coordinates for the infinite line source
wg_h = int(d/dl)        # Waveguide Height
wg_l = int(2e-6/dl)     # Waveguide length

x1, x2 = ic-wg_l//2, ic+wg_l//2 # Center the grid
y1, y2 = jc-wg_h//2, jc+wg_h//2 # Center the grid

eps_r[x1:x2, y1:y2] = n_core**2 # Set core region to n_core^2

# ANALYTICAL DISPERSION SOLVER (TE EVEN)
def solve_beta(freq):   # Returns the propagation constant beta for a given frequency
    omega = 2*np.pi*freq
    k0 = omega/c

    def eq(beta):   # Transcendental equation for TE even mode
        kappa = np.sqrt((k0*n_core)**2 - beta**2 + 0j)  # Add small imaginary part to handle modes near cutoff
        gamma = np.sqrt(beta**2 - (k0*n_clad)**2 + 0j)  # Same as above but for gamma
        return np.real(np.tan(kappa*d/2) - gamma/kappa) # Set real part to zero for root finding

    beta_guess = k0*n_core*0.9                          # Initial guess slightly below n_core*k0 to ensure we find the guided mode solution
    beta_sol = fsolve(eq, beta_guess)                   # Solve for beta using the transcendental equation
    return np.real(beta_sol[0])                     # Return the real part of beta (propagation constant)

# FFT Function Call
def compute_fft(E, H):
    window = np.hanning(len(E)) # Hanning window to reduce spectral leakage
    E_f = np.fft.fft(E*window)  # Apply window to E before FFT
    H_f = np.fft.fft(H*window)  # Apply window to H before FFT

    freq = np.fft.fftfreq(len(E), dt)   # Frequency bins corresponding to FFT output
    pos = freq > 0  # Only consider positive frequencies for analysis

    return freq[pos], E_f[pos], H_f[pos]


# FDTD Function Call
def run_fdtd(use_mode_source):

    Ez = np.zeros((Nx, Ny)) # Initialize Ez field array
    Hx = np.zeros((Nx, Ny)) # Initialize Hx field array
    Hy = np.zeros((Nx, Ny)) # Initialize Hy field array

    Ch = dt/(mu0*dl)        # Update coefficient for H fields
    Ce = dt/(eps0*eps_r*dl) # Update coefficient for E fields (spatially varying due to eps_r)

    tau = 10e-15            # Pulse width of the Gaussian source (10 fs)
    t0 = 3*tau              # Time delay to center the pulse (3 times the pulse width)

    probe_core = (ic + wg_l//4, jc) # Probe point in the core region (1/4 wavelength from the source)
    probe_above = (ic + wg_l//4, y2 + 2)    # Probe point above the waveguide (2 cells above the top cladding)

    Ez_core, Hy_core = [], []       # Lists to record E and H at the core probe
    Ez_above, Hy_above = [], []     # Lists to record E and H at the above probe

    c1 = (c*dt - dl)/(c*dt + dl)    # Coefficient for Mur ABC (1D approximation)

    for n in range(n_steps):   

        # H update
        Hx[:,1:] -= Ch*(Ez[:,1:] - Ez[:,:-1])   # Update Hx using central difference in y
        Hy[1:,:] += Ch*(Ez[1:,:] - Ez[:-1,:])   # Update Hy using central difference in x

        # Save boundary
        Ez_l = Ez[1,:].copy()
        Ez_r = Ez[-2,:].copy()
        Ez_t = Ez[:,-2].copy()
        Ez_b = Ez[:,1].copy()

        # E update
        Ez[1:-1,1:-1] += Ce[1:-1,1:-1]*(    # Update Ez using central differences of H fields
            (Hy[2:,1:-1]-Hy[1:-1,1:-1]) -
            (Hx[1:-1,2:]-Hx[1:-1,1:-1])
        )

        # Source
        t = n*dt                            # Current time for the source pulse
        pulse = np.exp(-((t-t0)/tau)**2)    # Gaussian pulse in time

        if use_mode_source:                 # If using mode source, excite the entire cross-section of the waveguide with the mode profile
            for j in range(y1, y2):         # Loop through the waveguide height
                y_rel = (j-jc)*dl           # Relative y position from the center of the waveguide
                Ez[ic,j] += np.cos(np.pi*y_rel/(wg_h*dl))*pulse     # Cosine mode profile for the fundamental TE mode (even symmetry)
        else:                               # If using point source, excite only the center point
            Ez[ic,jc] += pulse              # Add Gaussian pulse to the center point (point source excitation)

        # Mur ABC
        Ez[0,:]  = Ez_l + c1*(Ez[1,:]-Ez[0,:])
        Ez[-1,:] = Ez_r + c1*(Ez[-2,:]-Ez[-1,:])
        Ez[:,0]  = Ez_b + c1*(Ez[:,1]-Ez[:,0])
        Ez[:,-1] = Ez_t + c1*(Ez[:,-2]-Ez[:,-1])

        # Record
        Ez_core.append(Ez[probe_core])
        Hy_core.append(Hy[probe_core])

        Ez_above.append(Ez[probe_above])
        Hy_above.append(Hy[probe_above])

    return (np.array(Ez_core), np.array(Hy_core),
            np.array(Ez_above), np.array(Hy_above))


# False returns point source, True returns mode source
print("Running A (point source)...")
EzA_c, HyA_c, EzA_a, HyA_a = run_fdtd(False)

print("Running B (mode source)...")
EzB_c, HyB_c, EzB_a, HyB_a = run_fdtd(True)


# Plots for Time Domain
time = np.arange(len(EzA_c)) * dt * 1e15    # Convert to femtoseconds for plotting

plt.figure()
plt.plot(time, EzA_c, label="Point Source")
plt.plot(time, EzB_c, label="Mode Source")
plt.title("E(t) Comparison")
plt.xlabel("Time (fs)")
plt.grid()
plt.legend()

plt.figure()
plt.plot(time, HyA_c, label="Point Source")
plt.plot(time, HyB_c, label="Mode Source")
plt.title("H(t) Comparison")
plt.xlabel("Time (fs)")
plt.grid()
plt.legend()


# FFT for Frequency Domain
freqA, EzA_f, HyA_f = compute_fft(EzA_c, HyA_c) # Only analyze the core probe for frequency domain
freqB, EzB_f, HyB_f = compute_fft(EzB_c, HyB_c) 

f_thz = freqB / 1e12 # Convert to THz for plotting


# Frequency Domain Plots
def plot_mag_phase(freq, data, title): # Helper function to plot magnitude and phase
    plt.figure()
    plt.plot(freq, np.abs(data))
    plt.title(title + " Magnitude")
    plt.xlabel("Frequency (THz)")
    plt.grid()

    plt.figure()
    plt.plot(freq, np.angle(data))
    plt.title(title + " Phase")
    plt.xlabel("Frequency (THz)")
    plt.grid()

plot_mag_phase(f_thz, EzB_f, "E(f)")
plot_mag_phase(f_thz, HyB_f, "H(f)")


# Impedance Calculation
Z_f = EzB_f / (HyB_f + 1e-12) # Add small term to avoid division by zero
plot_mag_phase(f_thz, Z_f, "Z(f)")


# Analytical Solution
print("Solving analytical beta...")
beta = np.array([solve_beta(f) for f in freqB]) # Solve beta for each frequency in freqB

omega = 2*np.pi*freqB
Z_an = omega*mu0 / beta             # Analytical impedance

distance = (ic + wg_l//4 - ic)*dl   # Distance from source to probe
E_an = np.exp(-1j*beta*distance)    # Analytical E field at the probe (assuming unit amplitude at source)


# Plots for Comparison
plt.figure()
plt.plot(f_thz, np.abs(EzB_f), label="FDTD")
plt.plot(f_thz, np.abs(E_an), '--', label="Analytical")
plt.title("E(f) Comparison")
plt.legend()
plt.grid()

abs_err_E = np.abs(EzB_f - E_an)                    # Absolute error for E
rel_err_E = abs_err_E / (np.abs(E_an)+1e-12)        # Relative error for E (add small term to avoid division by zero)

plt.figure()
plt.plot(f_thz, abs_err_E)
plt.title("E Absolute Error")
plt.grid()

plt.figure()
plt.plot(f_thz, rel_err_E)
plt.title("E Relative Error")
plt.grid()

plt.figure()
plt.plot(f_thz, np.abs(Z_f), label="FDTD")
plt.plot(f_thz, np.abs(Z_an), '--', label="Analytical")
plt.title("Z(f) Comparison")
plt.legend()
plt.grid()

abs_err_Z = np.abs(Z_f - Z_an)
rel_err_Z = abs_err_Z / (np.abs(Z_an)+1e-12)

plt.figure()
plt.plot(f_thz, abs_err_Z)
plt.title("Z Absolute Error")
plt.grid()

plt.figure()
plt.plot(f_thz, rel_err_Z)
plt.title("Z Relative Error")
plt.grid()

plt.xlim(0, 1200)
plt.show()