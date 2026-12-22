import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pandas as pd

from scipy.special import gamma as GAMMA

plt.rcParams['font.size'] = 16

pre_path = "/Users/max/UCLA/Research/Codes"
path = f"{pre_path}/Data/JF2026_Fig3_Gamma_Eta_phase_diagram_open_BC/"

custom_cmap = mcolors.LinearSegmentedColormap.from_list('bog', ["#00b3ff", "#ff0000", "#FFFF00"], N=256)  # 15

eta, gamma, alpha = pd.read_csv(path + "data.txt", header=0).to_numpy().T

fig, ax = plt.subplots(figsize=(5,4), constrained_layout=True)   #cmaps: brg, tab10

im = ax.imshow(alpha.reshape((np.unique(eta).size, np.unique(gamma).size)), cmap=custom_cmap, origin='lower', extent=[ gamma.min(), gamma.max(), eta.min(), eta.max() ], aspect='auto', vmin=0, vmax=2.0)
cbar = fig.colorbar(im, ax=ax)
cbar.set_label(r"Scaling exponent ($\alpha$)")
ax.set_xlabel(r"Mean field weight exponent ($\gamma$)")
ax.set_ylabel(r"Noise strength ($\eta$)")



#BIFURCATION CURVES
x_thry = np.linspace(1.000000001, 6, 10000)
l = 1
L = 100
Rs = np.sqrt(l*L/np.pi)
a = Rs * np.sqrt( 2*np.log(2) )    #separation threshold
r0 = 2*Rs   #9.377 + 1.239*x_thry**2.462   #empirical relationship found below     (or use 2Rs)

N = 160
#MAKING UPPER BIFURCATION CURVE
d = a   #use d=a or d=2Rs or d=a/2
arg_simple = (r0/d)*N**(1/(1-x_thry))
eta_c_simple = 1 - (1/np.pi)*np.arcsin(arg_simple)
ax.plot(x_thry, eta_c_simple, "-", color="#0F4", linewidth=3)
ax.set_ylim(0, 1)

#MAKING LOWER BIFURCATION CURVE
Brackets = GAMMA(x_thry)*(r0/a)**(2*x_thry-3) - (3/(4*N**2))*GAMMA(2*x_thry-1)*(r0/a)**(4*x_thry-5) + (5/(8*N**4))*GAMMA(3*x_thry-2)*(r0/a)**(6*x_thry-7)
y_thry_lower = np.sqrt(  (l/(32*np.pi*r0)) * Brackets )
y_thry_lower_infinity = np.sqrt(  (l/(32*np.pi*r0)) * GAMMA(x_thry)*(r0/a)**(2*x_thry-3) )    #Theoretical N=infinity curve
ax.plot(x_thry, y_thry_lower_infinity, ":", color="#000000", linewidth=3)
ax.plot(x_thry, y_thry_lower, color="#000000", linewidth=3)

# plt.savefig(f"{pre_path}/Figures/Faber2026/phase_diagram_N_160.png", dpi = 500)

plt.show()
