


import math
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.patches as mpatches

plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 14,
    'figure.titlesize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 13,
    'axes.titlesize': 16,
    'lines.linewidth': 2,
})

#CONSTANTS
F = 96485.33 #Faraday's Constant (C/mol)
T = 298.15 #Room Operating Temperature (K)
R = 8.3145 #Gas Constant (J/mol/K)

#VOLUMES (m^3)
A_cell = 3e-3 #Area of cell (m^2)
V_neg = 125e-6  #125mL of negative electrolyte (m^3)
V_pos = 250e-6 #250mL of positive electrolyte (m^3)
V_hs = 450e-6 #450mL of headspace (m^3)
i_app =  1000 #Applied current density (A/m^2) (100 mA/cm^2 converted to A/m^2)

n_H2 = 2 #Number of electrons transferred in HER
n_Fe2 = 2 # Number of electrons transferred in Fe2+ oxidation (Eq. 1)
n_Fe3 = 1 # Number of electrons transferred in Fe3+ reduction (Eq. 2)

#Recombination Cell
alpha = 0.2 #Reactor performance SENSITIVITY ANALYSIS!!!
epsilon_Bruggeman = 0.3  # Porosity (Bruggeman Value)
epsilon_Daramic = 0.3 # Porosity of Daramic Separator changed from 0.5

delta_sep = 10e-6 #Separator thickness (m)
delta_sep_phy = 225e-6 #Separator / diffusion boundary layer thickness (m)
kappa = 15 #Bulk electrolyte conductivity (S/m)

# DIFFUSIVITY CONSTANTS (m^2/s) 
D0_H = 9.31e-9 #Diffusion coefficient of H+ in water (m^2/s)
D0_Fe2 = 7.19e-10 #Diffusion coefficient of Fe2+ (m^2/s)
D0_Fe3 = 4e-11 #Diffusion coefficient of Fe3+ (m^2/s) DOUBLE CHECK FOR CLARITY SAKE -> USING SELVERSTON as 4e-11 instead of industry
D0_K = 1.96e-9 #Diffusion coefficient of K+ (m^2/s)
D0_Cl = 2.032e-9 #Diffusion coefficient of Cl- (m^2/s)

def eff_diffusivity(D):
    return D * epsilon_Bruggeman**1.5

D_H = eff_diffusivity(D0_H)
D_Fe2 = eff_diffusivity(D0_Fe2)
D_Fe3 = eff_diffusivity(D0_Fe3)
D_K = eff_diffusivity(D0_K)
D_Cl = eff_diffusivity(D0_Cl)

def nerst_einstein(D):
    return D / (R * T) # Nernst-Einstein relation to calculate mobility from diffusivity (m^2/V/s)

u_H = nerst_einstein(D_H)
u_Fe2 = nerst_einstein(D_Fe2)
u_Fe3 = nerst_einstein(D_Fe3)
u_K = nerst_einstein(D_K)
u_Cl = nerst_einstein(D_Cl)

# CHARGE
z_Fe2 = 2 #Charge of Fe2+
z_Fe3 = 3 #Charge of Fe3+
z_K = 1 #Charge of K+
z_Cl = -1 #Charge of Cl-
z_H = 1 #Charge of H+

k3 = 1e-6 #Place holder for rate constant in Eqn 3 since nothing in literature
E0_p = 0.770 
E0_n = -0.440
E0_cell = E0_p - E0_n

#Adapted membrane Resistance value from Neyhouse to Selverston
R_mem = delta_sep_phy / (kappa*epsilon_Daramic**1.5 * A_cell) # Ohmic resistance of separator (Ohms)
R_kbase = 2e-4/A_cell #base kinetic resistance -> must be tuned for sensitivity analysis
# CHECK CHECK CHECK

#CONCENTRATIONS (mol/L) for each species in the electrolyte

Fe2_neg0 = 2.25 
Fe3_neg0 = 0.01
Fe0_neg0 = 0
H_neg0 = 1e-5 # Justified that initial pH is around 2 
K_neg0 = 2.0
Cl_neg0 = 2*Fe2_neg0 + 3*Fe3_neg0 + K_neg0 + H_neg0

Fe2_pos0 = 1.5
Fe3_pos0 = 0.5
H_pos0 = 0.25
K_pos0 = 2.0
Cl_pos0 = 2*Fe2_pos0 + 3*Fe3_pos0 + K_pos0 + H_pos0


pH2_0 = 0.0001 #Initial pressure of H2 in headspace (atm)

y0 = [
    Fe2_neg0,
    Fe3_neg0,
    Fe0_neg0,
    H_neg0,
    K_neg0,
    Fe2_pos0,
    Fe3_pos0,
    H_pos0,
    K_pos0,
    pH2_0
]

#Hydrogen evolution during charging
def r7(pH_neg):
    i7 = 123*math.exp(-1.09*pH_neg) #Current density for HER (A/m^2) from literature, function of pH NEGATIVE SIDE ONLY
    return (i7 * A_cell) / (n_H2 * F * V_neg * 1e3) #mol/(L*s) COnversion from mol/(m^3*s)

#Hydrogen evolution by acid corrosion
def r9(pH_neg):
    pH_neg = max(pH_neg, 0.2) # Avoid negative or zero pH values which would cause issues with the power function
    i9 = 11.2 * (pH_neg**-1.38) #Current density for acid corrosion (A/m^2) from literature, function of pH NEGATIVE SIDE ONLY
    return (i9 * A_cell)/(n_H2 * F * V_neg * 1e3) #mol/(L*s) COnversion from mol/(m^3*s)


#Hydrogen recombination rate 
def r4_recomb(p_H2, alpha_val=alpha):
    if p_H2 <= 0:
        return 0
    return alpha_val*(1.62 * p_H2) / (2 * F * V_pos * 1e3) #mol/(L*s) COnversion from mol/(m^3*s)


#Limiting Reduciton Fe3+ (Equation 8)

def fe3_lim(Fe3_n):
    i2 = n_Fe3 * F * D_Fe3 * (Fe3_n * 1e3) / delta_sep # Limiting current density for Fe3+ reduction (A/m^2) based on diffusion through separator, converting concentration from mol/L to mol/m^3
    return (i2 * A_cell) / (n_Fe3 * F * V_neg * 1e3) #Limiting reaction rate (mol/(L*s))


# Equation 3 in Paper: Comproportionation of Fe2+ and Fe3+ in negative electrolyte
# WEAKEST PART OF THE MODEL, SENSITIVITY ANALYSIS NEEDED
def r3_comp(Fe0_n, Fe3_n):
    # COmproportionation reaction: Fe0 + 2Fe3+ -> 3Fe2+
    return k3 * Fe0_n * Fe3_n #mol/(L*s) PLACE HOLDER k3 represents the rate constant for this reaction, which should be determined from literature

def r1_plate(charging, Fe3_n, pH_neg):
    if charging:
        i7_cur = r7(pH_neg) * n_H2 * F * V_neg * 1e3 / A_cell # Convert from mol/(L*s) to A/m^2
        i2_cur = fe3_lim(Fe3_n) * n_Fe3 * F * V_neg * 1e3 / A_cell # Convert from mol/(L*s) to A/m^2
        i_total = max(i_app - i7_cur - i2_cur, 0) # Remaining current for plating after accounting for HER and Fe3+ reduction
        return i_total * A_cell / (n_Fe2 * F * V_neg * 1e3) # Convert from A/m^2 to mol/(L*s)
    else:
        return -i_app * A_cell / (n_Fe2 * F * V_neg * 1e3) # Negative rate for discharge
    
def sep_trans (Fe2_n, Fe3_n, H_n, K_n, Fe2_p, Fe3_p, H_p, K_p, charging):
    gradient_phi = i_app / (kappa * epsilon_Daramic**1.5) 

    direction = 1 if charging else -1

    if charging:
    # Positive if cations move from positive to negative during charging
        C_Fe2 = Fe2_p
        C_Fe3 = Fe3_p
        C_H = H_p
        C_K = K_p
        C_Cl = Cl_neg0
    else:
        C_Fe2 = Fe2_n
        C_Fe3 = Fe3_n
        C_H = H_n
        C_K = K_n
        C_Cl = Cl_pos0


#Migration rate based on Nernst-Planck equation, converting concentration from mol/L to mol/m^3 for consistency with other units

    def migration(z, u , C):
        return  z * u * F * (C * 1e3) * A_cell * gradient_phi * direction / (V_neg *1e3) # mol/s

    migration17_Fe2 = migration(z_Fe2, u_Fe2, C_Fe2)
    migration17_Fe3 = migration(z_Fe3, u_Fe3, C_Fe3)
    migration17_H = migration(z_H, u_H, C_H)
    migration17_K = migration(z_K, u_K, C_K)

    def diff(D, c_p, c_n):
        return D * A_cell * (c_p - c_n) * 1e3 / (delta_sep_phy * V_neg * 1e3) # mol/s

    diffusion19_Fe2 = diff(D_Fe2, Fe2_p, Fe2_n)
    diffusion19_Fe3 = diff(D_Fe3, Fe3_p, Fe3_n)
    diffusion19_H = diff(D_H, H_p, H_n)
    diffusion19_K = diff(D_K, K_p, K_n)


    return {
        'Fe2_m': migration17_Fe2,
        'Fe2_d': diffusion19_Fe2,
        'Fe3_m': migration17_Fe3,
        'Fe3_d': diffusion19_Fe3,
        'H_m': migration17_H,
        'H_d': diffusion19_H,
        'K_m': migration17_K,
        'K_d': diffusion19_K
    }

def pH_calc(H_n, Fe3_n):

    c_eff = max((H_n + Fe3_n), 1e-10) # Avoid log(0)
    return -np.log10(c_eff)

# Voltage model: Nernst equation (OCV), Ohmic and Kinetic Losses (Terminal Voltage (Total))
def cell_volt(Fe2_n, Fe3_n, Fe0_n, Fe2_p, Fe3_p, charging, R_k=R_kbase):
    sign = 1 if charging else -1

    I = i_app * A_cell

    E_pos_cell_ratio = max(Fe3_p, 1e-10) / max(Fe2_p, 1e-10) # Avoid log(0)
    nerst_pos = E0_p + (R*T)/F * np.log(E_pos_cell_ratio) # Nernst positive electrode potential

    E_neg_cell_ratio = max(Fe2_n, 1e-10)/1 # Avoid log(0)
    nerst_neg = E0_n + (R*T)/(2*F) * np.log(E_neg_cell_ratio) # Nernst negative electrode potential

    E_ocv = nerst_pos - nerst_neg
    V_loss = I * (R_mem + R_k) # Ohmic and kinetic losses

    E_total = E_ocv + V_loss*sign

    SOC_pos = max(Fe3_p, 1e-10) / (max(Fe2_p, 1e-10) + max(Fe3_p, 1e-10)) # State of charge for positive electrode
    SOC_neg = max(Fe0_n, 1e-10) / (max(Fe0_n, 1e-10) + max(Fe2_n, 1e-10)) # State of charge for negative electrode

    return E_total, E_ocv, nerst_pos, nerst_neg, SOC_pos, SOC_neg


#Competition between hydrogen evolution and recombination

#Main ODE function for AIRFB model with recombination and HER
def AIRFB_ODE(t, y, alpha_val=alpha, R_k=R_kbase):
    
    (Fe2_n, Fe3_n, Fe0_n, H_n, K_n, Fe2_p, Fe3_p, H_p, K_p, p_H2) = [float(val) for val in y] #Float values for calculations
    
    Fe2_n = max(Fe2_n, 0)
    Fe3_n = max(Fe3_n, 0)
    Fe0_n = max(Fe0_n, 0)
    H_n = max(H_n, 0)
    K_n = max(K_n, 0)
    Fe2_p = max(Fe2_p, 0)
    Fe3_p = max(Fe3_p, 0)
    H_p = max(H_p, 0)
    K_p = max(K_p, 0)


    # Define simple charge/discharge cycle (1 hour each)
    cycle_time = 7200
    charging = (t % cycle_time) < 3600
    
    # Assume constant pH for demo (you can make this dynamic later) SENSITIVITY ANALYSIS!!!
    pH_neg = pH_calc(H_n, Fe3_n)  # Avoid log(0)
    
    r1 = r1_plate(charging, Fe3_n, pH_neg)

    r2 = fe3_lim(Fe3_n)
    
    r3 = r3_comp(Fe0_n, Fe3_n)

    r4 = r4_recomb(p_H2, alpha_val)

    r_HER = r7(pH_neg) if charging else 0

    r_corrosion = r9(pH_neg) if not charging else 0

    trans = sep_trans(Fe2_n, Fe3_n, H_n, K_n, Fe2_p, Fe3_p, H_p, K_p, charging)
    
    mig_Fe2 = trans['Fe2_m']
    diff_Fe2 = trans['Fe2_d']
    mig_Fe3 = trans['Fe3_m']
    diff_Fe3 = trans['Fe3_d']
    mig_H = trans['H_m']
    diff_H = trans['H_d']
    mig_K = trans['K_m']
    diff_K = trans['K_d']
    
    dFe2_n = 3*r3 + mig_Fe2 + r2 - r1 + diff_Fe2 + r_corrosion
    dFe0_n = r1 - r3 - r_corrosion
    dFe3_n = diff_Fe3 - 2*r3 + mig_Fe3 - r2
    dH_n =  diff_Fe3 - 2*r_HER + mig_H - 2*r_corrosion #Diff_H over diff_Fe3 since diff_Fe3 corresponds directly to the Hydrogen evolution
    dK_n = mig_K + diff_K

    dCl_n = 2*dFe2_n + 3*dFe3_n + dK_n + dH_n # For electroneutrality check
    dCl_p = -dCl_n # For electroneutrality check

    dFe2_p = -diff_Fe2 - 2*r1 - 2*r_HER - mig_Fe2 - r2 + 2*r4
    dFe3_p = 2*r1 + 2*r_HER - diff_Fe3 - mig_Fe3 + r2 - 2*r4
    dH_p = 2*r4 - diff_H - mig_H
    dK_p = -dK_n
    
 # Recombination produces 2 H+ per H2 consumed

    #Hydrogen evolution pressure rate with recombination cell
    HER_gen = ((r_HER + r_corrosion) * V_neg * 1e3) 
    Recomb_gen = r4 * (V_pos * 1e3)

    dH2_gen = HER_gen - Recomb_gen # Net mol/s of H2 generated in the system

    dH2 = (dH2_gen * R * T) / (V_hs * 101325) # Convert mol/s to atm/s using ideal gas law

    return [
        dFe2_n,     # Equation [0]
        dFe3_n,     # Equation [1]
        dFe0_n,     # Equation [2]
        dH_n,       # Equation [3]
        dK_n,      # Equation [4]
        dFe2_p,     # Equation [5]
        dFe3_p,     # Equation [6]
        dH_p,       # Equation [7]
        dK_p,      # Equation [8]
        dH2         # Equation [9]
    ]

# SIMULATION BASE DEFIINITION

def simulate_AIRFB(alpha_val=alpha, R_k=R_kbase, t_hours=10): #TIME TIME TIME
    t_span = (0, t_hours*3600)  # simulate for specified hours, converted to seconds
    t_eval = np.linspace(0, t_hours*3600, 5000)
    sol = solve_ivp(lambda t, y: AIRFB_ODE(t, y, alpha_val=alpha_val, R_k=R_k), t_span, y0, t_eval=t_eval, method='Radau', rtol=1e-6, atol=1e-9)

    #Only for Potential
    V_total = np.zeros(len(sol.t))
    V_ocv = np.zeros(len(sol.t))
    Volt_pos = np.zeros(len(sol.t))
    Volt_neg = np.zeros(len(sol.t))
    SOC_pos_arr = np.zeros(len(sol.t))
    SOC_neg_arr = np.zeros(len(sol.t))

    for i, t in enumerate(sol.t):
        time_cycle = 7200
        charging = (t % time_cycle) < 3600
        Fe2_n, Fe3_n, Fe0_n, Fe2_p, Fe3_p = sol.y[0,i], sol.y[1,i], sol.y[2,i], sol.y[5,i], sol.y[6,i]
        Fe0_n_max = max(Fe0_n, 1e-10) # Avoid log(0)
        (V_total[i], V_ocv[i], Volt_pos[i], Volt_neg[i], SOC_pos_arr[i], SOC_neg_arr[i]) = cell_volt(Fe2_n, Fe3_n, Fe0_n_max, Fe2_p, Fe3_p, charging, R_k)
    
    return sol, V_total, V_ocv, Volt_pos, Volt_neg, SOC_pos_arr, SOC_neg_arr



sol, V_total, V_ocv, Volt_pos, Volt_neg, SOC_pos_arr, SOC_neg_arr = simulate_AIRFB()

t_hours = sol.t / 3600

fig,axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].plot(t_hours, sol.y[9], label="H2 Pressure (atm)")
axes[0].set_xlabel("Time (hours)")
axes[0].set_ylabel("Hydrogen Pressure (atm)")
#axes[0].set_title("Hydrogen Pressure Evolution")
axes[0].legend()
axes[0].grid()

axes[1].plot(t_hours, sol.y[5], label="Fe2+ (pos)")
axes[1].plot(t_hours, sol.y[6], label="Fe3+ (pos)")
axes[1].plot(t_hours, sol.y[0], label="Fe2+ (neg)")
axes[1].plot(t_hours, sol.y[1], label="Fe3+ (neg)")
axes[1].set_xlabel("Time (hours)")
axes[1].set_ylabel("Concentration (mol/L)")
#axes[1].set_title("Iron Species Concentration Evolution")
axes[1].legend()
axes[1].grid()

axes[2].plot(t_hours, sol.y[3], label="H+ (neg)")
axes[2].plot(t_hours, sol.y[7], label="H+ (pos)")
axes[2].set_xlabel("Time (hours)")
axes[2].set_ylabel("Concentration (mol/L)")
#axes[2].set_title("Hydrogen Ion Concentration")
axes[2].legend()
axes[2].grid()
plt.tight_layout()
plt.show()

#PRESENTATION RESULTS

# Colours for Charging and Discharging cycles
C_charge = "#d0eaff"
C_discharge = "#fff3cd"

def shade_cycles(ax, t_hours, cycle_hours=1.0, n_cycles=None, label_cycles=False):
    t_max = t_hours[-1]
    if n_cycles is None:
        n_cycles = int(t_max / cycle_hours) + 1


    for i in range(n_cycles):
        t_start = i * cycle_hours
        t_end = t_start + cycle_hours
        if t_start >= t_max:
            break
        t_end = min(t_end, t_max)

        is_charge = (i % 2 == 0)
        color  = C_charge if is_charge else C_discharge

        ax.axvspan(t_start, t_end, color=color, alpha=0.35, zorder=0, lw=0)

    # Legend patches for charge / discharge
    charge_patch = mpatches.Patch(color=C_charge, alpha=0.5, label="Charging")
    discharge_patch = mpatches.Patch(color=C_discharge, alpha=0.5, label="Discharging")
    return charge_patch, discharge_patch


fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(t_hours, sol.y[9], label="H$_2$ pressure")

# Internal Graph limits
###ax.set_xlim(t_hours[0], t_hours[-1])
###ax.set_ylim(bottom=0)

cp, dp = shade_cycles(ax, t_hours)
ax.set_xlabel("Time (h)", fontsize=14)
ax.set_ylabel("H$_2$ Pressure (atm)", fontsize=14)
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper left")
ax.grid(True, linestyle="--", alpha=0.4, zorder=1)
plt.tight_layout()
plt.show()

print("Max H2 Pressure (atm):", max(sol.y[9]))
print("Final H2 Pressure (atm):", sol.y[9][-1])


cp, dp = shade_cycles(ax, t_hours)
ax.plot(t_hours, sol.y[3], label="H+ (neg)")
ax.plot(t_hours, sol.y[7], label="H+ (pos)")
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper right", fontsize=14)
ax.set_xlabel("Time (hours)", fontsize=14)
ax.set_ylabel("Concentration (mol/L)", fontsize=14)
plt.grid()
plt.show()
"""
cp, dp = shade_cycles(ax, t_hours)
ax.plot(t_hours, sol.y[0], label="Fe2+ (neg)")
ax.plot(t_hours, sol.y[1], label="Fe3+ (neg)")
ax.plot(t_hours, sol.y[6], label="Fe3+ (pos)")
ax.plot(t_hours, sol.y[5], label="Fe2+ (pos)")
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper right")
ax.set_xlabel("Time (hours)", fontsize=12)
ax.set_ylabel("Concentration (mol/L)", fontsize=12)
plt.grid()
plt.show()

plt.plot(t_hours, sol.y[9], label="Hydrogen Pressure (atm)")
plt.xlabel("Time (hours)", fontsize=12)
plt.ylabel("Hydrogen Pressure (atm)", fontsize=12)
plt.legend()
plt.grid()
plt.show()
"""
#Graphing of i7 (HER Current Density) vs. pH
pH_values = np.linspace(0.1, 2.0, 20)
i7_values = [123*math.exp(-1.09*pH) for pH in pH_values]
plt.figure(figsize=(10,6))
plt.plot(pH_values, i7_values, marker='o', linestyle='-')
plt.xlabel('pH', fontsize=14)
plt.ylabel('HER Current Density (A/m^2)', fontsize=14)
#plt.title('HER Current Density vs. pH')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Graphing of i9 (Acid Corrosion Current Density) vs. pH
pH_values = np.linspace(0.1, 2.0, 20)
i9_values = [11.2 * (pH**-1.38) for pH in pH_values]

plt.figure(figsize=(10,6))
plt.plot(pH_values, i9_values, marker='o', linestyle='-')
plt.xlabel('pH', fontsize=14)
plt.ylabel('Acid Corrosion Current Density (A/m^2)', fontsize=14)
#plt.title('Acid Corrosion Current Density vs. pH')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# VOLTAGE MODEL

fig, axes = plt.subplots(1,3, figsize=(16, 5))

cp, dp = shade_cycles(axes[0], t_hours)
cp2, dp2 = shade_cycles(axes[1], t_hours)
cp3, dp3 = shade_cycles(axes[2], t_hours)

axes[0].plot(t_hours, V_ocv, label = "Open Circuit Voltage (V)")
axes[0].plot(t_hours, V_total, label = "Terminal Voltage (V)")
axes[0].plot(t_hours, Volt_pos, label = "Positive Electrode Potential (V)")
axes[0].plot(t_hours, Volt_neg, label = "Negative Electrode Potential (V)")
axes[0].fill_between(t_hours, V_ocv, V_total, color='lightcoral', alpha=0.2, label='Voltage Losses (V)')
handles, labels = axes[0].get_legend_handles_labels()
axes[0].set_xlabel("Time (hours)", fontsize=14)
axes[0].set_ylabel("Voltage (V)", fontsize=14)
#axes[0].set_title("Cell Voltage Evolution")
axes[0].legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="center right", fontsize=14)
axes[0].grid()

axes[1].plot(t_hours, abs(V_ocv - V_total), label="Voltage Losses (V)")
I_val = i_app * A_cell
axes[1].axhline(I_val * R_mem  * 1000, color='steelblue', ls='--', lw=1.5, label=f'R_mem only = {I_val*R_mem*1000:.1f} mV')
axes[1].axhline(I_val * R_kbase * 1000, color='darkorange', ls='--', lw=1.5, label=f'R_k only = {I_val*R_kbase*1000:.1f} mV')
axes[1].set_ylabel('Overpotential (mV)', fontsize=14)
axes[1].set_xlabel("Time (hours)", fontsize=14)
handles, labels = axes[1].get_legend_handles_labels()
axes[1].legend(handles + [cp2, dp2], labels + ["Charging", "Discharging"], loc="center right", fontsize=14)
axes[1].grid(True, alpha=0.3)
#axes[1].set_title('Overpotential Evolution')

axes[2].plot(t_hours, SOC_pos_arr, label="Positive Electrode SOC")
axes[2].plot(t_hours, SOC_neg_arr, label="Negative Electrode SOC")
axes[2].set_xlabel("Time (hours)", fontsize=14)
axes[2].set_ylabel("State of Charge (SOC)", fontsize=14)
#axes[2].set_title("State of Charge Evolution")
handles, labels = axes[2].get_legend_handles_labels()
axes[2].legend(handles + [cp3, dp3], labels + ["Charging", "Discharging"], loc="upper right", fontsize=14)
axes[2].grid()
plt.tight_layout()
plt.show()


# PRESENTATION VOLTAGE MODEL

fig0,ax0 = plt.subplots(figsize=(14, 5))

cp, dp = shade_cycles(ax0, t_hours)
ax0.plot(t_hours, V_ocv, label = "Open Circuit Voltage (V)")
ax0.plot(t_hours, V_total, label = "Terminal Voltage (V)")
ax0.plot(t_hours, Volt_pos, label = "Positive Electrode Potential (V)")
ax0.plot(t_hours, Volt_neg, label = "Negative Electrode Potential (V)")
ax0.fill_between(t_hours, V_ocv, V_total, color='lightcoral', alpha=0.2, label='Voltage Losses (V)')
handles, labels = ax0.get_legend_handles_labels()
ax0.set_xlabel("Time (hours)", fontsize=14)
ax0.set_ylabel("Voltage (V)", fontsize=14)
ax0.legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper right", bbox_to_anchor=(1.8, 1), frameon=True, fontsize=14)
ax0.grid()
plt.tight_layout()
plt.show()

fig1, ax1 = plt.subplots(figsize=(14, 5))
cp2_1, dp2_1 = shade_cycles(ax1, t_hours)
ax1.plot(t_hours, SOC_pos_arr, label="Positive Electrode SOC")
ax1.plot(t_hours, SOC_neg_arr, label="Negative Electrode SOC")
ax1.set_xlabel("Time (hours)", fontsize=14)
ax1.set_ylabel("State of Charge (SOC)", fontsize=14)
handles, labels = ax1.get_legend_handles_labels()
ax1.legend(handles + [cp2_1, dp2_1], labels + ["Charging", "Discharging"], loc="upper right", bbox_to_anchor=(1.8, 1), frameon=True, fontsize=14)
ax1.grid()
plt.tight_layout()
plt.show()


# 1. Sensitivity Analysis: ALPHA

alpha_vals = [0.1, 0.2, 0.25, 0.33, 0.5, 0.75, 1.0]
colours = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
results_a = {}

for a in alpha_vals:
    s,*_ = simulate_AIRFB(alpha_val=a)
    results_a[a] = s
    print(f" Alpha ={a:.2f} at peka pH2 = {max(s.y[9]):.4f} atm")
    #Print final pH2 value for each alpha to see the trend
    print(f" Final pH2 Pressure for alpha={a:.2f}: {s.y[9][-1]:.4f} atm")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
cp, dp = shade_cycles(axes[0], t_hours)

#axes[0].set_title("Sensitivity Analysis: Varying Recombination Factor (alpha)")
for a, col in zip(alpha_vals, colours):
    s = results_a[a]
    axes[0].plot(s.t / 3600, s.y[9], label=f'alpha={a}', color=col)
handles, labels = axes[0].get_legend_handles_labels()
axes[0].set_xlabel("Time (hours)", fontsize=12)
axes[0].set_ylabel("Hydrogen Pressure (atm)", fontsize=12)
#xes[0].set_title("Sensitivity Analysis of recombination Factor (alpha) against Hydrogen Pressure")
axes[0].legend(
    handles + [cp, dp],
    labels + ["Charging", "Discharging"],
    loc="upper left",
    bbox_to_anchor=(1.05, 1),
    frameon=True
)
axes[0].grid(True, alpha=0.3)

peak_pH2 = [max(results_a[a].y[9]) for a in alpha_vals]
axes[1].bar([str(a) for a in alpha_vals], peak_pH2, color=colours, alpha = 0.5)
axes[1].set_xlabel("Recombination Factor (alpha)", fontsize=12)
axes[1].set_ylabel("Peak Hydrogen Pressure (atm)", fontsize=12)
#axes[1].set_title("Peak Hydrogen Pressure vs. Recombination Factor")
axes[1].grid(True, alpha=0.3, axis='y')
for i, (a, p) in enumerate(zip(alpha_vals, peak_pH2)):
    axes[1].text(i, p + 0.003, f'{p:.3f}', ha='center', fontsize=9)

plt.tight_layout()
plt.show()

# VOLTAGE SENSITIVITY ANALYSIS
def simulate_AIRFB_voltage(T_val=T, i_app_val=i_app, kappa_val=kappa,
                            alpha_val=alpha, t_hours=10):
    R_mem_val = delta_sep_phy / (kappa_val * epsilon_Daramic**1.5 * A_cell)

    def ode_local(t, y):
        (Fe2_n, Fe3_n, Fe0_n, H_n, K_n, Fe2_p, Fe3_p, H_p, K_p, p_H2) = [float(v) for v in y]

        Fe2_n = max(Fe2_n, 0); Fe3_n = max(Fe3_n,0); Fe0_n = max(Fe0_n, 0)
        H_n   = max(H_n,0); K_n = max(K_n, 0); Fe2_p = max(Fe2_p, 0)
        Fe3_p = max(Fe3_p, 0); H_p= max(H_p, 0); K_p = max(K_p,   0)

        cycle_time = 7200
        charging= (t % cycle_time) < 3600
        pH_neg  = pH_calc(H_n, Fe3_n)

        # only i_app_val is varied
        r1 = r1_plate(charging, Fe3_n, pH_neg)
        r2 = fe3_lim(Fe3_n)
        r3 = r3_comp(Fe0_n, Fe3_n)
        r4 = r4_recomb(p_H2, alpha_val)
        r_HER = r7(pH_neg) if charging else 0
        r_corrosion = r9(pH_neg) if not charging else 0

        if charging:
            i7_cur = r7(pH_neg) * n_H2 * F * V_neg * 1e3 / A_cell
            i2_cur = fe3_lim(Fe3_n) * n_Fe3 * F * V_neg * 1e3 / A_cell
            i_rem = max(i_app_val - i7_cur - i2_cur, 0)
            r1 = i_rem * A_cell / (n_Fe2 * F * V_neg * 1e3)
        else:
            r1 = -i_app_val * A_cell / (n_Fe2 * F * V_neg * 1e3)

        trans = sep_trans(Fe2_n, Fe3_n, H_n, K_n, Fe2_p, Fe3_p, H_p, K_p, charging)

        mig_Fe2 = trans['Fe2_m']; diff_Fe2 = trans['Fe2_d']
        mig_Fe3 = trans['Fe3_m']; diff_Fe3 = trans['Fe3_d']
        mig_H = trans['H_m'];   diff_H = trans['H_d']
        mig_K = trans['K_m'];   diff_K = trans['K_d']

        dFe2_n = 3*r3 + mig_Fe2 + r2 - r1 + diff_Fe2 + r_corrosion
        dFe0_n = r1 - r3 - r_corrosion
        dFe3_n = diff_Fe3 - 2*r3 + mig_Fe3 - r2
        dH_n = diff_Fe3 - 2*r_HER + mig_H - 2*r_corrosion
        dK_n = mig_K + diff_K

        dFe2_p = -diff_Fe2 - 2*r1 - 2*r_HER - mig_Fe2 - r2 + 2*r4
        dFe3_p =  2*r1 + 2*r_HER - diff_Fe3 - mig_Fe3 + r2 - 2*r4
        dH_p =  2*r4 - diff_H - mig_H
        dK_p = -dK_n

        HER_gen = (r_HER + r_corrosion) * V_neg * 1e3
        Recomb_gen = r4 * V_pos * 1e3
        dH2 = ((HER_gen - Recomb_gen) * R * T_val) / (V_hs * 101325)

        return [dFe2_n, dFe3_n, dFe0_n, dH_n, dK_n, dFe2_p, dFe3_p, dH_p, dK_p, dH2]

    t_span = (0, t_hours * 3600)
    t_eval = np.linspace(0, t_hours * 3600, 5000)
    sol    = solve_ivp(ode_local, t_span, y0, t_eval=t_eval, method='Radau', rtol=1e-6, atol=1e-9)

    def cell_volt_local(Fe2_n, Fe3_n, Fe0_n, Fe2_p, Fe3_p, charging):
        sign = 1 if charging else -1
        I    = i_app_val * A_cell

        nerst_pos = E0_p + ((R*T_val)/F)*np.log(max(Fe3_p, 1e-10)/max(Fe2_p, 1e-10))
        nerst_neg = E0_n + ((R*T_val)/(2*F))*np.log(max(Fe2_n, 1e-10))
        E_ocv = nerst_pos - nerst_neg
        V_loss = I * (R_mem_val + R_kbase)
        E_total = E_ocv + sign * V_loss

        SOC_pos = max(Fe3_p, 1e-10)/(max(Fe2_p, 1e-10)+max(Fe3_p, 1e-10))
        SOC_neg = max(Fe0_n, 1e-10)/(max(Fe0_n, 1e-10)+max(Fe2_n, 1e-10))
        return E_total, E_ocv, nerst_pos, nerst_neg, SOC_pos, SOC_neg

    n_pts = len(sol.t)
    V_total_arr = np.zeros(n_pts); V_ocv_arr   = np.zeros(n_pts)
    SOC_pos_arr = np.zeros(n_pts); SOC_neg_arr = np.zeros(n_pts)

    for i, t in enumerate(sol.t):
        charging = (t % 7200) < 3600
        Fe2_n, Fe3_n, Fe0_n = sol.y[0,i], sol.y[1,i], max(sol.y[2,i], 1e-10)
        Fe2_p, Fe3_p = sol.y[5,i], sol.y[6,i]
        (V_total_arr[i], V_ocv_arr[i], _, _, SOC_pos_arr[i], SOC_neg_arr[i]) = cell_volt_local(Fe2_n, Fe3_n, Fe0_n, Fe2_p, Fe3_p, charging)

    return sol, V_total_arr, V_ocv_arr, SOC_pos_arr, SOC_neg_arr


# Voltage: Temperature Sensitivity

T_vals   = [273.15, 283.15, 298.15, 313.15, 333.15]   # 0, 10, 25, 40, 60 °C
T_labels = [f"{int(T_v - 273.15)}°C" for T_v in T_vals]
colours_T = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

results_T = {}
print("Temperature Sensitivity")
for T_v, T_lbl in zip(T_vals, T_labels):
    s, V_tot, V_ocv_a, SOC_p, SOC_n = simulate_AIRFB_voltage(T_val=T_v)
    results_T[T_lbl] = (s, V_tot, V_ocv_a, SOC_p, SOC_n)
    avg_charge_V  = np.mean([V_tot[i] for i, t in enumerate(s.t) if (t % 7200) < 3600])
    avg_discharge_V = np.mean([V_tot[i] for i, t in enumerate(s.t) if (t % 7200) >= 3600])
    print(f"  Temp={T_lbl:>6s}, Avg Charge V = {avg_charge_V:.3f} V, Avg Discharge V = {avg_discharge_V:.3f} V")

fig0, ax0 = plt.subplots(figsize=(10, 6))
cp, dp = shade_cycles(ax0, t_hours)
for (T_lbl, (s, V_tot, V_ocv_a, SOC_p, SOC_n)), col in zip(results_T.items(), colours_T):
    ax0.plot(s.t / 3600, V_tot, lw=1.8, label=T_lbl, color=col)
handles, labels = ax0.get_legend_handles_labels()
ax0.legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper left",
    bbox_to_anchor=(1.05, 1),
    frameon=True,
    fontsize=14
)
ax0.set_xlabel("Time (hours)", fontsize=14)
ax0.set_ylabel("Voltage (V)", fontsize=14)
ax0.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

# Open Circuit Voltage
fig1, ax1 = plt.subplots(figsize=(10, 6))
cp, dp = shade_cycles(ax1, t_hours)
for (T_lbl, (s, V_tot, V_ocv_a, SOC_p, SOC_n)), col in zip(results_T.items(), colours_T):
    ax1.plot(s.t / 3600, V_ocv_a, lw=1.8, label=T_lbl, color=col)
handles, labels = ax1.get_legend_handles_labels()
ax1.legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper left",
    bbox_to_anchor=(1.05, 1),
    frameon=True,
    fontsize=14
)
ax1.set_xlabel("Time (hours)", fontsize=14)
ax1.set_ylabel("OCV (V)", fontsize=14)
ax1.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

# Positive Electrode SOC
fig2, ax2 = plt.subplots(figsize=(10, 6))
cp, dp = shade_cycles(ax2, t_hours)
for (T_lbl, (s, V_tot, V_ocv_a, SOC_p, SOC_n)), col in zip(results_T.items(), colours_T):
    ax2.plot(s.t / 3600, SOC_p, lw=1.8, label=T_lbl, color=col)
handles, labels = ax2.get_legend_handles_labels()
ax2.legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper left",
    bbox_to_anchor=(1.05, 1),
    frameon=True,
    fontsize=14
)
ax2.set_xlabel("Time (hours)", fontsize=14)
ax2.set_ylabel("SOC", fontsize=14)
ax2.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()
"""
T_vals   = [273.15, 283.15, 298.15, 313.15, 333.15]   # 0, 10, 25, 40, 60 °C
T_labels = [f"{int(T_v - 273.15)}°C" for T_v in T_vals]
colours_T = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

results_T = {}
print("Temperature Sensitivity")
for T_v, T_lbl in zip(T_vals, T_labels):
    s, V_tot, V_ocv_a, SOC_p, SOC_n = simulate_AIRFB_voltage(T_val=T_v)
    results_T[T_lbl] = (s, V_tot, V_ocv_a, SOC_p, SOC_n)
    avg_charge_V  = np.mean([V_tot[i] for i, t in enumerate(s.t) if (t % 7200) < 3600])
    avg_discharge_V = np.mean([V_tot[i] for i, t in enumerate(s.t) if (t % 7200) >= 3600])
    print(f"  Temp={T_lbl:>6s}, Avg Charge V = {avg_charge_V:.3f} V, Avg Discharge V = {avg_discharge_V:.3f} V")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
cp, dp = shade_cycles(axes[0], t_hours)
cp2, dp2 = shade_cycles(axes[1], t_hours)
cp3, dp3 = shade_cycles(axes[2], t_hours)

for (T_lbl, (s, V_tot, V_ocv_a, SOC_p, SOC_n)), col in zip(results_T.items(), colours_T):
    th = s.t / 3600
    #Axes[0] plots the terminal voltage for different temperatures
    axes[0].plot(th, V_tot,   lw=1.8, label=T_lbl, color=col)
    #Axes[1] plots the OCV to show how it changes with temperature
    axes[1].plot(th, V_ocv_a, lw=1.8, label=T_lbl, color=col)
    axes[2].plot(th, SOC_p,   lw=1.8, label=T_lbl, color=col)

for ax, title, ylabel, leg_loc, (cp_i, dp_i) in zip(
        axes, ["Terminal Voltage", "Open Circuit Voltage", "Positive Electrode SOC"], ["Voltage (V)", "OCV (V)", "SOC"], ["lower right", "lower right", "upper right"], [(cp, dp), (cp2, dp2), (cp3, dp3)]):
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [cp_i, dp_i], labels + ["Charging", "Discharging"],
              loc=leg_loc, fontsize=10)
    ax.set_xlabel("Time (hours)", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()
"""

# Voltage: Current Density Sensitivity
i_app_vals = [250, 500, 750, 1000, 1500, 2000]   # A/m^2
i_app_labels = [f"{i} A/m^2" for i in i_app_vals]
colours_i  = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

results_i = {}
print("\nApplied Current Density Sensitivity")
for i_v, i_lbl in zip(i_app_vals, i_app_labels):
    s, V_tot, V_ocv_a, SOC_p, SOC_n = simulate_AIRFB_voltage(i_app_val=i_v)
    results_i[i_lbl] = (s, V_tot, V_ocv_a, SOC_p, SOC_n)
    eta = np.mean(np.abs(V_ocv_a - V_tot))
    print(f"  i_app={i_v:>5} A/m^2, Avg overpotential = {eta*1000:.1f} mV")
# Terminal Voltage
fig0, ax0 = plt.subplots(figsize=(10, 6))
cp, dp = shade_cycles(ax0, t_hours)
for (i_lbl, (s, V_tot, V_ocv_a, SOC_p, SOC_n)), col in zip(results_i.items(), colours_i):
    ax0.plot(s.t / 3600, V_tot, lw=1.8, label=i_lbl, color=col)
handles, labels = ax0.get_legend_handles_labels()
ax0.legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper left",
    bbox_to_anchor=(1.05, 1),
    frameon=True,
    fontsize=14
)
ax0.set_xlabel("Time (hours)", fontsize=14)
ax0.set_ylabel("Voltage (V)", fontsize=14)
ax0.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

# Overpotential
fig1, ax1 = plt.subplots(figsize=(10, 6))
cp, dp = shade_cycles(ax1, t_hours)
for (i_lbl, (s, V_tot, V_ocv_a, SOC_p, SOC_n)), col in zip(results_i.items(), colours_i):
    eta = np.abs(V_ocv_a - V_tot)
    ax1.plot(s.t / 3600, eta * 1000, lw=1.8, label=i_lbl, color=col)
handles, labels = ax1.get_legend_handles_labels()
ax1.legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper left",
    bbox_to_anchor=(1.05, 1),
    frameon=True,
    fontsize=14
)
ax1.set_xlabel("Time (hours)", fontsize=14)
ax1.set_ylabel("Overpotential (mV)", fontsize=14)
ax1.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

# Positive Electrode SOC
fig2, ax2 = plt.subplots(figsize=(10, 6))
cp, dp = shade_cycles(ax2, t_hours)
for (i_lbl, (s, V_tot, V_ocv_a, SOC_p, SOC_n)), col in zip(results_i.items(), colours_i):
    ax2.plot(s.t / 3600, SOC_p, lw=1.8, label=i_lbl, color=col)
handles, labels = ax2.get_legend_handles_labels()
ax2.legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper left",
    bbox_to_anchor=(1.05, 1),
    frameon=True,
    fontsize=14
)
ax2.set_xlabel("Time (hours)", fontsize=14)
ax2.set_ylabel("SOC", fontsize=14)
ax2.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()
"""
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
cp, dp = shade_cycles(axes[0], t_hours)
cp2, dp2 = shade_cycles(axes[1], t_hours)
cp3, dp3 = shade_cycles(axes[2], t_hours)

for (i_lbl, (s, V_tot, V_ocv_a, SOC_p, SOC_n)), col in zip(results_i.items(), colours_i):
    th  = s.t / 3600
    eta = np.abs(V_ocv_a - V_tot)
    axes[0].plot(th, V_tot, lw=1.8, label=i_lbl, color=col)
    axes[1].plot(th, eta * 1000, lw=1.8, label=i_lbl, color=col)   # mV
    axes[2].plot(th, SOC_p, lw=1.8, label=i_lbl, color=col)

for ax, title, ylabel, leg_loc, (cp_i, dp_i) in zip(
        axes,
        ["Terminal Voltage", "Overpotential", "Positive Electrode SOC"],
        ["Voltage (V)", "Overpotential (mV)", "SOC"],
        ["lower right", "upper right", "upper right"],
        [(cp, dp), (cp2, dp2), (cp3, dp3)]):
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [cp_i, dp_i], labels + ["Charging", "Discharging"],
              loc=leg_loc, fontsize=10)
    ax.set_xlabel("Time (hours)", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    #ax.set_title(f"Current Density Sensitivity: {title}", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()
"""
mean_eta_mV = [np.mean(np.abs(V_ocv_a - V_tot)) * 1000
               for (_, (_, V_tot, V_ocv_a, _, _)) in results_i.items()]

plt.figure(figsize=(10, 6))
bars = plt.bar(i_app_labels, mean_eta_mV, color=colours_i, alpha=0.6)
for bar, val in zip(bars, mean_eta_mV):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}', ha='center', fontsize=14)
plt.xlabel("Applied Current Density (A/m^2)", fontsize=14)
plt.ylabel("Average Overpotential (mV)", fontsize=14)
#plt.title("Average Overpotential vs. Applied Current Density", fontsize=12)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()


# Voltage: Electrolyte Conductivity Sensitivity

kappa_vals = [5, 10, 15, 20, 30]   # S/m
kappa_labels = [f"κ = {k} S/m" for k in kappa_vals]
colours_k = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

results_kappa = {}
print("\n Electrolyte Conductivity Sensitivity")
for k_v, k_lbl in zip(kappa_vals, kappa_labels):
    R_mem_k = delta_sep_phy / (k_v * epsilon_Daramic**1.5 * A_cell)
    s, V_tot, V_ocv_a, SOC_p, SOC_n = simulate_AIRFB_voltage(kappa_val=k_v)
    results_kappa[k_lbl] = (s, V_tot, V_ocv_a, SOC_p, SOC_n)
    print(f"  {k_lbl} | R_mem = {R_mem_k:.4f} Ω | "
          f"ohmic drop = {i_app * A_cell * R_mem_k * 1000:.1f} mV")
    

fig0, ax0 = plt.subplots(figsize=(14, 5))
cp, dp = shade_cycles(ax0, t_hours)
for (k_lbl, (s, V_tot, V_ocv_a, SOC_p, SOC_n)), col in zip(results_kappa.items(), colours_k):
    ax0.plot(s.t / 3600, V_tot, lw=1.8, label=k_lbl, color=col)
handles, labels = ax0.get_legend_handles_labels()
ax0.legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper left",
    bbox_to_anchor=(1.05, 1),
    frameon=True,
    fontsize=14
)
ax0.set_xlabel("Time (hours)", fontsize=14)
ax0.set_ylabel("Voltage (V)", fontsize=14)
ax0.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

# Overpotential
fig1, ax1 = plt.subplots(figsize=(14, 5))
cp, dp = shade_cycles(ax1, t_hours)
for (k_lbl, (s, V_tot, V_ocv_a, SOC_p, SOC_n)), col in zip(results_kappa.items(), colours_k):
    eta = np.abs(V_ocv_a - V_tot)
    ax1.plot(s.t / 3600, eta * 1000, lw=1.8, label=k_lbl, color=col)
handles, labels = ax1.get_legend_handles_labels()
ax1.legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper left",
    bbox_to_anchor=(1.05, 1),
    frameon=True,
    fontsize=14
)
ax1.set_xlabel("Time (hours)", fontsize=14)
ax1.set_ylabel("Overpotential (mV)", fontsize=14)
ax1.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

# Positive Electrode SOC
fig2, ax2 = plt.subplots(figsize=(14, 5))
cp, dp = shade_cycles(ax2, t_hours)
for (k_lbl, (s, V_tot, V_ocv_a, SOC_p, SOC_n)), col in zip(results_kappa.items(), colours_k):
    ax2.plot(s.t / 3600, SOC_p, lw=1.8, label=k_lbl, color=col)
handles, labels = ax2.get_legend_handles_labels()
ax2.legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper left",
    bbox_to_anchor=(1.05, 1),
    frameon=True,
    fontsize=14
)
ax2.set_xlabel("Time (hours)", fontsize=14)
ax2.set_ylabel("SOC", fontsize=14)
ax2.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()
"""
kappa_vals = [5, 10, 15, 20, 30]   # S/m
kappa_labels = [f"κ = {k} S/m" for k in kappa_vals]
colours_k = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

results_kappa = {}
print("\n── Electrolyte Conductivity Sensitivity ──")
for k_v, k_lbl in zip(kappa_vals, kappa_labels):
    R_mem_k = delta_sep_phy / (k_v * epsilon_Daramic**1.5 * A_cell)
    s, V_tot, V_ocv_a, SOC_p, SOC_n = simulate_AIRFB_voltage(kappa_val=k_v)
    results_kappa[k_lbl] = (s, V_tot, V_ocv_a, SOC_p, SOC_n)
    print(f"  {k_lbl} | R_mem = {R_mem_k:.4f} Ω | "
          f"ohmic drop = {i_app * A_cell * R_mem_k * 1000:.1f} mV")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
cp, dp   = shade_cycles(axes[0], t_hours)
cp2, dp2 = shade_cycles(axes[1], t_hours)
cp3, dp3 = shade_cycles(axes[2], t_hours)

for (k_lbl, (s, V_tot, V_ocv_a, SOC_p, SOC_n)), col in zip(results_kappa.items(), colours_k):
    th  = s.t / 3600
    eta = np.abs(V_ocv_a - V_tot)
    axes[0].plot(th, V_tot,   lw=1.8, label=k_lbl, color=col)
    axes[1].plot(th, eta * 1000, lw=1.8, label=k_lbl, color=col)
    axes[2].plot(th, SOC_p,   lw=1.8, label=k_lbl, color=col)

for ax, title, ylabel, leg_loc, (cp_i, dp_i) in zip(
        axes,
        ["Terminal Voltage", "Overpotential", "Positive Electrode SOC"],
        ["Voltage (V)", "Overpotential (mV)", "SOC"],
        ["lower right", "upper right", "upper right"],
        [(cp, dp), (cp2, dp2), (cp3, dp3)]):
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [cp_i, dp_i], labels + ["Charging", "Discharging"],
              loc=leg_loc, fontsize=10)
    ax.set_xlabel("Time (hours)", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    #ax.set_title(f"Conductivity Sensitivity: {title}", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()
"""
# bar chart for sensitivity analysis: ohmic R_mem drop vs. kappa
R_mem_drops_mV = [i_app * A_cell * delta_sep_phy /
                   (k_v * epsilon_Daramic**1.5 * A_cell) * 1000
                   for k_v in kappa_vals]

plt.figure(figsize=(10, 6))
bars = plt.bar(kappa_labels, R_mem_drops_mV, color=colours_k, alpha=0.6)
for bar, val in zip(bars, R_mem_drops_mV):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{val:.1f}', ha='center', fontsize=9)
plt.xlabel("Electrolyte Conductivity (S/m)", fontsize=12)
plt.ylabel("Ohmic Membrane Drop (mV)", fontsize=12)
#plt.title("Membrane Ohmic Loss vs. Electrolyte Conductivity", fontsize=12)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

#2. Sensitivity Analysis: Varying Kinetic Resistance (R_k)
"""
Rk_vals = [0.5e-4, 1e-4, 2e-4, 5e-4, 1e-3]
Rk_labels = [f"{Rk*1e4:.1f}e-4" for Rk in Rk_vals]
colours_rk = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for Rk, label, colour in zip(Rk_vals, Rk_labels, colours_rk):
    Rk_ohm = Rk/A_cell
    s, V_total, V_ocv, *_ = simulate_AIRFB(R_k=Rk_ohm)
    R_t_hours = s.t / 3600
    axes[0].plot(R_t_hours, V_total, lw=1.8, label=f'R_k={label}', color=colour)
    axes[1].plot(R_t_hours, (V_ocv - V_total), lw=1.8, label=f'R_k={label}', color=colour)
    axes[2].plot(R_t_hours, s.y[:, 0], lw=1.8, label=f'R_k={label}', color=colour) 

axes[0].set_xlabel("Time (hours)")
axes[0].set_ylabel("Terminal Voltage (V)")
axes[0].set_title("Sensitivity Analysis: Varying Kinetic Resistance (R_k)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].set_xlabel("Time (hours)")
axes[1].set_ylabel("Overpotential (V)")
axes[1].set_title("Overpotential Evolution with Varying Kinetic Resistance")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""

#3. Sensitivity Analysis: Varying k3 Value (Comproportionation Rate Constant)

k3_vals = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4]
k3_labels = ["1e-8", "1e-7", "1e-6 - base value", "1e-5", "1e-4"]
colours_k3 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

def k3_ode(k3_local):
    def ode(t, y):
        (Fe2_n, Fe3_n, Fe0_n, H_n, K_n, Fe2_p, Fe3_p, H_p, K_p, p_H2) = [float(val) for val in y] #Float values for calculations

        Fe2_n = max(Fe2_n, 0)
        Fe3_n = max(Fe3_n, 0)
        Fe0_n = max(Fe0_n, 0)
        H_n = max(H_n, 0)
        K_n = max(K_n, 0)
        Fe2_p = max(Fe2_p, 0)
        Fe3_p = max(Fe3_p, 0)
        H_p = max(H_p, 0)
        K_p = max(K_p, 0)


        # Define simple charge/discharge cycle (1 hour each)
        cycle_time = 7200
        charging = (t % cycle_time) < 3600
        
        # Assume constant pH for demo (you can make this dynamic later) SENSITIVITY ANALYSIS!!!
        pH_neg = pH_calc(H_n, Fe3_n)  # Avoid log(0)
        
        r1 = r1_plate(charging, Fe3_n, pH_neg)

        r2 = fe3_lim(Fe3_n)
        
        r3 = k3_local * Fe0_n * Fe3_n # Use k3 rate directly for sensitivity analysis

        r4 = r4_recomb(p_H2)

        r_HER = r7(pH_neg) if charging else 0

        r_corrosion = r9(pH_neg) if not charging else 0

        trans = sep_trans(Fe2_n, Fe3_n, H_n, K_n, Fe2_p, Fe3_p, H_p, K_p, charging)
        
        mig_Fe2 = trans['Fe2_m']
        diff_Fe2 = trans['Fe2_d']
        mig_Fe3 = trans['Fe3_m']
        diff_Fe3 = trans['Fe3_d']
        mig_H = trans['H_m']
        diff_H = trans['H_d']
        mig_K = trans['K_m']
        diff_K = trans['K_d']
        
        dFe2_n = 3*r3 + mig_Fe2 + r2 - r1 + diff_Fe2 + r_corrosion
        dFe0_n = r1 - r3 - r_corrosion
        dFe3_n = diff_Fe3 - 2*r3 + mig_Fe3 - r2
        dH_n =  diff_Fe3 - 2*r_HER + mig_H - 2*r_corrosion #Diff_H over diff_Fe3 since diff_Fe3 corresponds directly to the Hydrogen evolution
        dK_n = mig_K + diff_K

        dCl_n = 2*dFe2_n + 3*dFe3_n + dK_n + dH_n # For electroneutrality check
        dCl_p = -dCl_n # For electroneutrality check

        dFe2_p = -diff_Fe2 - 2*r1 - 2*r_HER - mig_Fe2 - r2 + 2*r4
        dFe3_p = 2*r1 + 2*r_HER - diff_Fe3 - mig_Fe3 + r2 - 2*r4
        dH_p = 2*r4 - diff_H - mig_H
        dK_p = -dK_n
        
        # Recombination produces 2 H+ per H2 consumed

        #Hydrogen evolution pressure rate with recombination cell
        HER_gen = ((r_HER + r_corrosion) * V_neg * 1e3) 
        Recomb_gen = r4 * (V_pos * 1e3)

        dH2_gen = HER_gen - Recomb_gen # Net mol/s of H2 generated in the system

        dH2 = (dH2_gen * R * T) / (V_hs * 101325) # Convert mol/s to atm/s using ideal gas law
    

        return [
            dFe2_n,     # Equation [0]
            dFe3_n,     # Equation [1]
            dFe0_n,     # Equation [2]
            dH_n,       # Equation [3]
            dK_n,       # Equation [4]
            dFe2_p,     # Equation [5]
            dFe3_p,     # Equation [6]
            dH_p,       # Equation [7]
            dK_p,       # Equation [8]
            dH2         # Equation [9]
        ]
    return ode

k3_t_eval = np.linspace(0, 10*3600, 1000)
results_k3 = {}

for k3_val, k3_label in zip(k3_vals, k3_labels):
    s = solve_ivp(k3_ode(k3_val), (0, 10*3600), y0, t_eval=k3_t_eval, method='Radau', rtol=1e-6, atol=1e-9)
    results_k3[k3_val] = s


fig0, ax0 = plt.subplots(figsize=(14,5))
for k3_val, k3_label in zip(k3_vals, k3_labels):
    s = results_k3[k3_val]
    ax0.plot(s.t/3600, s.y[9], label=f'k3={k3_label}', color=colours_k3[k3_vals.index(k3_val)])
ax0.set_xlabel("Time (hours)", fontsize=14)
ax0.set_ylabel("Hydrogen Pressure (atm)", fontsize=14)
ax0.legend(
    loc="upper left",
    bbox_to_anchor=(1.05, 1),
    frameon=True,
)
plt.tight_layout()
plt.show()


fig1, ax1 = plt.subplots(figsize=(14, 5))
for k3_val, k3_label in zip(k3_vals, k3_labels):
    s = results_k3[k3_val]
    ax1.plot(s.t / 3600, s.y[2], label=f'Fe0_n (k3={k3_label})', color=colours_k3[k3_vals.index(k3_val)])
ax1.set_xlabel("Time (hours)")
ax1.set_ylabel("Fe0 Concentration (mol/L)")
ax1.legend(loc="upper left", bbox_to_anchor=(1.05, 1), frameon=True)
plt.tight_layout()
plt.show()


fig2, ax2 = plt.subplots(figsize=(14, 5))
for k3_val, k3_label in zip(k3_vals, k3_labels):
    s = results_k3[k3_val]
    ax2.plot(s.t / 3600, s.y[1], label=f'Fe3_n (k3={k3_label})', color=colours_k3[k3_vals.index(k3_val)])
ax2.set_xlabel("Time (hours)")
ax2.set_ylabel("Fe3+ Concentration (mol/L)")
ax2.legend(loc="upper left", bbox_to_anchor=(1.05, 1), frameon=True)
plt.tight_layout()
plt.show()

"""
fig, axes = plt.subplots(1, 3, figsize=(16,5))

for k3_val, k3_label in zip(k3_vals, k3_labels):
    s = solve_ivp(k3_ode(k3_val), (0, 10*3600), y0, t_eval=k3_t_eval, method='Radau', rtol=1e-6, atol=1e-9)
    results_k3[k3_val] = s
    axes[0].plot(s.t / 3600, s.y[9], label=f'k3={k3_label}', color=colours_k3[k3_vals.index(k3_val)])
    axes[1].plot(s.t / 3600, s.y[2], label=f'Fe0_n (k3={k3_label})', color=colours_k3[k3_vals.index(k3_val)])
    axes[2].plot(s.t / 3600, s.y[1], label=f'Fe3_n (k3={k3_label})', color=colours_k3[k3_vals.index(k3_val)])
    

axes[0].set_xlabel("Time (hours)")
axes[0].set_ylabel("Hydrogen Pressure (atm)")
#axes[0].set_title("Sensitivity Analysis: Comproportionation Rate (k3)")
axes[0].legend(
    loc="upper left",
    bbox_to_anchor=(1.05, 1),
    frameon=True
)

axes[1].set_xlabel("Time (hours)")
axes[1].set_ylabel("Fe0 Concentration (mol/L)")
#axes[1].set_title("Fe0 Concentration Evolution with Varying k3")
axes[1].legend(
    loc="upper left",
    bbox_to_anchor=(1.05, 1),
    frameon=True
)

axes[2].set_xlabel("Time (hours)")
axes[2].set_ylabel("Fe3+ Concentration (mol/L)")
#axes[2].set_title("Fe3+ Concentration Evolution with Varying k3")
axes[2].legend(
    loc="upper left",
    bbox_to_anchor=(1.05, 1),
    frameon=True
)

plt.tight_layout()
plt.show()
"""
# 4. Sensitivity Analysis: pH Effect on HER

def pH_simulate_AIRFB(pH_focus, alpha_val=alpha, R_k=R_kbase, t_hours=10): #TIME TIME TIME

    H_neg0 = max(10**(-pH_focus) - Fe3_neg0, 1e-10)

    pH_y0 = [
        Fe2_neg0,   # Fe2+ (neg) Equation [0]
        Fe3_neg0,   # Fe3+ (neg) Equation [1]
        Fe0_neg0,   # Fe0 (neg) Equation [2]
        H_neg0,     # H+ (neg) Equation [3]
        K_neg0,     # K+ (neg) Equation [4]
        Fe2_pos0,   # Fe2+ (pos) Equation [5]
        Fe3_pos0,   # Fe3+ (pos) Equation [6]
        H_pos0,     # H+ (pos) Equation [7]
        K_pos0,     # K+ (pos) Equation [8]
        pH2_0       # H2 pressure Equation [9]
    ]

    t_span = (0, t_hours*3600) 
    t_eval = np.linspace(0, t_hours*3600, 1000)
    sol = solve_ivp(lambda t, y: AIRFB_ODE(t, y, alpha_val=alpha_val, R_k=R_k), 
                    t_span, pH_y0, t_eval=t_eval, method='Radau', rtol=1e-6, atol=1e-9)
    return sol


#pH_range = [0.3, 0.38, 0.47, 0.53, 0.77, 1, 1.2, 1.5, 1.6, 2.0]
pH_range = [0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.0]
pH_colours = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]

pH_results = {}
for pH_vals in pH_range:
    s = pH_simulate_AIRFB(pH_vals)
    pH_results[pH_vals] = s
    print(f"pH={pH_vals:.1f} at highest pH2 = {max(s.y[9]):.3f} atm")

fig, ax = plt.subplots(figsize=(14, 5))

for pH_vals, colour in zip(pH_range, pH_colours):
    s = pH_results[pH_vals]
    plt.plot(s.t / 3600, s.y[9], label=f'pH={pH_vals}', color=colour)

cp, dp = shade_cycles(ax, t_hours)
plt.xlabel("Time (hours)", fontsize=14)
plt.ylabel("Hydrogen Pressure (atm)", fontsize=14)
handles, labels = ax.get_legend_handles_labels()
#plt.title("Sensitivity Analysis: Varying pH Effect on Hydrogen Pressure Evolution Reaction", fontsize=14)
plt.legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper right", bbox_to_anchor=(1.5, 1), frameon=True)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(20, 5))

for pH_vals, pH_col in zip(pH_range, pH_colours):
    s = pH_results[pH_vals]
    t_h = s.t / 3600

    pH_gradient = np.array([-np.log10(max(s.y[3,i] + s.y[1,i], 1e-10)) for i in range(len(s.t))]) # Calculate pH from H+ concentration and Fe3+ concentration to avoid log(0)
    axes[0].plot(t_h, s.y[9], label=f'pH={pH_vals}', color=pH_col)
    axes[1].plot(t_h, s.y[3], label=f'H+ (neg) pH={pH_vals}', color=pH_col)

cp, dp = shade_cycles(axes[0], t_hours)
axes[0].set_xlabel("Time (hours)", fontsize=14)
axes[0].set_ylabel("Hydrogen Pressure (atm)", fontsize=14)
#axes[0].set_title("Hydrogen Pressure Evolution with Varying pH", fontsize=12)
handles, labels = axes[0].get_legend_handles_labels()
axes[0].legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper right", bbox_to_anchor=(1.05, 1), frameon=True)    
axes[0].grid(True, alpha=0.3)

cp, dp = shade_cycles(axes[1], t_hours)
axes[1].set_xlabel("Time (hours)", fontsize=14)
axes[1].set_ylabel("H+ Concentration (mol/L)", fontsize=14)
#axes[1].set_title("H+ Concentration Evolution with Varying pH", fontsize=12)
handles, labels = axes[1].get_legend_handles_labels()
axes[1].legend(handles + [cp, dp], labels + ["Charging", "Discharging"], loc="upper right", bbox_to_anchor=(1.05, 1), frameon=True)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

for pH_vals, sol in sorted(pH_results.items(), key=lambda x: max(x[1].y[3]), reverse=True):
    peak = max(sol.y[3])
    print(f"{pH_vals:<10.2f} {peak:<25.6f}")


#Show bar graph for peak pH2 vs. pH values
peak_pH2_pH = [max(pH_results[pH].y[9]) for pH in pH_range]
plt.figure(figsize=(10, 6))
plt.bar([str(pH) for pH in pH_range], peak_pH2_pH, color=pH_colours, alpha=0.7)
plt.xlabel("pH Value", fontsize=12)
plt.ylabel("Peak Hydrogen Pressure (atm)", fontsize=12)
#plt.title("Peak Hydrogen Pressure vs. pH Value", fontsize=12)
plt.grid(True, alpha=0.3, axis='y')
for i, (pH, p) in enumerate(zip(pH_range, peak_pH2_pH)):
    plt.text(i, p + 0.003, f'{p:.3f}', ha='center', fontsize=9) 
plt.tight_layout()
plt.show()
