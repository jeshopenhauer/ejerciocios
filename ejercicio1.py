import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp

# Parámetros del problema
L = 100  # mm
A = 1    # mm^2
E = 210e3  # MPa (210 GPa)
nu = 0.3
b = 100  # N/mm (carga distribuida)
F_x = 100  # N (fuerza puntual en x=L)

# Solución analítica
def u_analitica(x):
    """
    Solución analítica: u(x) = [(F + bAL)x - (bA/2)x^2] / (EA)
    """
    return ((F_x + b*A*L)*x - (b*A/2)*x**2) / (E*A)

# Derivada de la solución analítica (para verificar condiciones de contorno)
def du_analitica(x):
    """
    du/dx = [F + bA(L-x)] / (EA)
    """
    return (F_x + b*A*(L - x)) / (E*A)

# Sistema de EDOs de primer orden para solve_bvp
# Convertimos: d²u/dx² = -b/E
# En sistema: y[0] = u, y[1] = du/dx
# dy[0]/dx = y[1]
# dy[1]/dx = -b/E

def ode_system(x, y):
    """
    Sistema de ecuaciones diferenciales de primer orden
    y[0] = u
    y[1] = du/dx
    """
    return np.vstack((y[1], -b/E * np.ones_like(x)))

def boundary_conditions(ya, yb):
    """
    Condiciones de contorno:
    - Esencial en x=0: u(0) = 0
    - Natural en x=L: EA * du/dx|_{x=L} = F
    """
    return np.array([ya[0],  # u(0) = 0
                     E*A*yb[1] - F_x])  # EA * du/dx(L) = F

# Malla para la solución numérica
x_num = np.linspace(0, L, 50)

# Estimación inicial para solve_bvp
y_initial = np.zeros((2, x_num.size))
y_initial[0] = np.linspace(0, 0.01, x_num.size)  # Estimación inicial de u
y_initial[1] = np.ones(x_num.size) * 0.0001  # Estimación inicial de du/dx

# Resolver el problema de valores en la frontera
sol = solve_bvp(ode_system, boundary_conditions, x_num, y_initial)

# Malla fina para plotear
x_plot = np.linspace(0, L, 200)
u_num = sol.sol(x_plot)[0]  # Solución numérica interpolada
u_anal = u_analitica(x_plot)  # Solución analítica

# Calcular el error relativo (evitar división por cero)
error_absoluto = np.abs(u_num - u_anal)
# Solo calcular error relativo donde u_anal es significativo
mask = np.abs(u_anal) > 1e-10
error_relativo = np.zeros_like(u_anal)
error_relativo[mask] = (error_absoluto[mask] / np.abs(u_anal[mask])) * 100
error_max = np.max(error_relativo)

# Crear figura con subplots
fig, axes = plt.subplots(2, 1, figsize=(10, 10))

# Subplot 1: Comparación de soluciones
axes[0].plot(x_plot, u_anal, 'b-', linewidth=2, label='Solución Analítica')
axes[0].plot(x_plot, u_num, 'r--', linewidth=2, label='Solución Numérica (solve_bvp)')
axes[0].set_xlabel('Posición x (mm)', fontsize=12)
axes[0].set_ylabel('Desplazamiento u(x) (mm)', fontsize=12)
axes[0].set_title('Comparación: Solución Analítica vs Numérica', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3)
axes[0].legend(fontsize=11)

# Subplot 2: Error absoluto
axes[1].plot(x_plot, error_absoluto, 'g-', linewidth=2)
axes[1].set_xlabel('Posición x (mm)', fontsize=12)
axes[1].set_ylabel('Error Absoluto (mm)', fontsize=12)
axes[1].set_title(f'Error Absoluto (máx: {np.max(error_absoluto):.2e} mm)', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3)
if np.max(error_absoluto) > 0:
    axes[1].set_yscale('log')

plt.tight_layout()

# Verificar condiciones de contorno
print("=" * 60)
print("VERIFICACIÓN DE LA SOLUCIÓN")
print("=" * 60)
print(f"\nParámetros del problema:")
print(f"  L = {L} mm")
print(f"  A = {A} mm²")
print(f"  E = {E} MPa")
print(f"  b = {b} N/mm")
print(f"  F = {F_x} N")

print(f"\n--- Solución Analítica ---")
print(f"u(0) = {u_analitica(0):.6e} mm (debe ser 0)")
print(f"u(L) = {u_analitica(L):.6e} mm")
print(f"EA·du/dx|_(x=L) = {E*A*du_analitica(L):.6f} N (debe ser {F_x} N)")

print(f"\n--- Solución Numérica ---")
u_num_0 = sol.sol(0)[0]
u_num_L = sol.sol(L)[0]
du_num_L = sol.sol(L)[1]
print(f"u(0) = {u_num_0:.6e} mm (debe ser 0)")
print(f"u(L) = {u_num_L:.6e} mm")
print(f"EA·du/dx|_(x=L) = {E*A*du_num_L:.6f} N (debe ser {F_x} N)")

print(f"\n--- Comparación ---")
print(f"Diferencia en u(L): {np.abs(u_analitica(L) - u_num_L):.6e} mm")
print(f"Error absoluto máximo: {np.max(error_absoluto):.6e} mm")
print(f"Error relativo máximo: {error_max:.6e} %")

if error_max < 1e-3:
    print(f"\n✓ ¡La solución analítica es CORRECTA! (error < 0.001%)")
else:
    print(f"\n⚠ Puede haber un error en la solución analítica (error > 0.001%)")

print("=" * 60)

plt.show()
