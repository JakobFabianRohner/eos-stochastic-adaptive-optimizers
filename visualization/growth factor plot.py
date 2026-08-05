import numpy as np
import matplotlib.pyplot as plt

# Define the domain for R (strictly positive, avoiding 0)
R = np.linspace(0.8, 1.0, 500)

# Calculate f(R) = R + 0.9/R
f_R = R + 0.9 / R

# Create the plot
plt.figure(figsize=(8, 6))
plt.plot(R, f_R, label=r'$f(R) = R + \frac{0.9}{R}$', color='blue', linewidth=2)

# Add a horizontal line for the stability boundary (1 + \beta_1 = 1.9)
plt.axhline(y=1.9, color='red', linestyle='--', label=r'Stability Threshold ($1 + \beta_1 = 1.9$)')

# Highlight the mathematical minimum
R_min = np.sqrt(0.9)
f_min = R_min + 0.9 / R_min
plt.plot(R_min, f_min, 'ko', label=f'Minimum (R ≈ {R_min:.3f})')

# Add labels, title, and grid
plt.title(r'Convexity of the Growth Factor Equation ($f(R) = R + \frac{\beta_1}{R}$)', fontsize=14)
plt.xlabel('R (Expected Multiplicative Growth Factor)', fontsize=12)
plt.ylabel('f(R)', fontsize=12)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(fontsize=11)

# Ensure layout is tight and save the figure
plt.tight_layout()
plt.show()
#plt.savefig('convex_growth_plot.png', dpi=300)