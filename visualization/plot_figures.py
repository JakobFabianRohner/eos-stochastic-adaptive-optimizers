"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# --- 1. Setup the Grid ---
# Define the x and y coordinates for the grid
x = np.linspace(-10, 10, 200)
y = np.linspace(-10, 10, 200)

# Create a meshgrid for 3D plotting
X, Y = np.meshgrid(x, y)

# --- 2. Define the Surface Function ---
# This function creates a flat plane with a basin in the middle.

# Parameters for the basin
basin_radius = 6.0  # The radius of the circular basin
steepness = 0.1   # Controls how deep/steep the basin is

# Calculate the distance of each point from the center (0,0)
R_dist = np.sqrt(X**2 + Y**2)

# Initialize Z with zeros (the flat part of the surface)
Z = np.zeros_like(X)

# Create a boolean mask for points inside the basin
is_inside_basin = R_dist < basin_radius

# For points inside the basin, calculate a parabolic dip
# The formula z = a*(r^2 - R^2) ensures z=0 at the rim of the basin.
Z[is_inside_basin] = steepness * (R_dist[is_inside_basin]**2 - basin_radius**2)


# --- 3. Create the 3D Plot ---
# Create a figure and a 3D axes object
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot the surface as a wireframe to match the image style
ax.plot_wireframe(X, Y, Z, color='black', linewidth=0.8)

# --- 4. Styling to Match the Original Image ---
# Set the viewing angle (elevation and azimuth)
ax.view_init(elev=30, azim=-125)

# Set the Z-axis limits to create the "box" effect below the surface
# The minimum value of Z is at the center of the basin
z_min = steepness * (0**2 - basin_radius**2)
ax.set_zlim(z_min * 1.5, 5) # Extend the lower limit for a deeper box

# Hide the grid, axis labels, and ticks for a clean look
ax.grid(False)
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])

# Make the background panes transparent
ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))

# Show the plot
plt.show()
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as mpatches
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D

# --- 1. Custom Handler to draw an Arrow in the Legend ---
class HandlerArrow(HandlerPatch):
    def create_artists(self, legend, orig_handle,
                       xdescent, ydescent, width, height, fontsize, trans):
        # Create a tiny arrow centered in the legend box
        # width and height are the dimensions of the legend handle area
        p = mpatches.FancyArrow(0, height/2, width, 0,
                                 width=height/3, head_width=height,
                                 head_length=width*0.4,
                                 length_includes_head=True,
                                 transform=trans)
        self.update_prop(p, orig_handle, legend)
        return [p]

# --- 2. Define the Valley Geometry ---
a, b = 0.15, 1.5
def loss_function(x, y): return 0.5 * (a * x**2 + b * y**2)

x = np.linspace(-2, 2, 100)
y = np.linspace(-1.5, 1.5, 100)
X, Y = np.meshgrid(x, y)
Z = loss_function(X, Y)

# --- 3. Simulate Iterates & Central Flow ---
x_constrained = np.linspace(-2, 2, 100)
y_constrained = np.zeros_like(x_constrained)
z_constrained = loss_function(x_constrained, y_constrained)

num_iterates = 12
x_iterates = np.linspace(-1.5, 1.5, num_iterates)
y_iterates = np.zeros(num_iterates)
for i in range(num_iterates):
    # Oscillating decay
    y_iterates[i] = 1.2 * ((-1)**i) * (1 - (0.04 * i))
z_iterates = loss_function(x_iterates, y_iterates)

# --- 4. Generate the 3D Plot ---
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Surface with green fill and black grid
surf = ax.plot_surface(X, Y, Z, color='lightgreen', alpha=0.4,
                       edgecolor='black', linewidth=0.2,
                       rcount=20, ccount=20, antialiased=True)

# Projected Dynamics (Black dashed line)
line_proj, = ax.plot(x_constrained, y_constrained, z_constrained,
                    color='black', linestyle='--', linewidth=3)

# Gradient Descent steps (Blue line)
line_gd, = ax.plot(x_iterates, y_iterates, z_iterates,
                  color='#1f77b4', linewidth=1.5, alpha=0.7)
ax.scatter(x_iterates, y_iterates, z_iterates,
           color='#1f77b4', s=40, edgecolor='black', alpha=1, zorder=12)

# --- 5. Add the Directional Arrows & Projection Line ---
idx = 2 # Third point for demonstration
start_x, start_y, start_z = x_iterates[idx], y_iterates[idx], z_iterates[idx]

# Vertical Projection Line (Gray dotted)
floor_z = loss_function(start_x, 0)
ax.plot([start_x, start_x], [start_y, 0], [start_z, floor_z],
        color='gray', linestyle=':', linewidth=2, zorder=15)

# Inward direction u (Red)
u_val = -0.6 if y_iterates[idx] > 0 else 0.6
ax.quiver(start_x, start_y, start_z, 0, u_val, 0,
          color='red', linewidth=3, arrow_length_ratio=0.3)

# Orthogonal direction u_perp (Purple)
ax.quiver(start_x, start_y, start_z, 0.6, 0, 0,
          color='purple', linewidth=3, arrow_length_ratio=0.3)

# --- 6. Aesthetics & Custom Legend ---
ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
ax.grid(False)

# Labels (Keep numbers, remove titles)
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_zlabel("Loss", labelpad=10, fontsize=12)

# Set view angle
ax.view_init(elev=30, azim=-60)

# Create Proxy artists using Line2D with an arrow marker (">")
# This is much more stable than FancyArrow for legends
p_u = Line2D([0], [0], color='red', marker='>', markersize=8,
             linestyle='-', linewidth=2, label=r'Direction of $u$')

p_up = Line2D([0], [0], color='purple', marker='>', markersize=8,
              linestyle='-', linewidth=2, label=r'Direction of $u^{\perp}$')

# The updated legend call (No custom handler class needed anymore!)
ax.legend([line_gd, line_proj, p_u, p_up],
          ['Gradient Descent Iterates', 'Projected Dynamics',
           r'Direction of $u$', r'Direction of $u^{\perp}$'],
          fontsize=10, loc='upper left', frameon=True)

plt.tight_layout()
plt.show()