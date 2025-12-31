import numpy as np
import matplotlib.pyplot as plt

# Empirical data
P_vgg = np.array([117434, 467818, 1051162], dtype=float)
A_vgg = np.array([0.9896, 0.9907, 0.9913], dtype=float)

P_mob = np.array([408938, 1368234, 2236682], dtype=float)
A_mob = np.array([0.9676, 0.9742, 0.9737], dtype=float)

# Fitted functions
def A_vgg_fit(r):
    return 1 - 0.0269 * r**(-0.0813)

def A_mob_fit(r):
    return 1 - 0.195 * r**(-0.140)

# Plot range
r = np.logspace(5, 7, 400)

plt.figure(figsize=(7, 5))
plt.plot(r, A_vgg_fit(r), label="SmallVGG fit", linewidth=2)
plt.plot(r, A_mob_fit(r), label="MobileNetV2 fit", linewidth=2)

plt.scatter(P_vgg, A_vgg, marker="o", label="SmallVGG data", zorder=5)
plt.scatter(P_mob, A_mob, marker="s", label="MobileNetV2 data", zorder=5)

plt.xscale("log")
plt.xlabel("Number of Parameters $P$")
plt.ylabel("Accuracy $A$")
plt.title("Accuracy–Resource Trade-offs (CPU)")
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.legend()

plt.tight_layout()
plt.savefig("report/figures/accuracy_resource_plot.pdf")
plt.show()

print("Saved: report/figures/accuracy_resource_plot.pdf")
