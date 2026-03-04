import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# διάβασε το αποτέλεσμα του simulation
df = pd.read_csv("simulation_summary.csv")

# κράτα μόνο τις στήλες θέσεων
pos_cols = [c for c in df.columns if c.startswith("p_pos_")]

# φτιάξε πίνακα για heatmap
df = df.sort_values("avg_position")
heatmap_data = df.set_index("team")[pos_cols]

# άλλαξε τα ονόματα στηλών (1,2,3...)
heatmap_data.columns = [c.replace("p_pos_", "") for c in heatmap_data.columns]

# plot
plt.figure(figsize=(14,10))

# Αν θες να μη γράφει αριθμούς (πιο καθαρό):
sns.heatmap(
    heatmap_data,
    linewidths=0.5,
    cbar=True
)

plt.title("EuroLeague Final Position Probabilities (Monte Carlo)")
plt.xlabel("Final Position")
plt.ylabel("Team")
plt.tight_layout()
plt.show()