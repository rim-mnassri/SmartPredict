import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

catalogue = pd.read_csv(r"C:\SmartPredict\resultats\ecart_type_voie1.csv", dtype={"gravite": str})

catalogue["condition"] = catalogue["etat"] + " " + catalogue["gravite"]
catalogue["condition"] = catalogue["condition"].replace("Normal aucune", "Normal")
catalogue["charge"] = catalogue["charge_Nm"].astype(str) + " Nm"

tri = catalogue.sort_values(["etat", "gravite", "charge_Nm"])
ordre = list(tri["condition"].unique())

plt.figure(figsize=(12, 6))
sns.barplot(data=catalogue, x="condition", y="ecart_type_voie1", hue="charge", order=ordre)
plt.xticks(rotation=60, ha="right")
plt.xlabel("Condition (état et gravité)")
plt.ylabel("Écart-type de la voie 1 (g)")
plt.title("Écart-type de la voie 1 selon l'état du moteur et la charge")
plt.tight_layout()
plt.savefig(r"C:\SmartPredict\graphiques\ecart_type_barres.png")
plt.show()