"""TP01 - dispersion des caractéristiques et contrôle visuel des essais immobiles.
Lancer depuis le dossier tp01-sensor-data :  python scripts/analyse_tp01.py
Entrées : results/features.csv, data/raw/. Sorties : figures/features_nuage.png, figures/anomalies_stationary.png
"""
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

d = pd.read_csv("results/features.csv"); d = d[d.valid]
F = ["rms_g", "crest_factor", "dominant_hz", "band_power_g2"]
for f in F:
    print(f"\n{f} (déciles 10 / 50 / 90 %)")
    print(d.groupby("condition")[f].quantile([.1, .5, .9]).unstack().to_string(float_format=lambda v: f"{v:.4g}"))

col = {"stationary": "tab:blue", "periodic": "tab:orange", "impact": "tab:green"}
mk = dict(zip(sorted(d.session_id.unique()), "os^Dv"))
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
for (c, s), g in d.groupby(["condition", "session_id"]):
    lab = c if s == "s01" else None
    axs[0].scatter(g.rms_g, g.crest_factor, c=col[c], marker=mk[s], s=18, alpha=.7, label=lab)
    axs[1].scatter(g.dominant_hz, g.band_power_g2, c=col[c], marker=mk[s], s=18, alpha=.7, label=lab)
axs[0].set_xscale("log"); axs[0].set_xlabel("rms_g (g)"); axs[0].set_ylabel("crest_factor")
axs[1].set_yscale("log"); axs[1].set_xlabel("dominant_hz (Hz)"); axs[1].set_ylabel("band_power_g2 (g²)")
for a in axs: a.legend(); a.grid(alpha=.3)
fig.suptitle("TP01 - 255 fenêtres (couleur = geste, forme = session s01..s05)")
plt.tight_layout(); plt.savefig("figures/features_nuage.png", dpi=110)

fig, axs = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
for a, s in zip(axs, ["s02", "s03"]):
    r = pd.read_csv(f"data/raw/{s}/{s}_stationary_t01.csv"); t = (r.t_us - r.t_us[0]) / 1e6
    a.plot(t, r.ax_g - r.ax_g.mean(), lw=.7, label="ax centré")
    a.plot(t, r.az_g - r.az_g.mean(), lw=.7, label="az centré")
    a.set_title(f"{s} stationary : perturbations pendant l'essai immobile"); a.set_ylabel("g"); a.legend(loc="upper right")
axs[1].set_xlabel("temps (s)"); plt.tight_layout(); plt.savefig("figures/anomalies_stationary.png", dpi=100)
print("\n-> figures/features_nuage.png, figures/anomalies_stationary.png")
