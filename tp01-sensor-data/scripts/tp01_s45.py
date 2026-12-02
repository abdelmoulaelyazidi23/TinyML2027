"""TP01 sections 4 et 5 : fenêtres, Hann, PSD et 4 caractéristiques recalculées à la main.
Lancer depuis la racine du dépôt du cours (~/TinyML2027) :  uv run python tp01_s45.py [dossier_raw]
Compare chaque valeur au module officiel tinyml2027.features. Sortie : results/tp01/sections4_5.png
"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
N, HOP = 256, 128
S = 8 * HOP   # fenetre du milieu (geste bien etabli)
print("=== SECTION 4 : fenetres ===")
d = pd.read_csv(f"{R}/s01/s01_periodic_t01.csv")
starts = list(range(0, len(d) - N + 1, HOP))
print(f"{len(d)} mesures -> {len(starts)} fenetres de {N} (pas {HOP})")
for s in starts[:3]:
    w = d.iloc[s:s+N]; t = w.t_us.to_numpy(); dt = np.diff(t)
    fs = (N-1) / ((t[-1]-t[0]) * 1e-6)
    ok = (np.diff(w.seq)==1).all() and (dt>0).all() and (dt <= 1.5*np.median(dt)).all()
    print(f"  fenetre {s:4d}-{s+N-1:4d} : duree {(t[-1]-t[0])/1e6:.2f} s, fs_win {fs:.2f} Hz, "
          f"dt max/median {dt.max()/np.median(dt):.2f} (<1.5 ?) -> {'VALIDE' if ok else 'INVALIDE'}")
print(f"  Nyquist = fs/2 = {fs/2:.1f} Hz ; resolution FFT = fs/N = {fs/N:.3f} Hz")

print("\n=== SECTION 5 : 4 features a la main (fenetre du milieu, axe x) ===")
from tinyml2027.features import compute
fig, axs = plt.subplots(3, 2, figsize=(12, 9))
for i, c in enumerate(["stationary", "periodic", "impact"]):
    w = pd.read_csv(f"{R}/s01/s01_{c}_t01.csv").iloc[S:S+N]
    t = w.t_us.to_numpy(); x = w.ax_g.to_numpy(float); fs = (N-1)/((t[-1]-t[0])*1e-6)
    cc = x - x.mean()                                   # signal centre
    rms = np.sqrt(np.mean(cc**2)); crest = np.abs(cc).max() / rms
    h = 0.5 - 0.5*np.cos(2*np.pi*np.arange(N)/N)        # fenetre de Hann
    X = np.fft.rfft(cc*h); a = np.full(len(X), 2.0); a[0] = a[-1] = 1
    P = a*np.abs(X)**2 / (fs*np.sum(h**2)); f = np.arange(len(X))*fs/N   # PSD g2/Hz
    b = (f >= 0.5) & (f <= 10); dom = f[b][np.argmax(P[b])]; bp = P[b].sum()*fs/N
    ref = compute(x, fs)
    print(f"{c:10s} rms={rms:.5f} crest={crest:.3f} dom={dom:.3f} Hz bp={bp:.3e}  | "
          f"module: {ref.rms_g:.5f} {ref.crest_factor:.3f} {ref.dominant_hz:.3f} {ref.band_power_g2:.3e}")
    ts = (t-t[0])/1e6
    axs[i,0].plot(ts, cc, lw=.8, label="x centre"); axs[i,0].plot(ts, cc*h, lw=.8, label="x centre * Hann")
    axs[i,0].set_title(f"{c} : fenetre du milieu ({N} mesures)"); axs[i,0].set_ylabel("g"); axs[i,0].legend(fontsize=8)
    axs[i,1].semilogy(f[1:], P[1:], lw=.8); axs[i,1].axvspan(0.5, 10, color="grey", alpha=.2)
    axs[i,1].plot(dom, P[f==dom], "ro"); axs[i,1].set_title(f"PSD {c}, pic {dom:.2f} Hz"); axs[i,1].set_ylabel("g²/Hz")
axs[2,0].set_xlabel("temps (s)"); axs[2,1].set_xlabel("frequence (Hz)")
plt.tight_layout(); out = "results/tp01/sections4_5.png"; plt.savefig(out, dpi=110); print("->", out)
