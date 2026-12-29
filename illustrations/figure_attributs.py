import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/home/user/geoai-pluie-debit/"
e = json.load(open(R + "experiences.json", encoding="utf-8"))
c = json.load(open(R + "resultats_consolidation.json", encoding="utf-8"))
a = json.load(open(R + "resultats_test_attributs.json", encoding="utf-8"))
# validation : référence = entrées sans graine (graine 20261229) + graines 1 et 2 ; attributs = trois graines
val_ref = [0.594, 0.578, 0.599]
val_att = [0.697, 0.702, 0.681]
assert abs(val_ref[0] - [r for r in e if r["essai"] == "reference" and "graine" not in r][0]["nse_val_median"]) < 1e-3
for r in e:
    if r["essai"] == "reference" and r.get("graine") in (1, 2):
        assert abs(r["nse_val_median"] - val_ref[r["graine"]]) < 1e-3
    if r["essai"] == "attributs":
        assert abs(r["nse_val_median"] - val_att[[20261229, 1, 2].index(r["graine"])]) < 1e-3
ret = [t for t in c["tests"] if t["etiquette"] == "retenue"]
test_ref = [t["nse_median"] for t in ret]
test_att = [t["nse_median"] for t in a["tests"]]
assert [round(x, 3) for x in test_ref] == [0.557, 0.587, 0.602]
assert [round(x, 3) for x in test_att] == [0.567, 0.626, 0.586]
print("val ref", np.mean(val_ref).round(3), "val att", np.mean(val_att).round(3))
print("test ref", np.mean(test_ref).round(3), "test att", np.mean(test_att).round(3))

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, axes = plt.subplots(2, 1, figsize=(10.8, 13.5), dpi=100, gridspec_kw={"height_ratios": [1, 1]})
fig.subplots_adjust(top=0.865, bottom=0.215, hspace=0.62, left=0.12, right=0.95)
fig.suptitle("Les attributs de bassin gagnent en validation,\nmais presque rien sur des bassins jamais vus", fontsize=24, fontweight="bold", y=0.975, color="#1f2d3a")
couleur = {"ref": "#8a9bb0", "att": "#1f6fb4"}
def panneau(ax, ref, att, titre, sous):
    pos = [0, 1]
    for x, vals, cl, lab in ((0, ref, couleur["ref"], "4 attributs"), (1, att, couleur["att"], "38 attributs (4 + 34 CAMELS)")):
        m = np.mean(vals)
        ax.plot([x - 0.22, x + 0.22], [m, m], color=cl, lw=4, zorder=2)
        rng = np.random.default_rng(0)
        for v, g in zip(vals, ["graine 1", "graine 2", "graine 3"]):
            ax.scatter(x + np.linspace(-0.08, 0.08, 3)[["graine 1", "graine 2", "graine 3"].index(g)], v, s=260, color=cl, edgecolor="white", lw=2, zorder=3)
        ax.text(x, max(vals) + 0.018, f"moyenne {m:.3f}".replace(".", ","), ha="center", fontsize=17, color="#1f2d3a", fontweight="bold")
    ax.set_xticks(pos)
    ax.set_xticklabels(["4 attributs de base", "38 attributs (4 + 34 CAMELS)"], fontsize=17)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0.5, 0.80)
    ax.set_ylabel("NSE médian (1 = parfait)", fontsize=16)
    ax.tick_params(axis="y", labelsize=15)
    ax.grid(axis="y", color="#e3e8ee", lw=1, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(titre, fontsize=19, loc="left", color="#1f2d3a", fontweight="bold", pad=14)
    ax.text(0, -0.2, sous, transform=ax.transAxes, fontsize=14, color="#4a5868", va="top")
panneau(axes[0], val_ref, val_att,
        "A. Validation : bassins d'entraînement, 1994-1997",
        "Trois graines par méthode. Écart moyen : +0,10.\nLes bassins sont déjà vus pendant l'entraînement.")
panneau(axes[1], test_ref, test_att,
        "B. Test : 114 bassins jamais vus, 1998-2014",
        "Trois graines par méthode. Écart moyen : +0,011,\ndans la variation entre graines. Non robuste.")
fig.text(0.06, 0.018,
         "Source : CAMELS v1.2 (Newman et al., 2015 ; Addor et al., 2017). 571 bassins retenus sur 671.\n"
         "Attributs de base : surface, altitude, pente, forêt. Ajout de 34 attributs CAMELS\n"
         "de climat, sol, topographie et végétation.\n"
         "Modèle : LSTM régional, un seul réseau pour tous les bassins. Séparation par bassins et par années,\n"
         "pas une validation spatiale. Code et chiffres : github.com/torrent2050/geoai-pluie-debit",
         fontsize=13, color="#4a5868", va="bottom")
fig.savefig("/mnt/project-files/geoai-pluie-debit/illustrations/attributs_nse.png", dpi=100)
print("ok")
