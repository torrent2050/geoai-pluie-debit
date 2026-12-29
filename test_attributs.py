"""Test 1998-2014 avec attributs statiques étendus, même protocole que lstm_camels_consolidation.py.

Configuration figée avant de voir ce test : taille cachée 128, 2000 itérations (retenue en validation).
Trois graines : 20261229, 1 et 2. Les scores de référence de même configuration et mêmes graines
sont dans resultats_consolidation.json (phase B). Aucun réglage n'est fait après avoir vu ce test.

Attributs : 4 attributs de base (surface, altitude, pente, forêt) plus 34 attributs CAMELS de climat,
sol, topographie et végétation (fichiers camels_clim/soil/topo/vege.txt). camels_hydro.txt est exclu
(indices calculés à partir du débit). Les moyennes servant à combler les valeurs manquantes et à
normaliser sont calculées sur les bassins d'entraînement seulement.

Usage : CAMELS_DIR=... python test_attributs.py
"""
import json
import platform
import sys

import numpy as np
import torch
import torch.nn as nn

import lstm_camels_consolidation as c
import experiences_correctifs as e

TAILLE, ITERATIONS = 128, 2000
GRAINES = [20261229, 1, 2]


def entrainer_attributs(tr, idx_fit, graine, rng):
    torch.manual_seed(graine)
    d_all = np.concatenate([b["d"][idx_fit] for b in tr])
    d_mu, d_sd = np.nanmean(d_all, axis=0), np.nanstd(d_all, axis=0)
    s_all = np.stack([b["stat"] for b in tr])
    s_mu, s_sd = s_all.mean(0), s_all.std(0)
    s_sd = np.where(s_sd == 0, 1.0, s_sd)
    qs = np.sqrt(np.concatenate([b["q"][idx_fit] for b in tr]))
    q_mu, q_sd = np.nanmean(qs), np.nanstd(qs)

    def entree(b):
        dyn = np.nan_to_num((b["d"] - d_mu) / d_sd, nan=0.0)
        stat = (b["stat"] - s_mu) / s_sd
        cib = (np.sqrt(b["q"]) - q_mu) / q_sd
        return dyn.astype(np.float32), stat.astype(np.float32), cib.astype(np.float32)

    donnees = [entree(b) for b in tr]
    modele = c.LSTMTaille(n_dyn=3, n_stat=s_all.shape[1], taille=TAILLE)
    opt = torch.optim.Adam(modele.parameters(), lr=c.LR)
    perte = nn.MSELoss()
    debut_fit, fin_fit = idx_fit[0], idx_fit[-1] + 1
    for _ in range(ITERATIONS):
        dyn_b, stat_b, cib_b = [], [], []
        while len(dyn_b) < c.BATCH:
            k = rng.integers(len(donnees))
            d, s, cib = donnees[k]
            debut = rng.integers(debut_fit, fin_fit - c.FENETRE)
            cible = cib[debut:debut + c.FENETRE]
            if np.isnan(cible).any():
                continue
            dyn_b.append(d[debut:debut + c.FENETRE])
            stat_b.append(s)
            cib_b.append(cible)
        opt.zero_grad()
        pred = modele(torch.tensor(np.stack(dyn_b)), torch.tensor(np.stack(stat_b)))
        loss = perte(pred, torch.tensor(np.stack(cib_b)))
        loss.backward()
        opt.step()
    modele.eval()
    return modele, entree, q_mu, q_sd


def main():
    jours = c.jours_etude()
    bassins = c.filtrer(c.base.charger_bassins(), jours)
    ext, _ = e.charger_attributs_etendus()
    for b in bassins:
        b["ext"] = np.array(ext[b["id"]], dtype=float)
    idx_fit = c.indices(jours, range(1980, 1998))
    idx_te = c.indices(jours, range(1998, 2015))
    sortie = {"environnement": {"python": sys.version.split()[0], "plateforme": platform.platform(),
                                "torch": torch.__version__, "numpy": np.__version__},
              "configuration": {"taille": TAILLE, "iterations": ITERATIONS}, "tests": []}
    for graine in GRAINES:
        tr, te, rng = c.separer(bassins, graine)
        ext_mu = np.nanmean(np.stack([b["ext"] for b in tr]), axis=0)
        for b in bassins:
            e_ = np.where(np.isnan(b["ext"]), ext_mu, b["ext"])
            b["stat_ext"] = np.concatenate([b["stat"], e_])
        for b in bassins:
            b["stat"], b["stat_base"] = b["stat_ext"], b["stat"]
        modele, entree, qm, qs = entrainer_attributs(tr, idx_fit, graine, rng)
        res = c.evaluer(modele, entree, qm, qs, tr, te, idx_te, jours, idx_fit)
        ligne = {"graine": graine, "n_attributs": int(tr[0]["stat"].shape[0]),
                 "n_entrainement": len(tr), "n_test": len(te),
                 "nse_median": c.mediane(res, "nse"), "kge_median": c.mediane(res, "kge"),
                 "nse_base_median": c.mediane(res, "nse_base"), "nse_negatifs": int(sum(r["nse"] < 0 for r in res)),
                 "par_bassin": res}
        sortie["tests"].append(ligne)
        print(f"attributs graine {graine} : NSE {ligne['nse_median']:.3f}, KGE {ligne['kge_median']:.3f}, "
              f"négatifs {ligne['nse_negatifs']}, n_test {ligne['n_test']}", flush=True)
        for b in bassins:
            b["stat"] = b["stat_base"]
    with open("resultats_test_attributs.json", "w", encoding="utf-8") as f:
        json.dump(sortie, f, indent=2, ensure_ascii=False)
    print("écrit : resultats_test_attributs.json", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
