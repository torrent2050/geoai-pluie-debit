"""Consolidation du test CAMELS : réglage sur validation temporelle, puis plusieurs graines.

Protocole :
  - Réglage (phase A) : entraînement sur les bassins d'entraînement, 1980-1993.
    Validation sur les MÊMES bassins d'entraînement, 1994-1997 (validation temporelle).
    Aucun bassin retenu et aucune année de test (1998-2014) ne sont utilisés pour choisir la configuration.
  - Grille : taille cachée {64, 128} x itérations {800, 2000}. Choix par NSE médian sur la validation.
  - Test (phase B) : configuration retenue, réentraînée sur 1980-1997, évaluée sur 1998-2014
    sur les bassins retenus. Trois graines (le découpage des bassins dépend de la graine).
  - Contrôle de reproduction : configuration d'origine (64, 800), graine 20261229, même que lstm_camels.py.
  - Baseline : climatologie des bassins d'entraînement, calculée sur la même fenêtre d'entraînement.

Les données et la normalisation ne sont calculées qu'à partir des bassins et années d'entraînement.
"""
import datetime as dt
import json
import os
import platform
import sys

import numpy as np
import torch
import torch.nn as nn

import lstm_camels as base

CAMELS_DIR = base.CAMELS_DIR
GRILLE = [(64, 800), (64, 2000), (128, 800), (128, 2000)]
GRAINES_TEST = [20261229, 1, 2]
FENETRE = 365
BATCH = 64
LR = 3e-3
FRAC_RETENUS = 0.2


def jours_etude():
    jours = []
    d = dt.date(1980, 1, 1)
    while d <= dt.date(2014, 12, 31):
        jours.append(d)
        d += dt.timedelta(days=1)
    return jours


def filtrer(bassins, jours):
    gardes = []
    for b in bassins:
        n = min(len(jours), len(b["debit"]))
        q = np.full(len(jours), np.nan)
        q[:n] = b["debit"][:n]
        d = np.full((len(jours), 3), np.nan)
        m = min(len(jours), len(b["dyn"]))
        d[:m] = b["dyn"][:m]
        manque = np.mean(np.isnan(q)) + np.mean(np.isnan(d).any(axis=1))
        if manque <= 0.05:
            b["q"], b["d"] = q, d
            gardes.append(b)
    return gardes


def separer(bassins, graine):
    """Même tirage que lstm_camels.py : un seul générateur, utilisé ensuite pour les lots."""
    rng = np.random.default_rng(graine)
    ids = rng.permutation(len(bassins))
    n_tr = int(round(len(bassins) * (1 - FRAC_RETENUS)))
    return [bassins[i] for i in ids[:n_tr]], [bassins[i] for i in ids[n_tr:]], rng


class LSTMTaille(nn.Module):
    """Même architecture que lstm_camels.LSTMRegional, avec une taille cachée au choix."""

    def __init__(self, n_dyn, n_stat, taille):
        super().__init__()
        self.lstm = nn.LSTM(n_dyn + n_stat, taille, batch_first=True)
        self.tete = nn.Linear(taille, 1)

    def forward(self, dyn, stat):
        x = torch.cat([dyn, stat.unsqueeze(1).expand(-1, dyn.shape[1], -1)], dim=2)
        h, _ = self.lstm(x)
        return self.tete(h).squeeze(-1)


def indices(jours, annees):
    return np.array([i for i, d in enumerate(jours) if d.year in annees])


def entrainer(tr, idx_fit, taille, iters, graine, rng):
    torch.manual_seed(graine)
    d_all = np.concatenate([b["d"][idx_fit] for b in tr])
    d_mu, d_sd = np.nanmean(d_all, axis=0), np.nanstd(d_all, axis=0)
    s_all = np.stack([b["stat"] for b in tr])
    s_mu, s_sd = s_all.mean(0), s_all.std(0)
    qs = np.sqrt(np.concatenate([b["q"][idx_fit] for b in tr]))
    q_mu, q_sd = np.nanmean(qs), np.nanstd(qs)

    def entree(b):
        dyn = np.nan_to_num((b["d"] - d_mu) / d_sd, nan=0.0)
        stat = (b["stat"] - s_mu) / s_sd
        cib = (np.sqrt(b["q"]) - q_mu) / q_sd
        return dyn.astype(np.float32), stat.astype(np.float32), cib.astype(np.float32)

    donnees = [entree(b) for b in tr]
    modele = LSTMTaille(n_dyn=3, n_stat=4, taille=taille)
    opt = torch.optim.Adam(modele.parameters(), lr=LR)
    perte = nn.MSELoss()
    debut_fit, fin_fit = idx_fit[0], idx_fit[-1] + 1
    for _ in range(iters):
        dyn_b, stat_b, cib_b = [], [], []
        while len(dyn_b) < BATCH:
            k = rng.integers(len(donnees))
            d, s, c = donnees[k]
            debut = rng.integers(debut_fit, fin_fit - FENETRE)
            cible = c[debut:debut + FENETRE]
            if np.isnan(cible).any():
                continue
            dyn_b.append(d[debut:debut + FENETRE])
            stat_b.append(s)
            cib_b.append(cible)
        opt.zero_grad()
        pred = modele(torch.tensor(np.stack(dyn_b)), torch.tensor(np.stack(stat_b)))
        loss = perte(pred, torch.tensor(np.stack(cib_b)))
        loss.backward()
        opt.step()
    modele.eval()
    return modele, entree, q_mu, q_sd


def evaluer(modele, entree, q_mu, q_sd, tr, cibles, idx_eval, jours, idx_fit):
    doy = np.array([min(jours[i].timetuple().tm_yday - 1, 364) for i in range(len(jours))])
    clim = np.zeros(365)
    stack_q = np.stack([b["q"] for b in tr])
    for j in range(365):
        sel = idx_fit[doy[idx_fit] == j]
        clim[j] = np.nanmean(stack_q[:, sel])
    res = []
    for b in cibles:
        dyn, stat, _ = entree(b)
        with torch.no_grad():
            pred = modele(torch.tensor(dyn).unsqueeze(0), torch.tensor(stat).unsqueeze(0))[0].numpy()
        sim = np.clip(pred * q_sd + q_mu, 0, None) ** 2
        obs = b["q"][idx_eval]
        ok = ~np.isnan(obs)
        o = obs[ok]
        s = sim[idx_eval][ok]
        base_s = clim[doy[idx_eval]][ok]
        res.append({"bassin": b["id"],
                    "nse": float(base.nse(o, s)), "kge": float(base.kge(o, s)),
                    "nse_base": float(base.nse(o, base_s)), "kge_base": float(base.kge(o, base_s))})
    return res


def mediane(res, cle):
    return float(np.median([r[cle] for r in res]))


def main():
    jours = jours_etude()
    bassins = filtrer(base.charger_bassins(), jours)
    print(f"bassins retenus après exclusion : {len(bassins)}", flush=True)
    sortie = {"environnement": {"python": sys.version.split()[0], "plateforme": platform.platform(),
                                "torch": torch.__version__, "numpy": np.__version__}}

    # Phase A : réglage, validation temporelle 1994-1997 sur les bassins d'entraînement (graine 20261229)
    idx_a = indices(jours, range(1980, 1994))
    idx_val = indices(jours, range(1994, 1998))
    grille = []
    for taille, iters in GRILLE:
        tr, _, rng = separer(bassins, 20261229)
        modele, entree, qm, qs = entrainer(tr, idx_a, taille, iters, 20261229, rng)
        res = evaluer(modele, entree, qm, qs, tr, tr, idx_val, jours, idx_a)
        score = mediane(res, "nse")
        grille.append({"taille": taille, "iterations": iters, "nse_val_median": score,
                       "kge_val_median": mediane(res, "kge"),
                       "nse_base_val_median": mediane(res, "nse_base")})
        print(f"grille {taille}/{iters} : NSE validation médian {score:.3f}", flush=True)
    sortie["grille_validation"] = grille
    meilleur = max(grille, key=lambda g: g["nse_val_median"])
    sortie["configuration_retenue"] = meilleur
    print("configuration retenue :", meilleur, flush=True)

    # Phase B : test, 1998-2014, bassins retenus
    idx_fit = indices(jours, range(1980, 1998))
    idx_te = indices(jours, range(1998, 2015))
    tests = []
    for graine, taille, iters, etiquette in (
            [(20261229, 64, 800, "controle_reproduction")] +
            [(g, meilleur["taille"], meilleur["iterations"], "retenue") for g in GRAINES_TEST]):
        tr, te, rng = separer(bassins, graine)
        modele, entree, qm, qs = entrainer(tr, idx_fit, taille, iters, graine, rng)
        res = evaluer(modele, entree, qm, qs, tr, te, idx_te, jours, idx_fit)
        ligne = {"etiquette": etiquette, "graine": graine, "taille": taille, "iterations": iters,
                 "n_entrainement": len(tr), "n_test": len(te),
                 "nse_median": mediane(res, "nse"), "kge_median": mediane(res, "kge"),
                 "nse_base_median": mediane(res, "nse_base"), "kge_base_median": mediane(res, "kge_base"),
                 "nse_negatifs": int(sum(r["nse"] < 0 for r in res)), "par_bassin": res}
        tests.append(ligne)
        print(f"{etiquette} graine {graine} : NSE {ligne['nse_median']:.3f}, KGE {ligne['kge_median']:.3f}",
              flush=True)
    sortie["tests"] = tests
    with open("resultats_consolidation.json", "w", encoding="utf-8") as f:
        json.dump(sortie, f, indent=2, ensure_ascii=False)
    print("écrit : resultats_consolidation.json", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
