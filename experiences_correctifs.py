"""Essais de correctifs, un à un, sur la validation seulement.

Validation : entraînement sur les bassins d'entraînement, 1980-1993 ; évaluation sur les MÊMES
bassins d'entraînement, 1994-1997. Aucun bassin retenu et aucune année de test (1998-2014) ne sont utilisés.

Référence : configuration retenue (taille cachée 128, 2000 itérations, graine 20261229),
NSE médian de validation = 0,606 (voir resultats_consolidation.json).

Usage : python experiences_correctifs.py <essai>
  essais :
    reference     : entrées précipitation, Tmax, Tmin ; perte MSE standard
    forcages      : ajoute durée du jour, rayonnement, neige, pression de vapeur (NLDAS complet)
    ponderation   : perte pondérée par l'inverse de la variance du débit de chaque bassin d'entraînement
    attributs     : ajoute des attributs statiques (climat, sol, topographie, végétation des fichiers CAMELS),
                    sans attribut dérivé du débit (camels_hydro.txt exclu pour éviter une fuite)
Résultats ajoutés à experiences.json, échecs inclus.
"""
import datetime as dt
import json
import os
import sys
import zipfile
import re

import numpy as np
import torch
import torch.nn as nn

import lstm_camels as base

CAMELS_DIR = base.CAMELS_DIR
ARCHIVE = os.path.join(CAMELS_DIR, "basin_timeseries_v1p2_metForcing_obsFlow.zip")
RACINE = "basin_dataset_public_v1p2"
PIED3S_J = 0.0283168 * 86400
FENETRE = 365
BATCH = 64
LR = 3e-3
TAILLE = 128
ITERATIONS = 2000
GRAINE = int(os.environ.get("GRAINE", "20261229"))  # graine du découpage et de l'initialisation
FRAC_RETENUS = 0.2


def jours_etude():
    j, d = [], dt.date(1980, 1, 1)
    while d <= dt.date(2014, 12, 31):
        j.append(d)
        d += dt.timedelta(days=1)
    return j


def charger(avec_forcages):
    z = zipfile.ZipFile(ARCHIVE)
    attr = {}
    for l in z.read(f"{RACINE}/basin_metadata/basin_physical_characteristics.txt").decode().splitlines()[1:]:
        c = l.split()
        if len(c) >= 6:
            attr[c[1]] = [float(c[2]), float(c[3]), float(c[4]), float(c[5])]
    noms = z.namelist()
    flux = {re.search(r"/(\d{8})_streamflow_qc", n).group(1): n
            for n in noms if n.endswith("_streamflow_qc.txt") and "usgs_streamflow" in n}
    forc = {re.search(r"/(\d{8})_lump_nldas", n).group(1): n
            for n in noms if "_lump_nldas_forcing_leap.txt" in n}
    bassins = []
    for bid in sorted(attr):
        if bid not in flux or bid not in forc:
            continue
        surface = attr[bid][0]
        q = []
        for l in z.read(flux[bid]).decode().splitlines():
            c = l.split()
            if len(c) >= 5:
                v = float(c[4])
                q.append(np.nan if v < 0 else v)
        q = np.array(q) * PIED3S_J / (surface * 1e6) * 1000
        lignes = z.read(forc[bid]).decode().splitlines()
        debut = next(i for i, l in enumerate(lignes) if l.startswith("Year"))
        f = []
        for l in lignes[debut + 1:]:
            c = l.split()
            if len(c) >= 11:
                if avec_forcages:
                    f.append([float(c[4]), float(c[5]), float(c[6]), float(c[7]), float(c[8]), float(c[9]), float(c[10])])
                else:
                    f.append([float(c[5]), float(c[8]), float(c[9])])
        f = np.array(f)
        bassins.append({"id": bid, "debit": q, "dyn": f, "stat": np.array(attr[bid])})
    return bassins


FICHIERS_ATTRIBUTS = ["camels_clim.txt", "camels_soil.txt", "camels_topo.txt", "camels_vege.txt"]
EXCLUS_TEXTE = {"camels_vege.txt": ["dom_land_cover"]}


def charger_attributs_etendus():
    """Attributs statiques numériques par identifiant de bassin (fichiers CAMELS, séparés par ';')."""
    colonnes, valeurs = [], {}
    for fichier in FICHIERS_ATTRIBUTS:
        lignes = open(os.path.join(CAMELS_DIR, fichier), encoding="utf-8").read().splitlines()
        noms = lignes[0].split(";")[1:]
        lignes_donnees = [l.split(";") for l in lignes[1:] if l.strip()]
        for j, nom in enumerate(noms, start=1):
            if nom in EXCLUS_TEXTE.get(fichier, []):
                continue
            ok = True
            for c in lignes_donnees:
                v = c[j].strip() if j < len(c) else "NA"
                if v not in ("NA", ""):
                    try:
                        float(v)
                    except ValueError:
                        ok = False
                        break
            if ok:
                colonnes.append(f"{fichier}:{nom}")
                for c in lignes_donnees:
                    v = c[j].strip() if j < len(c) else "NA"
                    valeurs.setdefault(c[0].strip(), []).append(
                        float(v) if v not in ("NA", "") else np.nan)
        # une ligne par bassin : on complète le tableau des colonnes de ce fichier
    return valeurs, colonnes


def filtrer(bassins, jours):
    out = []
    for b in bassins:
        n = min(len(jours), len(b["debit"]))
        q = np.full(len(jours), np.nan)
        q[:n] = b["debit"][:n]
        m = min(len(jours), len(b["dyn"]))
        d = np.full((len(jours), b["dyn"].shape[1]), np.nan)
        d[:m] = b["dyn"][:m]
        if np.mean(np.isnan(q)) + np.mean(np.isnan(d).any(axis=1)) <= 0.05:
            b["q"], b["d"] = q, d
            out.append(b)
    return out


class Modele(nn.Module):
    def __init__(self, n_dyn, n_stat, taille):
        super().__init__()
        self.lstm = nn.LSTM(n_dyn + n_stat, taille, batch_first=True)
        self.tete = nn.Linear(taille, 1)

    def forward(self, dyn, stat):
        x = torch.cat([dyn, stat.unsqueeze(1).expand(-1, dyn.shape[1], -1)], dim=2)
        h, _ = self.lstm(x)
        return self.tete(h).squeeze(-1)


def run(essai):
    avec_forcages = essai == "forcages"
    ponderer = essai == "ponderation"
    jours = jours_etude()
    avec_attributs = essai == "attributs"
    bassins = filtrer(charger(avec_forcages), jours)
    rng = np.random.default_rng(GRAINE)
    ids = rng.permutation(len(bassins))
    n_tr = int(round(len(bassins) * (1 - FRAC_RETENUS)))
    tr = [bassins[i] for i in ids[:n_tr]]
    if avec_attributs:
        ext, _ = charger_attributs_etendus()
        for b in bassins:
            b["ext"] = np.array(ext[b["id"]], dtype=float)
        ext_tr = np.stack([b["ext"] for b in tr])
        ext_mu = np.nanmean(ext_tr, axis=0)  # moyennes des bassins d'entraînement seulement
        for b in bassins:
            e = np.where(np.isnan(b["ext"]), ext_mu, b["ext"])
            b["stat"] = np.concatenate([b["stat"], e])
    idx_fit = np.array([i for i, d in enumerate(jours) if 1980 <= d.year <= 1993])
    idx_val = np.array([i for i, d in enumerate(jours) if 1994 <= d.year <= 1997])
    n_dyn = tr[0]["d"].shape[1]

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

    # Poids d'essai : inverse de la variance du débit (racine carrée) de chaque bassin d'entraînement
    poids = []
    for b in tr:
        v = np.nanvar(np.sqrt(b["q"][idx_fit]))
        poids.append(1.0 / max(v, 1e-6))
    poids = np.array(poids)
    poids = poids / poids.mean()

    donnees = [entree(b) for b in tr]
    torch.manual_seed(GRAINE)
    rng = np.random.default_rng(GRAINE)
    modele = Modele(n_dyn, s_all.shape[1], TAILLE)
    opt = torch.optim.Adam(modele.parameters(), lr=LR)
    debut_fit, fin_fit = idx_fit[0], idx_fit[-1] + 1
    for _ in range(ITERATIONS):
        dyn_b, stat_b, cib_b, w_b = [], [], [], []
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
            w_b.append(poids[k] if ponderer else 1.0)
        opt.zero_grad()
        pred = modele(torch.tensor(np.stack(dyn_b)), torch.tensor(np.stack(stat_b)))
        erreur = (pred - torch.tensor(np.stack(cib_b))) ** 2
        w = torch.tensor(np.array(w_b, dtype=np.float32)).unsqueeze(1)
        loss = (erreur * w).mean()
        loss.backward()
        opt.step()
    modele.eval()

    doy = np.array([min(jours[i].timetuple().tm_yday - 1, 364) for i in range(len(jours))])
    clim = np.zeros(365)
    stack_q = np.stack([b["q"] for b in tr])
    for j in range(365):
        sel = idx_fit[doy[idx_fit] == j]
        clim[j] = np.nanmean(stack_q[:, sel])
    res = []
    for b in tr:
        dyn, stat, _ = entree(b)
        with torch.no_grad():
            pred = modele(torch.tensor(dyn).unsqueeze(0), torch.tensor(stat).unsqueeze(0))[0].numpy()
        sim = np.clip(pred * q_sd + q_mu, 0, None) ** 2
        obs = b["q"][idx_val]
        ok = ~np.isnan(obs)
        o, s_ = obs[ok], sim[idx_val][ok]
        res.append({"bassin": b["id"], "nse": float(base.nse(o, s_)), "kge": float(base.kge(o, s_))})
    nse_med = float(np.median([r["nse"] for r in res]))
    kge_med = float(np.median([r["kge"] for r in res]))
    resultat = {"essai": essai, "graine": GRAINE, "n_entrees": n_dyn, "n_attributs": int(s_all.shape[1]), "ponderation": ponderer,
                "nse_val_median": nse_med, "kge_val_median": kge_med,
                "nse_negatifs": int(sum(r["nse"] < 0 for r in res)), "n_bassins": len(res)}
    print(json.dumps(resultat, ensure_ascii=False), flush=True)
    fichier = "experiences.json"
    historique = json.load(open(fichier, encoding="utf-8")) if os.path.exists(fichier) else []
    historique.append(resultat)
    with open(fichier, "w", encoding="utf-8") as f:
        json.dump(historique, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(sys.argv[1])
