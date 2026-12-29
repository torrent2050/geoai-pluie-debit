"""LSTM régional pluie-débit sur CAMELS (v1.2, Zenodo 15529996, DOI 10.5065/D6MW2F4D).

Lit directement l'archive basin_timeseries_v1p2_metForcing_obsFlow.zip, sans l'extraire
ni la redistribuer. L'archive reste hors du dépôt, dans CAMELS_DIR.

Protocole (nommé) :
  - Validation par bassins retenus : 80 % des bassins servent à l'entraînement,
    20 % sont retenus et jamais vus à l'entraînement (prédiction en bassin non jaugé).
    Tirage avec graine fixée.
  - Calendrier : entraînement 1980-1997, test 1998-2014 sur les bassins retenus.
  - Normalisation : calculée sur les bassins d'entraînement seulement.
  - Cible : racine carrée du débit spécifique (mm/j), inverse à l'évaluation.
  - Baseline : climatologie journalière moyenne des bassins d'entraînement.
  - Métriques : NSE et KGE (Gupta et al., 2009), médianes sur les bassins retenus.
  - Bassins exclus : débit ou forçage manquant sur plus de 5 % de la période d'étude.
"""
import json
import os
import platform
import re
import sys
import zipfile

import numpy as np
import torch
import torch.nn as nn

SEED = 20261229
CAMELS_DIR = os.environ.get("CAMELS_DIR", "/tmp/camels")
ARCHIVE = os.path.join(CAMELS_DIR, "basin_timeseries_v1p2_metForcing_obsFlow.zip")
RACINE = "basin_dataset_public_v1p2"
PIED_CUBIQUE_PAR_S_VERS_M3J = 0.0283168 * 86400  # pi3/s -> m3/j
TRAIN_ANNEES = list(range(1980, 1998))    # 1980-1997
TEST_ANNEES = list(range(1998, 2015))     # 1998-2014
ITERATIONS = 800
BATCH = 64
FENETRE = 365
HIDDEN = 64
LR = 3e-3
FRAC_RETENUS = 0.2

torch.set_num_threads(4)
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)


def nse(obs, sim):
    return 1 - np.sum((obs - sim) ** 2) / np.sum((obs - obs.mean()) ** 2)


def kge(obs, sim):
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = sim.std() / obs.std()
    beta = sim.mean() / obs.mean()
    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def charger_attributs(z):
    lignes = z.read(f"{RACINE}/basin_metadata/basin_physical_characteristics.txt").decode().splitlines()
    attr = {}
    for l in lignes[1:]:
        c = l.split()
        if len(c) < 6:
            continue
        attr[c[1]] = {"surface": float(c[2]), "altitude": float(c[3]),
                      "pente": float(c[4]), "foret": float(c[5])}
    return attr


def lire_forcage(z, chemin):
    """Retourne (prcp, tmax, tmin) par jour. Colonnes : Year Mnth Day Hr Dayl PRCP SRAD SWE Tmax Tmin Vp."""
    lignes = z.read(chemin).decode().splitlines()
    debut = next(i for i, l in enumerate(lignes) if l.startswith("Year"))
    donnees = []
    for l in lignes[debut + 1:]:
        c = l.split()
        if len(c) < 11:
            continue
        donnees.append([float(c[5]), float(c[8]), float(c[9])])
    return np.array(donnees)


def lire_debit(z, chemin, surface_km2):
    lignes = z.read(chemin).decode().splitlines()
    q = []
    for l in lignes:
        c = l.split()
        if len(c) < 5:
            continue
        val = float(c[4])
        q.append(np.nan if val < 0 else val)
    q_cfs = np.array(q)
    # cfs -> mm/j
    return q_cfs * PIED_CUBIQUE_PAR_S_VERS_M3J / (surface_km2 * 1e6) * 1000


def charger_bassins():
    z = zipfile.ZipFile(ARCHIVE)
    attributs = charger_attributs(z)
    noms = z.namelist()
    flux = {re.search(r"/(\d{8})_streamflow_qc", n).group(1): n
            for n in noms if n.endswith("_streamflow_qc.txt") and "usgs_streamflow" in n}
    forc = {re.search(r"/(\d{8})_lump_nldas", n).group(1): n
            for n in noms if "_lump_nldas_forcing_leap.txt" in n}
    bassins = []
    for bid in sorted(attributs):
        if bid not in flux or bid not in forc:
            continue
        a = attributs[bid]
        dyn = lire_forcage(z, forc[bid])
        debit = lire_debit(z, flux[bid], a["surface"])
        n = min(len(dyn), len(debit))
        dyn, debit = dyn[:n], debit[:n]
        bassins.append({"id": bid, "dyn": dyn, "debit": debit,
                        "stat": np.array([a["surface"], a["altitude"], a["pente"], a["foret"]])})
    return bassins


def dates_index():
    # Les fichiers sont quotidiens du 1980-01-01 au 2014-12-31 (vérifié sur un bassin)
    import datetime as dt
    jours = []
    d = dt.date(1980, 1, 1)
    while d <= dt.date(2014, 12, 31):
        jours.append(d)
        d += dt.timedelta(days=1)
    return jours


class LSTMRegional(nn.Module):
    def __init__(self, n_dyn, n_stat):
        super().__init__()
        self.lstm = nn.LSTM(n_dyn + n_stat, HIDDEN, batch_first=True)
        self.tete = nn.Linear(HIDDEN, 1)

    def forward(self, dyn, stat):
        x = torch.cat([dyn, stat.unsqueeze(1).expand(-1, dyn.shape[1], -1)], dim=2)
        h, _ = self.lstm(x)
        return self.tete(h).squeeze(-1)


def main():
    jours = dates_index()
    bassins = charger_bassins()
    print(f"bassins lus : {len(bassins)}")

    # Fenêtre d'étude : 1980-2014 ; index des jours d'entraînement et de test
    idx_tr = np.array([i for i, d in enumerate(jours) if d.year in TRAIN_ANNEES])
    idx_te = np.array([i for i, d in enumerate(jours) if d.year in TEST_ANNEES])

    # Exclusion : plus de 5 % de données manquantes sur la période d'étude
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
    bassins = gardes
    print(f"bassins retenus après exclusion : {len(bassins)}")

    ids = rng.permutation(len(bassins))
    n_tr = int(round(len(bassins) * (1 - FRAC_RETENUS)))
    tr = [bassins[i] for i in ids[:n_tr]]
    te = [bassins[i] for i in ids[n_tr:]]
    print(f"entraînement : {len(tr)} bassins ; test (bassins retenus) : {len(te)} bassins")

    # Normalisation sur les bassins d'entraînement, période d'entraînement
    d_all = np.concatenate([b["d"][idx_tr] for b in tr])
    d_mu = np.nanmean(d_all, axis=0)
    d_sd = np.nanstd(d_all, axis=0)
    s_all = np.stack([b["stat"] for b in tr])
    s_mu, s_sd = s_all.mean(0), s_all.std(0)
    qs = np.sqrt(np.concatenate([b["q"][idx_tr] for b in tr]))
    q_mu, q_sd = np.nanmean(qs), np.nanstd(qs)

    def entree(b):
        dyn = (b["d"] - d_mu) / d_sd
        stat = (b["stat"] - s_mu) / s_sd
        cib = (np.sqrt(b["q"]) - q_mu) / q_sd
        dyn = np.nan_to_num(dyn, nan=0.0)
        return dyn.astype(np.float32), stat.astype(np.float32), cib.astype(np.float32)

    donnees_tr = [entree(b) for b in tr]
    modele = LSTMRegional(n_dyn=3, n_stat=4)
    opt = torch.optim.Adam(modele.parameters(), lr=LR)
    perte = nn.MSELoss()

    # Séquences d'entraînement : fenêtres de 365 jours dans la période d'entraînement
    debut_tr, fin_tr = idx_tr[0], idx_tr[-1] + 1
    for it in range(ITERATIONS):
        dyn_b, stat_b, cib_b = [], [], []
        while len(dyn_b) < BATCH:
            k = rng.integers(len(donnees_tr))
            d, s, c = donnees_tr[k]
            debut = rng.integers(debut_tr, fin_tr - FENETRE)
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
        if (it + 1) % 100 == 0:
            print(f"iteration {it + 1}/{ITERATIONS}  perte MSE {float(loss.detach()):.4f}")

    # Baseline : climatologie journalière moyenne des bassins d'entraînement (mm/j)
    # Années bissextiles : le 366e jour est ramené sur le jour 365 (index 364)
    doy = np.array([min(jours[i].timetuple().tm_yday - 1, 364) for i in range(len(jours))])
    clim = np.zeros(365)
    stack_q = np.stack([b["q"] for b in tr])
    for j in range(365):
        sel = idx_tr[doy[idx_tr] == j]
        clim[j] = np.nanmean(stack_q[:, sel])

    modele.eval()
    res = []
    for b in te:
        dyn, stat, _ = entree(b)
        with torch.no_grad():
            pred = modele(torch.tensor(dyn).unsqueeze(0), torch.tensor(stat).unsqueeze(0))[0].numpy()
        sim = np.clip(pred * q_sd + q_mu, 0, None) ** 2
        obs = b["q"][idx_te]
        ok = ~np.isnan(obs)
        o = obs[ok]
        s = sim[idx_te][ok]
        base = clim[doy[idx_te]][ok]
        res.append({"bassin": b["id"],
                    "nse_lstm": float(nse(o, s)), "kge_lstm": float(kge(o, s)),
                    "nse_base": float(nse(o, base)), "kge_base": float(kge(o, base))})

    resume = {k: float(np.median([r[k] for r in res])) for k in
              ["nse_lstm", "kge_lstm", "nse_base", "kge_base"]}
    resume["n_bassins_entrainement"] = len(tr)
    resume["n_bassins_test"] = len(te)
    print(json.dumps(resume, indent=2))
    with open("resultats_camels.json", "w", encoding="utf-8") as f:
        json.dump({"par_bassin": res, "resume": resume,
                   "periodes": {"entrainement": "1980-1997", "test": "1998-2014"},
                   "environnement": {"python": sys.version.split()[0],
                                     "plateforme": platform.platform(),
                                     "torch": torch.__version__,
                                     "numpy": np.__version__},
                   "graine": SEED}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
