"""Test d'un LSTM régional pluie-débit sur données d'exemple synthétiques.

Protocole (nommé, voir README.md) :
  - Validation par bassins retenus : 30 bassins servent à l'entraînement, 10 bassins
    jamais vus pendant l'entraînement servent au test (prédiction en bassin non jaugé).
  - Calendrier : entraînement 2010-2016, test 2017-2019 sur les bassins retenus.
  - Baseline : climatologie journalière moyenne des bassins d'entraînement (sans pluie).
  - Métriques : NSE et KGE (Gupta et al., 2009), calculées sur la période de test.

Graines fixées, CPU uniquement.
"""
import json
import platform
import sys

import numpy as np
import torch
import torch.nn as nn

from donnees_exemple import generer, SEED

torch.set_num_threads(4)
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)

N_TRAIN_BASINS = 30
N_TRAIN_JOURS = 365 * 7      # 2010-2016
FENETRE = 365                 # longueur des séquences d'entraînement
ITERATIONS = 600
BATCH = 32
HIDDEN = 32
LR = 3e-3


def nse(obs, sim):
    return 1 - np.sum((obs - sim) ** 2) / np.sum((obs - obs.mean()) ** 2)


def kge(obs, sim):
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = sim.std() / obs.std()
    beta = sim.mean() / obs.mean()
    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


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
    bassins = generer()
    ids = rng.permutation(len(bassins))
    train_idx, test_idx = ids[:N_TRAIN_BASINS], ids[N_TRAIN_BASINS:]

    # Normalisation calculée sur les bassins d'entraînement uniquement
    dyn_tr = np.stack([np.stack([bassins[i]["precip"], bassins[i]["temp"], bassins[i]["pet"]], 1)
                       [:N_TRAIN_JOURS] for i in train_idx])
    dyn_mu, dyn_sd = dyn_tr.reshape(-1, 3).mean(0), dyn_tr.reshape(-1, 3).std(0)
    stat_all = np.stack([b["statique"][:2] for b in bassins])  # smax, k (surface exclue)
    stat_mu, stat_sd = stat_all[train_idx].mean(0), stat_all[train_idx].std(0)
    q_tr_sqrt = np.sqrt(np.stack([bassins[i]["debit"][:N_TRAIN_JOURS] for i in train_idx]))
    q_mu, q_sd = q_tr_sqrt.mean(), q_tr_sqrt.std()

    def entrees(b):
        dyn = (np.stack([b["precip"], b["temp"], b["pet"]], 1) - dyn_mu) / dyn_sd
        stat = (b["statique"][:2] - stat_mu) / stat_sd
        cible = (np.sqrt(b["debit"]) - q_mu) / q_sd
        return dyn.astype(np.float32), stat.astype(np.float32), cible.astype(np.float32)

    modele = LSTMRegional(n_dyn=3, n_stat=2)
    opt = torch.optim.Adam(modele.parameters(), lr=LR)
    perte = nn.MSELoss()

    donnees_tr = [entrees(bassins[i]) for i in train_idx]
    historique = []
    for it in range(ITERATIONS):
        dyn_b, stat_b, cib_b = [], [], []
        for _ in range(BATCH):
            k = rng.integers(len(donnees_tr))
            d, s, c = donnees_tr[k]
            debut = rng.integers(0, N_TRAIN_JOURS - FENETRE)
            dyn_b.append(d[debut:debut + FENETRE])
            stat_b.append(s)
            cib_b.append(c[debut:debut + FENETRE])
        dyn_t = torch.tensor(np.stack(dyn_b))
        stat_t = torch.tensor(np.stack(stat_b))
        cib_t = torch.tensor(np.stack(cib_b))
        opt.zero_grad()
        loss = perte(modele(dyn_t, stat_t), cib_t)
        loss.backward()
        opt.step()
        historique.append(float(loss))
        if (it + 1) % 100 == 0:
            print(f"iteration {it + 1}/{ITERATIONS}  perte MSE {np.mean(historique[-100:]):.4f}")

    # Évaluation sur bassins retenus, période de test (2017-2019)
    modele.eval()
    clim = np.mean([bassins[i]["debit"][:N_TRAIN_JOURS].reshape(-1)[:N_TRAIN_JOURS]
                    for i in train_idx], axis=0)
    doy_tr = np.arange(N_TRAIN_JOURS) % 365
    clim_doy = np.array([clim[doy_tr == j].mean() for j in range(365)])

    res = []
    for i in test_idx:
        d, s, _ = entrees(bassins[i])
        with torch.no_grad():
            pred = modele(torch.tensor(d).unsqueeze(0), torch.tensor(s).unsqueeze(0))[0].numpy()
        sim = np.clip(pred * q_sd + q_mu, 0, None) ** 2
        obs = bassins[i]["debit"]
        jours_test = np.arange(N_TRAIN_JOURS, len(obs))
        o = obs[jours_test]
        base = clim_doy[jours_test % 365]
        res.append({
            "bassin": bassins[i]["id"],
            "nse_lstm": nse(o, sim[jours_test]),
            "kge_lstm": kge(o, sim[jours_test]),
            "nse_base": nse(o, base),
            "kge_base": kge(o, base),
        })

    resume = {
        "nse_lstm_median": float(np.median([r["nse_lstm"] for r in res])),
        "kge_lstm_median": float(np.median([r["kge_lstm"] for r in res])),
        "nse_base_median": float(np.median([r["nse_base"] for r in res])),
        "kge_base_median": float(np.median([r["kge_base"] for r in res])),
    }
    print(json.dumps(resume, indent=2))
    with open("resultats_exemple.json", "w", encoding="utf-8") as f:
        json.dump({"par_bassin": res, "resume": resume,
                   "environnement": {"python": sys.version.split()[0],
                                     "plateforme": platform.platform(),
                                     "torch": torch.__version__,
                                     "numpy": np.__version__},
                   "graine": SEED}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
