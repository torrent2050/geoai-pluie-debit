"""Génère un jeu de données d'exemple synthétique pour le test LSTM pluie-débit.

Ce jeu N'EST PAS de l'hydrologie réelle. Il sert à vérifier que le pipeline
(chargement, entraînement, validation par bassins retenus, métriques) fonctionne.
Les scores obtenus sur ces données ne disent rien de la performance sur des bassins réels.

Modèle générateur : réservoir de sol simple par bassin (paramètres Smax et k),
bruit multiplicatif log-normal sur le débit observé. Graine fixée pour reproductibilité.
"""
import numpy as np

SEED = 20261229
N_BASINS = 40
N_YEARS = 10
START = "2010-01-01"


def generer(seed=SEED, n_basins=N_BASINS, n_years=N_YEARS):
    rng = np.random.default_rng(seed)
    n_jours = 365 * n_years
    doy = (np.arange(n_jours) % 365).astype(float)

    # Forçages communs à la région (saisonnalité marquée, pluies plus fréquentes en saison humide)
    saison = np.sin(2 * np.pi * (doy - 100) / 365)
    temp = 14 + 12 * saison + rng.normal(0, 2.0, n_jours)
    pet = np.clip(0.3 + 0.08 * temp, 0, None)

    bassins = []
    for b in range(n_basins):
        # Attributs statiques du bassin (tirés une fois)
        smax = rng.uniform(50, 300)      # capacité de stockage du sol, mm
        k = rng.uniform(0.02, 0.2)       # vidange lente, 1/jour
        echelle = rng.uniform(4, 12)     # intensité moyenne des pluies, mm
        surface = rng.uniform(100, 2000)  # km², variable statique, non utilisée en prédiction sans normalisation

        # Pluies différentes par bassin (champ de pluie local), même climat régional
        p_humide = np.clip(0.25 + 0.15 * saison + rng.normal(0, 0.03, n_jours), 0.02, 0.9)
        pluie_wet = rng.uniform(size=n_jours) < p_humide
        precip = np.where(pluie_wet, rng.exponential(echelle, n_jours), 0.0)

        # Bucket model
        s = smax * 0.5
        q_sim = np.zeros(n_jours)
        for t in range(n_jours):
            et = min(s, pet[t] * s / smax)
            s = s + precip[t] - et
            q = max(0.0, s - smax) + k * s
            s = max(0.0, min(s, smax) - k * min(s, smax))
            q_sim[t] = q

        bruit = np.exp(rng.normal(0, 0.1, n_jours))
        debit = q_sim * bruit
        bassins.append({
            "id": f"B{b:02d}",
            "precip": precip,
            "temp": temp,
            "pet": pet,
            "debit": debit,
            "statique": np.array([smax, k, surface]),
        })
    return bassins


if __name__ == "__main__":
    import json, hashlib, pathlib
    bassins = generer()
    empreinte = hashlib.sha256()
    for b in bassins:
        empreinte.update(b["debit"].tobytes())
    print(f"{len(bassins)} bassins, {len(bassins[0]['debit'])} jours chacun")
    print("empreinte SHA-256 des débits :", empreinte.hexdigest())
