# LSTM régional pluie-débit : tests reproductibles

Test d'un réseau LSTM régional, entraîné sur plusieurs bassins à la fois, pour prédire le débit journalier à partir de la pluie et de la température. Données : CAMELS v1.2 (671 bassins américains, 571 retenus après exclusion des données manquantes). Validation par bassins retenus et par années. Scripts, graines et empreintes sont fournis pour refaire les calculs à partir des données publiques. Code sous MIT ou Apache-2.0, documentation sous CC BY 4.0.

## Résultats

**Test principal : CAMELS v1.2 (671 bassins américains), 114 bassins retenus jamais vus à l'entraînement.** Configuration d'origine, graine 20261229.

| Modèle | NSE médian | KGE médian |
|---|---|---|
| LSTM régional | 0,544 | 0,507 |
| Baseline climatologique | -0,208 | -0,442 |

Configuration retenue après réglage (taille cachée 128, 2000 itérations), trois graines : NSE médian moyen 0,582 (0,557, 0,587, 0,602). Avec 34 attributs statiques CAMELS ajoutés, même configuration : 0,593 (0,567, 0,626, 0,586). Le gain est de 0,011, dans la variation entre graines, donc non robuste. Détails et lecture dans le guide, sections 2 et 10.

![Attributs statiques : validation et test, trois graines](illustrations/attributs_nse.png)

Figure : NSE médian par graine, sans et avec les attributs CAMELS. Haut : validation sur les bassins d'entraînement. Bas : test sur les 114 bassins retenus. Script : `illustrations/figure_attributs.py`.

- **Protocole de validation :** validation par bassins retenus. 80 % des bassins servent à l'entraînement, 20 % sont retenus et ne servent jamais à l'entraînement, à la normalisation ni à la baseline. Les dates sont aussi séparées : entraînement 1980-1997, test 1998-2014.
- **Ce que cela mesure :** des bassins jamais vus à l'entraînement, sur la période 1998-2014. Ce n'est ni une prédiction en bassin non jaugé au sens strict, ni une validation croisée spatiale au sens de l'autocorrélation.
- **Dispersion :** le NSE du LSTM va de -10,0 à 0,86 selon le bassin. 17 bassins sur 114 ont un NSE négatif.
- **Limites :** entraînement court dans la configuration d'origine (800 itérations). Le réglage a porté sur quatre configurations et une seule graine, puis a été clos. Les scores ne sont pas comparés à une publication, car je n'ai pas vérifié de chiffre publié pour ce jeu.

**Test d'exemple : données synthétiques.** Il valide seulement le pipeline. Il ne dit rien de la performance réelle.

| Modèle | NSE médian | KGE médian |
|---|---|---|
| LSTM régional | 0,967 | 0,945 |
| Baseline climatologique | -0,782 | 0,026 |

Protocole : 40 bassins synthétiques, 30 pour l'entraînement et 10 retenus. Entraînement 2010-2016, test 2017-2019.

Détails et fichiers de sortie : `resultats_camels.json` et `resultats_exemple.json`. Pour refaire le test de zéro, suivez [REPRODUCTION.md](REPRODUCTION.md).

## Données

Le dépôt ne contient aucune donnée CAMELS.

- **CAMELS v1.2**, Zenodo record 15529996, DOI [10.5065/D6MW2F4D](https://doi.org/10.5065/D6MW2F4D). Fichier lu : `basin_timeseries_v1p2_metForcing_obsFlow.zip`. Empreintes dans `PROVENANCE_SHA256.txt`.
- **Licence :** Zenodo indique CC BY 4.0. La page de l'UCAR indique « License Required » et renvoie à ses conditions d'utilisation. Les deux sources ne concordent pas. Vérifiez-les avant de réutiliser les données.
- **Citations :** Newman et al. (2015), HESS 19, 209-223, doi:10.5194/hess-19-209-2015, pour les séries ; Addor et al. (2017), doi:10.5194/hess-2017-169, pour les attributs.
- **Exemple synthétique :** généré par `donnees_exemple.py`, graine 20261229. Aucune donnée externe.

Détails dans [PROVENANCE.md](PROVENANCE.md).

## Reproduire

```
pip install -r requirements.txt        # torch 2.16.0, numpy 2.5.3
python donnees_exemple.py               # test d'exemple
python lstm_pluie_debit.py              # test d'exemple : LSTM
CAMELS_DIR=/chemin/vers/dossier python lstm_camels.py   # test CAMELS
```

- Pour le test CAMELS, téléchargez l'archive depuis Zenodo et placez-la dans `CAMELS_DIR`. Comparez son empreinte SHA-256 avec `PROVENANCE_SHA256.txt`.
- Graines fixées à 20261229 pour NumPy et PyTorch.
- Le build PyTorch installé est le 2.16.0+cu132 de PyPI. Il s'exécute sur CPU, sans GPU.
- Je n'ai pas vérifié qu'un second lancement reproduit les scores à l'identique.

## Méthode

- **Entrées dynamiques :** précipitation, Tmax et Tmin (NLDAS). **Entrées statiques :** surface, altitude, pente, fraction forestière (configuration d'origine). L'essai aux 34 attributs CAMELS supplémentaires est décrit dans le guide, section 10.
- **Cible :** racine carrée du débit spécifique (mm/j). Normalisation calculée sur les bassins d'entraînement seulement.
- **Exclusion :** bassins avec plus de 5 % de données manquantes sur 1980-2014 (100 bassins sur 671).
- **Baseline :** climatologie journalière moyenne des bassins d'entraînement.
- **Métriques :** NSE et KGE (Gupta et al., 2009), médianes sur les bassins retenus.

## Journal des décisions

1. Choix du LSTM pluie-débit comme premier test : données publiques et reproductibles.
2. Test d'exemple d'abord, pour valider le pipeline sans téléchargement.
3. PyTorch installé depuis PyPI, parce que le dépôt PyTorch était bloqué dans l'environnement de test.
4. Téléchargement de CAMELS depuis Zenodo. Un premier téléchargement a été interrompu puis corrompu (deux écritures simultanées). Il a été refait d'un seul coup et vérifié : taille identique au serveur, test d'intégrité sans erreur.
5. Premier lancement CAMELS : échec de l'indexation des jours bissextiles, corrigé. Le résultat rapporté vient du lancement corrigé.
6. Essais de correctifs sur validation (forçages complets, pondération, attributs statiques), trois graines chacun. Les attributs statiques gagnent nettement sur la validation, mais le test 1998-2014 ne confirme qu'un gain faible et non robuste.
7. Clôture du réglage du LSTM : les bassins de test ont été consultés plusieurs fois, donc aucun nouvel essai n'est lancé sur ce modèle. Tout résultat ultérieur devra être présenté comme exploratoire. Décision prise le 29 décembre 2026 par Toyin.

## Documentation

- [GUIDE.pdf](GUIDE.pdf) : guide complet (données, méthode, protocole, dictionnaire des résultats, limites). Source : [GUIDE.md](GUIDE.md).
- [REPRODUCTION.md](REPRODUCTION.md) : pas à pas pour refaire le test de zéro, avec les erreurs rencontrées.

Structure du dépôt :

| Fichier | Rôle |
|---|---|
| `donnees_exemple.py` | Génère le jeu synthétique. |
| `lstm_pluie_debit.py` | Test d'exemple. |
| `lstm_camels.py` | Test CAMELS, configuration d'origine. |
| `lstm_camels_consolidation.py` | Réglage sur validation, puis trois graines sur le test. |
| `experiences_correctifs.py` | Essais de correctifs sur la validation (référence, forçages complets, pondération, attributs statiques ; graine lue dans la variable d'environnement `GRAINE`). |
| `test_attributs.py` | Test 1998-2014 avec attributs statiques étendus, trois graines. |
| `illustrations/` | Figure des attributs statiques et script qui la génère. |
| `resultats_*.json`, `experiences.json` | Scores par bassin, résumés, et essais de correctifs (échecs inclus). |
| `PROVENANCE.md`, `PROVENANCE_SHA256.txt` | Origine des données et empreintes. |
| `requirements.txt` | Versions épinglées. |
| `LICENSE` | Licence MIT, pour le code seulement. |

## Licence

- **Code** : au choix, [MIT](LICENSE-MIT) ou [Apache-2.0](LICENSE-APACHE).
- **Documentation** (README, guide, reproduction) : [CC BY 4.0](LICENSE-CC-BY-4.0).
- **Données CAMELS** : non incluses. Elles restent soumises à leurs propres conditions (voir Données).

Détails et copyright : [LICENSE](LICENSE). Copyright (c) 2026 Pierre TOUNDOH.
