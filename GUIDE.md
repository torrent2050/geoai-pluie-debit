---
title: "Test LSTM régional pluie-débit sur CAMELS : guide complet"
subtitle: "Dépôt torrent2050/geoai-pluie-debit"
date: "29 décembre 2026"
lang: fr
---

# 1. Objet du dépôt

Ce dépôt documente un test d'un réseau de neurones LSTM régional pour la prédiction du débit journalier à partir de la pluie et de la température. Un seul réseau est entraîné sur plusieurs bassins versants, avec des attributs statiques de bassin en entrée. Le test est destiné à être refait par quelqu'un d'autre, à partir de zéro.

Le test a deux volets :

- un **jeu d'exemple synthétique**, qui valide le pipeline (aucune donnée externe) ;
- le **jeu réel CAMELS v1.2**, qui donne un premier ordre de grandeur de la performance sur des bassins américains.

Ce dépôt ne mesure pas la performance sur des bassins d'Afrique de l'Ouest ni ailleurs hors d'Amérique du Nord. Il n'a pas été conçu pour cela.

# 2. Résultats

## 2.1 Test principal, CAMELS v1.2

Protocole : validation par bassins retenus. 80 % des bassins (457) servent à l'entraînement, 20 % (114) sont retenus et ne servent jamais à l'entraînement, à la normalisation ni à la baseline. Entraînement sur 1980-1997, test sur 1998-2014. Les 100 bassins dont plus de 5 % des données manquent sur 1980-2014 sont exclus (571 retenus sur 671).

| Exécution | Graine | Taille cachée | Itérations | NSE médian LSTM | KGE médian LSTM | NSE médian baseline | KGE médian baseline | Bassins à NSE négatif |
|---|---|---|---|---|---|---|---|---|
| Contrôle, configuration d'origine | 20261229 | 64 | 800 | 0,544 | 0,507 | -0,208 | -0,442 | 17 / 114 |
| Configuration retenue | 20261229 | 128 | 2000 | 0,557 | 0,537 | -0,208 | -0,442 | 18 / 114 |
| Configuration retenue | 1 | 128 | 2000 | 0,587 | 0,544 | -0,125 | -0,314 | 17 / 114 |
| Configuration retenue | 2 | 128 | 2000 | 0,602 | 0,550 | -0,084 | -0,257 | 10 / 114 |
| Configuration retenue, attributs statiques étendus | 20261229 | 128 | 2000 | 0,567 | 0,527 | -0,208 | -0,442 | 13 / 114 |
| Configuration retenue, attributs statiques étendus | 1 | 128 | 2000 | 0,626 | 0,606 | -0,125 | -0,314 | 14 / 114 |
| Configuration retenue, attributs statiques étendus | 2 | 128 | 2000 | 0,586 | 0,550 | -0,084 | -0,257 | 11 / 114 |

Lecture du tableau. La graine change à la fois le découpage des bassins et l'initialisation du réseau. Les lignes à graine 1 et 2 comparent donc des découpages différents. La baseline varie d'une graine à l'autre pour la même raison.

Les lignes « attributs statiques étendus » ajoutent 34 attributs CAMELS à la configuration retenue. Elles sont décrites en section 10. Le gain moyen est de 0,011 de NSE, dans la variation entre graines.

Le contrôle de reproduction a redonné exactement les scores de la première exécution (NSE 0,544, KGE 0,507) sur la même machine.

Dispersion (configuration d'origine, graine 20261229) : le NSE du LSTM va de -10,0 à 0,86 selon le bassin.

## 2.2 Réglage sur validation

Réglage sur la période 1994-1997, avec des modèles entraînés sur 1980-1993 et évalués sur les bassins d'entraînement. Aucun bassin retenu et aucune année de test n'ont servi à choisir la configuration.

| Taille cachée | Itérations | NSE médian validation | KGE médian validation |
|---|---|---|---|
| 64 | 800 | 0,550 | 0,527 |
| 64 | 2000 | 0,576 | 0,497 |
| 128 | 800 | 0,547 | 0,538 |
| 128 | 2000 | 0,606 | 0,553 |

Ce réglage porte sur une seule graine. L'écart entre la meilleure et la moins bonne configuration atteint 0,06 de NSE. Je n'ai pas mesuré la variance d'une graine à l'autre pour ce réglage.

## 2.3 Test d'exemple synthétique

| Modèle | NSE médian | KGE médian |
|---|---|---|
| LSTM | 0,967 | 0,945 |
| Baseline climatologique | -0,782 | 0,026 |

Protocole : 40 bassins synthétiques, 30 pour l'entraînement, 10 retenus. Entraînement 2010-2016, test 2017-2019. Ces données sont générées par un réservoir simple. Le score ne dit rien de la performance réelle.

# 3. Données

## 3.1 CAMELS v1.2

- **Source :** dépôt Zenodo 15529996, DOI 10.5065/D6MW2F4D (le même DOI que la page de l'UCAR ; Zenodo indique une équipe du National Center for Atmospheric Research).
- **Fichier lu par le script :** `basin_timeseries_v1p2_metForcing_obsFlow.zip`, 3 406 626 583 octets.
- **Lien direct :** `https://zenodo.org/records/15529996/files/basin_timeseries_v1p2_metForcing_obsFlow.zip?download=1`
- **Empreintes SHA-256 :** voir `PROVENANCE_SHA256.txt`. L'empreinte de l'archive est `bb90fca29a5bab8f0b300787a5ab5a669a366f40ba95b6877b631a81133f7e5d`.
- **Contenu utilisé :**
  - débit journalier USGS, fichiers `usgs_streamflow/<HUC2>/<identifiant>_streamflow_qc.txt`, en pieds cubes par seconde (cfs), converti en mm/j ;
  - forçages NLDAS, fichiers `basin_mean_forcing/nldas/<HUC2>/<identifiant>_lump_nldas_forcing_leap.txt`, colonnes précipitation (PRCP), Tmax et Tmin ;
  - attributs de bassin, `basin_metadata/basin_physical_characteristics.txt` : surface (km²), altitude (m), pente, fraction forestière.
- **Période vérifiée :** 1er janvier 1980 au 31 décembre 2014, dans un fichier de débit.
- **Nombre de bassins :** 671 dans la liste de métadonnées. L'archive contient 674 fichiers de débit ; trois bassins (06775500, 06846500, 09535100) ne sont pas dans la liste et sont écartés.
- **Valeurs manquantes :** les débits négatifs sont traités comme manquants.

**Licences.** Zenodo affiche CC BY 4.0. La page de l'UCAR affiche « License Required » et renvoie à ses conditions d'utilisation. Les deux ne concordent pas. Lisez les deux avant de télécharger, et acceptez les conditions qui vous concernent. Le dépôt ne redistribue aucune donnée CAMELS.

**Citations à donner pour ces données :**

- Newman et al. (2015), Hydrology and Earth System Sciences, 19, 209-223, doi:10.5194/hess-19-209-2015, pour les séries temporelles.
- Addor et al. (2017), doi:10.5194/hess-2017-169, pour les attributs.

## 3.2 Jeu d'exemple synthétique

Généré par `donnees_exemple.py`, graine 20261229. 40 bassins, 3650 jours chacun. Un réservoir de sol simple (capacité Smax, vidange k) produit le débit. Un bruit log-normal est ajouté. Empreinte SHA-256 des débits : `cd6739d4c99ded1f70c3e42167315e6875c9aa31e7b7b324f930b0a4c0cae52e`.

# 4. Méthode

## 4.1 Modèle

- Un LSTM à une couche, taille cachée 64 (test d'origine) ou 128 (configuration retenue), suivi d'une couche linéaire qui produit une valeur par jour.
- Entrées dynamiques : précipitation, Tmax, Tmin, normalisées avec les moyennes et écarts-types des bassins d'entraînement sur la période d'entraînement.
- Entrées statiques : surface, altitude, pente, fraction forestière, normalisées de la même façon. Elles sont répétées à chaque pas de temps.

## 4.2 Cible et métriques

- **Cible :** racine carrée du débit spécifique (mm/j), normalisée. À l'évaluation, la prédiction est reconvertie : racine au carré, bornée à zéro.
- **Métriques :** NSE (Nash-Sutcliffe) et KGE (Kling-Gupta, version de Gupta et al., 2009), calculées par bassin sur la période de test, puis résumées par la médiane.

## 4.3 Entraînement

- Optimiseur Adam, taux d'apprentissage 3e-3.
- Lots de 64 séquences, chacune de 365 jours, tirées au hasard parmi les bassins et les dates de la période d'entraînement.
- Perte : erreur quadratique moyenne.
- Itérations : 800 (configuration d'origine) ou 2000 (configuration retenue).
- Graines : NumPy et PyTorch fixés à partir de la graine du découpage.

## 4.4 Baseline

Climatologie journalière : pour chaque jour de l'année, moyenne du débit des bassins d'entraînement sur la période d'entraînement. Cette baseline ne contient aucune information de pluie. C'est un plancher, pas une référence sophistiquée.

## Origine de l'EA-LSTM

Les informations suivantes ont été lues dans les articles eux-mêmes (pages HESS).

- **EA-LSTM** (Entity-Aware LSTM) : présenté par Kratzert, Klotz, Shalev, Klambauer, Hochreiter et Nearing dans *Hydrology and Earth System Sciences* 23, 5089 (2019), doi:10.5194/hess-23-5089-2019, publié le 17 décembre 2019. Affiliations imprimées : Institute for Machine Learning, Université Johannes Kepler de Linz (Kratzert, Klotz, Klambauer, Hochreiter) ; Google Research, Tel Aviv (Shalev) ; Département des sciences géologiques, Université de l'Alabama (Nearing).
- **Premier travail LSTM sur CAMELS** : Kratzert et al. 2018, *HESS* 22, 6005, doi:10.5194/hess-22-6005-2018. Auteurs : Kratzert, Klotz, Brenner, Schulz et Herrnegger, de l'Université des ressources naturelles et des sciences de la vie de Vienne (BOKU). Cet article porte sur 241 bassins de 4 unités hydrologiques, et non sur l'ensemble de CAMELS.

Points non retenus, faute de confirmation dans les pages lues :

- le partenariat « Google Flood Forecasting » attribué à l'EA-LSTM ; seul le rattachement de Shalev à Google Research apparaît ;
- le rôle de BOKU dans l'EA-LSTM : BOKU n'apparaît que pour l'article de 2018 ;
- le rôle de Hochreiter comme co-inventeur du LSTM en 1997 avec Schmidhuber : c'est un fait connu, mais il n'a pas été vérifié dans cette série de lectures, donc il n'est pas cité ici ;
- NeuralHydrology comme lieu de conception de l'EA-LSTM : non vérifié, donc non cité comme origine.

Les pages lues sont tronquées au-delà de 100 000 caractères. Une mention de ces noms dans la fin de l'article n'est pas exclue.

# 5. Protocole de validation

- **Validation par bassins retenus :** les bassins retenus ne servent ni à l'entraînement, ni à la normalisation, ni à la climatologie.
- **Validation temporelle :** entraînement 1980-1997, test 1998-2014.
- **Ce n'est pas une validation croisée spatiale au sens de l'autocorrélation.** Le découpage sépare des bassins, pas des zones voisines. Il ne faut pas le présenter comme tel.
- **Réglage :** fait uniquement sur 1994-1997, avec les bassins d'entraînement. Les bassins retenus et les années de test n'ont pas servi au réglage.

# 6. Structure du dépôt

| Fichier | Rôle |
|---|---|
| `README.md` | Résumé des résultats, protocole, licence. |
| `GUIDE.md`, `GUIDE.pdf` | Ce document. |
| `REPRODUCTION.md` | Pas à pas pour refaire le test de zéro, avec les erreurs rencontrées. |
| `requirements.txt` | Versions épinglées : torch 2.16.0, numpy 2.5.3. |
| `donnees_exemple.py` | Génère le jeu synthétique et affiche son empreinte. |
| `lstm_pluie_debit.py` | Test d'exemple : LSTM contre baseline. |
| `lstm_camels.py` | Test CAMELS, configuration d'origine (taille 64, 800 itérations). |
| `lstm_camels_consolidation.py` | Réglage sur validation, puis trois graines sur le test. |
| `experiences_correctifs.py` | Essais de correctifs, un à un, sur la validation (référence, forçages, pondération, attributs statiques). |
| `test_attributs.py` | Test 1998-2014 avec attributs statiques étendus, trois graines. |
| `resultats_exemple.json` | Scores par bassin du test d'exemple. |
| `resultats_camels.json` | Scores par bassin, test CAMELS d'origine. |
| `resultats_consolidation.json` | Grille de validation et scores de test par graine. |
| `resultats_test_attributs.json` | Scores par bassin, test avec attributs statiques. |
| `experiences.json` | Tous les essais de correctifs sur validation, échecs inclus. |
| `PROVENANCE.md`, `PROVENANCE_SHA256.txt` | Origine des données et empreintes. |
| `PROVENANCE.md`, `PROVENANCE_SHA256.txt` | Origine des données et empreintes. |
| `LICENSE` | Licence MIT, pour le code seulement. |

# 7. Reproduire

Voir `REPRODUCTION.md`. En résumé :

1. Installer les versions de `requirements.txt`.
2. `python donnees_exemple.py` puis `python lstm_pluie_debit.py`.
3. Télécharger l'archive CAMELS, vérifier son empreinte, puis `CAMELS_DIR=... python lstm_camels.py`.

**Attention :** si `CAMELS_DIR` n'est pas défini, le script cherche l'archive dans `/tmp/camels`.

# 8. Dictionnaire des résultats

Dans `resultats_camels.json` :

- `par_bassin` : liste, un élément par bassin retenu. Clés : `bassin` (identifiant USGS à 8 chiffres), `nse_lstm`, `kge_lstm`, `nse_base`, `kge_base`.
- `resume` : médianes sur les bassins retenus (`nse_lstm_median`, `kge_lstm_median`, etc.).
- `environnement` : versions de Python, torch, numpy, et plateforme.
- `graine` : graine du test.

Dans `resultats_consolidation.json` :

- `grille_validation` : pour chaque configuration, `taille`, `iterations`, `nse_val_median`, `kge_val_median`, `nse_base_val_median`.
- `configuration_retenue` : configuration choisie sur la validation.
- `tests` : une entrée par exécution de test. `etiquette` vaut `controle_reproduction` ou `retenue`. Les autres clés sont `graine`, `taille`, `iterations`, `n_entrainement`, `n_test`, `nse_median`, `kge_median`, `nse_base_median`, `kge_base_median`, `nse_negatifs`, `par_bassin`.

# 9. Diagnostic des bassins à NSE négatif

Diagnostic sur la configuration d'origine, graine 20261229, 114 bassins retenus. Il est descriptif et ne prouve pas de cause.

| Caractéristique | Médiane, NSE négatif (17 bassins) | Médiane, NSE positif (97 bassins) |
|---|---|---|
| Surface (km²) | 996 | 329 |
| Altitude (m) | 516 | 412 |
| Pente | 9,1 | 35,1 |
| Fraction forestière | 0,036 | 0,761 |
| Débit moyen (mm/j) | 0,18 | 1,10 |
| Précipitation moyenne (mm/j) | 1,95 | 3,03 |
| Ruissellement (débit / précipitation) | 0,13 | 0,35 |
| Part de données manquantes | 0,9 % | 0,5 % |

Constats :

- Les bassins à NSE négatif sont plus secs, moins boisés et moins pentus. Leur ruissellement est plus faible.
- Une corrélation entre NSE et coefficient de variation du débit est presque nulle (0,02). La variabilité seule n'explique donc pas les échecs.
- Le NSE est sensible aux faibles débits et aux biais relatifs, ce qui peut expliquer une partie de l'écart. Je ne l'ai pas testé.

# 10. Essais de correctifs

Trois variantes du modèle de référence ont été évaluées sur la validation : bassins d'entraînement, 1994-1997. Chaque variante a été lancée avec trois graines (20261229, 1 et 2). La graine fixe le découpage des bassins et l'initialisation du réseau. La configuration est la même partout : taille cachée 128, 2000 itérations. Aucun bassin retenu et aucune année de test (1998-2014) n'ont servi. Tous les essais sont consignés dans `experiences.json`, échecs inclus.

| Essai | Entrées | Graine | NSE médian validation | KGE médian validation | Bassins à NSE négatif |
|---|---|---|---|---|---|
| Référence | 3 forçages | 20261229 | 0,594 | 0,528 | 35 / 462 |
| Référence | 3 forçages | 1 | 0,578 | 0,517 | 32 / 462 |
| Référence | 3 forçages | 2 | 0,599 | 0,543 | 34 / 462 |
| Forçages complets | 7 forçages | 20261229 | 0,602 | 0,554 | 34 / 462 |
| Forçages complets | 7 forçages | 1 | 0,626 | 0,581 | 31 / 462 |
| Forçages complets | 7 forçages | 2 | 0,616 | 0,594 | 36 / 462 |
| Attributs statiques | 3 forçages + 34 attributs | 20261229 | 0,697 | 0,664 | 23 / 462 |
| Attributs statiques | 3 forçages + 34 attributs | 1 | 0,702 | 0,664 | 13 / 462 |
| Attributs statiques | 3 forçages + 34 attributs | 2 | 0,681 | 0,638 | 18 / 462 |
| Pondération (graine 20261229 seulement) | 3 forçages | 20261229 | 0,515 | 0,438 | 28 / 462 |

Le nombre d'attributs statiques est de 38 au total, dont 4 de base (surface, altitude, pente, forêt) et 34 tirés des fichiers CAMELS de climat, de sol, de topographie et de végétation. Le fichier `camels_hydro.txt` est exclu, car ses indices sont calculés à partir du débit lui-même.

Lecture :

- **Attributs statiques :** c'est le seul essai qui progresse nettement et de façon régulière. Moyenne sur trois graines : NSE médian 0,693, contre 0,590 pour la référence. Les bassins à NSE négatif passent d'environ 34 à 18 en moyenne. Le gain est de l'ordre de 0,10 et il est plus grand que la variation entre graines, qui est d'environ 0,02 pour la référence.
- **Forçages complets :** gain moyen de 0,024 sur trois graines (0,615 contre 0,590). Le gain est positif dans les trois cas, mais reste modeste et n'est établi que sur la validation.
- **Pondération :** la médiane baisse de 0,08 alors que le nombre de bassins négatifs diminue. La pondération aide les bassins difficiles au prix des bassins typiques. Elle n'a été testée que sur une graine et n'est pas retenue.
- **Référence :** 0,606 dans `lstm_camels_consolidation.py` et 0,590 en moyenne ici. Les deux scripts tirent les lots d'entraînement différemment. L'écart donne une idée du bruit d'exécution.

Limites de ces essais :

- Les scores sont mesurés sur les bassins d'entraînement, sur la période 1994-1997. Ils ne disent rien de la généralisation à des bassins inconnus. Le test 1998-2014 sur les bassins retenus répond à cette question. Son résultat est présenté plus bas : le gain de validation ne s'y retrouve que très partiellement.
- Les attributs CAMELS sont calculés sur l'ensemble de la période d'observation, qui inclut les années de test. Ce n'est pas une fuite de la cible (ce ne sont pas des débits), mais c'est une information sur la période de test. Elle est courante dans la littérature et doit être signalée.
- Une division 0/0 apparaît dans la normalisation des forçages. Elle est neutralisée par `nan_to_num` et n'a pas été corrigée à la source.

### Test sur les bassins retenus, 1998-2014

Une fois le réglage des essais terminé, l'essai aux attributs statiques a été lancé sur les bassins retenus (114 bassins jamais vus à l'entraînement), avec la même configuration que la référence de test (taille cachée 128, 2000 itérations) et les mêmes trois graines. Le code est `test_attributs.py`, les résultats sont dans `resultats_test_attributs.json`. Aucun réglage n'a été fait après avoir vu ce test.

| Graine | NSE médian, référence | NSE médian, attributs | KGE médian, référence | KGE médian, attributs | Négatifs, référence | Négatifs, attributs |
|---|---|---|---|---|---|---|
| 20261229 | 0,557 | 0,567 | 0,537 | 0,527 | 18 | 13 |
| 1 | 0,587 | 0,626 | 0,544 | 0,606 | 17 | 14 |
| 2 | 0,602 | 0,586 | 0,550 | 0,550 | 10 | 11 |
| Moyenne | 0,582 | 0,593 | 0,544 | 0,561 | 15 | 13 |

Lecture :

- **Le gain de validation ne se retrouve pas en totalité sur les bassins retenus.** Sur la validation, les attributs ajoutaient environ 0,10 de NSE médian. Sur les bassins retenus, l'écart moyen est de 0,011 de NSE et de 0,017 de KGE. Il change de signe selon la graine.
- **L'écart est dans la variation entre graines.** Les trois graines vont de -0,016 à +0,039. Trois graines ne suffisent pas à établir un gain.
- **Une explication plausible.** Les attributs permettent au réseau de reconnaître chaque bassin. Sur la validation, qui porte sur les bassins d'entraînement, cette reconnaissance flatte le score. Sur des bassins jamais vus, elle n'aide qu'un peu. Ce n'est qu'une hypothèse : elle n'a pas été testée.
- **Conclusion provisoire.** Les attributs statiques améliorent peu le modèle sur des bassins jamais vus, et de façon non robuste. Le correctif ne peut pas être retenu comme acquis avant un essai sur plus de graines, ou sur un protocole qui sépare mieux les bassins.


# 11. Limites

- **Réglage limité et clos.** Le réglage porte sur une grille de quatre configurations, avec une seule graine. Il est clos depuis le 29 décembre 2026 (section 12). Les résultats d'essais postérieurs sur le même modèle seraient exploratoires.
- **Pas de comparaison à une publication.** Je n'ai pas vérifié les scores publiés pour ce jeu et ce protocole. Ne pas comparer les chiffres sans cette vérification.
- **Chiffre de 531 bassins.** Il vient du document de référence du projet. Il n'est ni confirmé ni infirmé. Le jeu CAMELS compte 671 bassins dans sa liste de métadonnées.
- **Licence des données.** Zenodo et l'UCAR ne disent pas la même chose. Le dépôt ne redistribue rien.
- **Reproduction à l'identique.** Vérifiée une fois, pour la configuration d'origine, sur la même machine. Non vérifiée sur une autre machine, ni sur macOS ou Windows.
- **Durée et mémoire.** Non mesurées.
- **Figures.** Aucune figure ou carte n'a encore été produite. Elles viendront avec les résultats d'essais.
- **Portée géographique.** Les bassins sont américains. Le test ne dit rien de l'Afrique de l'Ouest.

# 12. Journal des décisions

1. LSTM pluie-débit comme premier test : données publiques et reproductibles.
2. Test d'exemple d'abord, pour valider le pipeline sans téléchargement.
3. PyTorch installé depuis PyPI, le dépôt PyTorch étant bloqué dans l'environnement de test.
4. Téléchargement de CAMELS depuis Zenodo. Un premier téléchargement a été interrompu puis corrompu (deux écritures simultanées). Il a été refait d'un seul coup et vérifié.
5. Premier lancement CAMELS : échec de l'indexation des années bissextiles, corrigé.
6. Consolidation : réglage sur validation temporelle, puis trois graines sur le test.
7. Licence du code : MIT ou Apache-2.0 au choix ; documentation sous CC BY 4.0 ; copyright Pierre TOUNDOH.
8. Essais de correctifs sur validation (forçages complets, pondération, attributs statiques) : trois graines chacun. Les attributs statiques gagnent sur la validation, mais le test 1998-2014 ne confirme qu'un gain faible et non robuste (+0,011 de NSE médian en moyenne).
9. Clôture du réglage du LSTM. Les bassins de test ont été consultés plusieurs fois au cours de ces essais, donc aucun nouvel essai n'est lancé sur ce modèle. Tout résultat ultérieur sur le même modèle devra être présenté comme exploratoire, avec un nouveau jeu de bassins ou une nouvelle période. Décision prise le 29 décembre 2026 par Toyin.

# 13. Licence

- **Code** : au choix, MIT (`LICENSE-MIT`) ou Apache-2.0 (`LICENSE-APACHE`).
- **Documentation** : Creative Commons Attribution 4.0 International (`LICENSE-CC-BY-4.0`). Ce guide et le README sont sous cette licence.
- **Données CAMELS** : hors licence du dépôt. Elles gardent leurs conditions d'origine. Zenodo affiche CC BY 4.0 ; la page de l'UCAR renvoie à ses conditions d'utilisation.
- Textes vérifiés à la source : Apache-2.0 sur apache.org, identique au texte du miroir GitHub ; CC BY 4.0 sur creativecommons.org (`legalcode.txt`), identique mot pour mot à la copie du miroir GitHub de choosealicense. Le fichier `LICENSE-CC-BY-4.0` est la copie officielle complète.

# 14. Sources

- Zenodo, CAMELS v1.2 : https://zenodo.org/records/15529996
- Page CAMELS de l'UCAR : https://ral.ucar.edu/solutions/products/camels
- Conditions d'utilisation de l'UCAR : https://www.ucar.edu/terms-of-use
- Dépôt du test : https://github.com/torrent2050/geoai-pluie-debit
- Newman et al. (2015) : doi:10.5194/hess-19-209-2015
- Addor et al. (2017) : doi:10.5194/hess-2017-169
- Kratzert et al. (2018), *HESS* 22, 6005 : doi:10.5194/hess-22-6005-2018
- Kratzert et al. (2019), *HESS* 23, 5089 (EA-LSTM) : doi:10.5194/hess-23-5089-2019
- Gupta et al. (2009), métrique KGE : « Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling », *Journal of Hydrology* 377, 80-91, doi:10.1016/j.jhydrol.2009.08.003 (auteurs : Gupta, Kling, Yilmaz, Martinez ; vérifié sur la fiche de publication de l'université de Vienne, BOKU, qui donne ce DOI. La page de l'éditeur elle-même n'a pas pu être lue.).
