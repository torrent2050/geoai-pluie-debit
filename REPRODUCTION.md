# Reproduire le test LSTM pluie-débit, de zéro

Ce guide suit le dépôt public `torrent2050/geoai-pluie-debit`. Il indique ce qui a été vérifié et ce qui ne l'a pas été.

## 1. Ce qu'il faut avant de commencer

- Python 3.13 (version utilisée : 3.13.18). Je n'ai pas vérifié d'autres versions.
- Environ 4 Go d'espace disque pour l'archive CAMELS, plus l'environnement Python.
- Un compte Zenodo n'est pas nécessaire pour télécharger. Il faut en revanche lire les conditions d'utilisation et les accepter soi-même.
- Matériel utilisé : CPU Linux, 4 threads, 15 Go de RAM, pas de GPU. Je n'ai pas mesuré la durée d'exécution de chaque script.

## 2. Données : deux sources, deux licences

**Test d'exemple :** aucune donnée à télécharger. Le script génère les données.

**CAMELS v1.2 :** le test réel utilise un seul fichier.

- Fichier : `basin_timeseries_v1p2_metForcing_obsFlow.zip`, 3 406 626 583 octets.
- Source : [Zenodo, record 15529996](https://zenodo.org/records/15529996), DOI 10.5065/D6MW2F4D.
- Lien direct vérifié : `https://zenodo.org/records/15529996/files/basin_timeseries_v1p2_metForcing_obsFlow.zip?download=1`
- Empreinte SHA-256 attendue : `bb90fca29a5bab8f0b300787a5ab5a669a366f40ba95b6877b631a81133f7e5d` (dans `PROVENANCE_SHA256.txt`).

**Licences.** Zenodo affiche CC BY 4.0. La [page CAMELS de l'UCAR](https://ral.ucar.edu/solutions/products/camels) affiche « License Required » et renvoie à ses [conditions d'utilisation](https://www.ucar.edu/terms-of-use). Les deux ne concordent pas. Lisez les deux avant de télécharger, et acceptez les conditions qui vous concernent. Le dépôt ne contient aucune donnée CAMELS, et la licence MIT du code ne couvre pas les données.

Ne redistribuez pas l'archive.

## 3. Environnement

```
git clone https://github.com/torrent2050/geoai-pluie-debit
cd geoai-pluie-debit
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` fixe `torch==2.16.0` et `numpy==2.5.3`. Ce sont les versions utilisées. Sur Linux, pip installe le build PyPI par défaut, qui peut être un build CUDA. Le test s'exécute sur CPU dans les deux cas. **Non vérifié :** l'installation sur macOS et Windows, et le comportement avec un build CPU seul.

## 4. Test d'exemple (données synthétiques)

```
python donnees_exemple.py
```

Résultat attendu : `40 bassins, 3650 jours chacun` puis l'empreinte `cd6739d4c99ded1f70c3e42167315e6875c9aa31e7b7b324f930b0a4c0cae52e`. C'est une vérification que les données sont identiques. Je l'ai relancée et elle correspond.

```
python lstm_pluie_debit.py
```

Résultat attendu, lancement de référence : NSE médian 0,967 et KGE médian 0,945 pour le LSTM ; NSE médian -0,782 et KGE médian 0,026 pour la baseline. Le fichier `resultats_exemple.json` est écrit dans le dossier courant.

## 5. Test CAMELS

Mettez l'archive dans un dossier, puis indiquez ce dossier à la variable `CAMELS_DIR`. **Attention :** si vous ne la définissez pas, le script cherche dans `/tmp/camels`.

```
mkdir -p ~/donnees/camels
mv basin_timeseries_v1p2_metForcing_obsFlow.zip ~/donnees/camels/
sha256sum ~/donnees/camels/basin_timeseries_v1p2_metForcing_obsFlow.zip   # doit correspondre à l'empreinte de la section 2
CAMELS_DIR=~/donnees/camels python lstm_camels.py
```

Le script lit l'archive sans l'extraire. Il n'y a rien à décompresser.

Résultat attendu, lancement de référence :

| Modèle | NSE médian | KGE médian |
|---|---|---|
| LSTM | 0,544 | 0,507 |
| Baseline | -0,208 | -0,442 |

Avec 571 bassins retenus après exclusion : 457 pour l'entraînement, 114 pour le test. Le fichier `resultats_camels.json` est écrit dans le dossier courant.

Pour les essais de correctifs (section 10 du guide), lancez `experiences_correctifs.py` avec un essai (`reference`, `forcages`, `ponderation`, `attributs`) et une graine dans `GRAINE`. Pour l'essai `attributs`, le dossier `CAMELS_DIR` doit aussi contenir `camels_clim.txt`, `camels_soil.txt`, `camels_topo.txt` et `camels_vege.txt`, téléchargés depuis le même dépôt Zenodo. Leurs empreintes sont dans `PROVENANCE_SHA256.txt`. Les résultats s'ajoutent à `experiences.json`, dans le dossier courant.

```
GRAINE=1 CAMELS_DIR=~/donnees/camels python experiences_correctifs.py attributs
```

Un second lancement de la même configuration, dans `lstm_camels_consolidation.py`, a redonné exactement ces scores sur la même machine. **Non vérifié :** que votre machine reproduit ces chiffres à l'identique. Les graines sont fixées, mais je n'ai testé la reproductibilité que sur une machine.

## 6. Erreurs rencontrées pendant la mise en place

Ces erreurs ont été rencontrées dans cet ordre. Si vous retrouvez l'une d'elles, la section donne la cause et la correction.

1. **PyTorch depuis le site officiel bloqué.** Le dépôt `download.pytorch.org` a été refusé par le proxy. Correction : installer depuis PyPI, comme dans `requirements.txt`.
2. **Téléchargement CAMELS corrompu.** Une première tentative a été coupée par une limite de temps de 25 minutes, à 3,03 Go. Une reprise lancée pendant que le premier processus écrivait encore a produit un fichier plus gros que le serveur (3 497 049 879 octets contre 3 406 626 583), et `unzip -t` a signalé des erreurs. Correction : supprimer le fichier, puis relancer un seul téléchargement, sans second processus sur le même fichier. Vérifiez la taille et l'empreinte SHA-256 avant d'ouvrir l'archive.
3. **Erreur d'indexation des années bissextiles.** Le premier lancement CAMELS s'est arrêté avec `IndexError: index 365 is out of bounds`. Cause : le 366e jour des années bissextiles dépassait l'index de la climatologie. Correction : ramener ce jour sur l'index 364, comme dans la version actuelle de `lstm_camels.py`.
4. **Erreur `FileNotFoundError` dans torch au lancement.** Le script lancé depuis le dossier du projet a échoué pendant l'import de torch, avec un `FileNotFoundError` sur `abspath`. **Cause non identifiée.** Le 29 décembre 2026, l'import de torch (2.16.0+cu132) a réussi depuis le dossier du projet, depuis le dossier de travail des données et depuis le dossier des scripts. Je n'ai pas retrouvé l'erreur, et le message d'origine n'a pas été conservé dans un journal. Je n'ai donc pas pu vérifier la cause. Si vous voyez la même erreur, relevez le message complet et la version de torch, puis lancez depuis un autre dossier en donnant le chemin complet du script.
5. **Avertissement `requires_grad`.** Un avertissement de PyTorch sur `float(loss)` apparaît dans `lstm_pluie_debit.py`. Il est sans effet sur les résultats, et il n'est pas corrigé dans ce fichier. `lstm_camels.py` utilise `float(loss.detach())` et n'a pas cet avertissement.

## 7. Ce qui n'est pas vérifié

- La reproduction à l'identique des scores, sur une autre machine ou un autre lancement.
- Le fonctionnement sur macOS et Windows.
- La durée d'exécution et la consommation mémoire de `lstm_camels.py`. Je n'ai pas mesuré.
- La comparaison avec des scores publiés sur CAMELS. Je n'ai pas vérifié de chiffre publié pour ce protocole.
- Le chiffre de 531 bassins du document de référence du projet. Il n'est ni confirmé ni infirmé.
- La cohérence des conditions UCAR et de la licence CC BY 4.0 de Zenodo. Je signale seulement qu'elles ne concordent pas.

## 8. Protocole, pour comprendre les chiffres

- Validation par bassins retenus : 80 % des bassins pour l'entraînement, 20 % retenus. Les bassins retenus ne servent ni à l'entraînement, ni à la normalisation, ni à la baseline.
- Calendrier : entraînement 1980-1997, test 1998-2014.
- Exclusion : plus de 5 % de données manquantes sur 1980-2014 (100 bassins sur 671).
- Métriques : NSE et KGE (Gupta et al., 2009), médianes sur les bassins retenus.
- Ce n'est pas une validation croisée spatiale au sens de l'autocorrélation.

## Sources

- [Zenodo, CAMELS v1.2](https://zenodo.org/records/15529996)
- [Page CAMELS de l'UCAR](https://ral.ucar.edu/solutions/products/camels)
- [Conditions d'utilisation de l'UCAR](https://www.ucar.edu/terms-of-use)
- [Dépôt du test](https://github.com/torrent2050/geoai-pluie-debit)
- Newman et al. (2015), HESS 19, 209-223, doi:10.5194/hess-19-209-2015
- Addor et al. (2017), doi:10.5194/hess-2017-169
