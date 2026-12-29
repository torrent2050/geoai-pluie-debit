# Provenance des données

## Données d'exemple (test 1)
Générées par `donnees_exemple.py`, graine 20261229. Aucune donnée externe. Empreinte SHA-256 des débits : `cd6739d4c99ded1f70c3e42167315e6875c9aa31e7b7b324f930b0a4c0cae52e`.

## CAMELS v1.2 (test 2)
- Source : Zenodo, record 15529996, DOI 10.5065/D6MW2F4D (même DOI que la page UCAR). Téléchargé le 29 décembre 2026.
- Fichier lu par le script : `basin_timeseries_v1p2_metForcing_obsFlow.zip` seul (les attributs proviennent de `basin_metadata/basin_physical_characteristics.txt` à l'intérieur de l'archive). Les fichiers `camels_clim.txt`, `camels_soil.txt`, `camels_topo.txt` et `camels_vege.txt` sont lus uniquement par l'essai `attributs` de `experiences_correctifs.py`. `camels_hydro.txt` n'est pas utilisé, car il contient des indices calculés à partir du débit. `camels_attributes_v2.0.xlsx` n'est pas utilisé. Empreintes dans `PROVENANCE_SHA256.txt`. Empreintes dans `PROVENANCE_SHA256.txt`.
- Licence affichée par Zenodo : CC BY 4.0. La page UCAR indique « License Required » et renvoie aux conditions de l'UCAR. Les deux sources ne concordent pas. L'utilisateur a accepté les conditions UCAR pour le téléchargement.
- Citations à donner : Newman et al. 2015 (HESS 19, 209-223, doi:10.5194/hess-19-209-2015) pour les séries ; Addor et al. 2017 (doi:10.5194/hess-2017-169) pour les attributs. Ces deux références figurent dans le readme.txt du dépôt Zenodo.
- Aucune donnée CAMELS n'est dans ce dépôt. Pour reproduire, télécharger l'archive depuis Zenodo et définir `CAMELS_DIR`.

## Ce qui n'est pas vérifié
- Le chiffre de 531 bassins du document de référence.
