# Game-Theoretic Image Segmentation Using Dominant Sets

Segmentation d'images non supervisée vue comme un jeu évolutionnaire : les superpixels sont les stratégies,
leur similarité est le gain, et les équilibres stables (ensembles dominants) sont les régions.
Comparaison avec K-means et Normalized Cut sur BSDS500.

## Structure

    src/dsseg.py              superpixels, jeu, dynamiques, références, métriques
    src/experiments.py        réglage sur val, évaluation sur test, résultats
    projet3_TJ_final.ipynb    version pas à pas, commentée, avec toutes les figures
    results/                  tableaux (CSV) et figures (PNG)
    rapport.md                rapport du projet

## Installation

    pip install -r requirements.txt
    git clone https://github.com/BIDS/BSDS500

Les données ne sont pas incluses dans ce dépôt. La commande crée le dossier `BSDS500/` à la racine.

## Exécution

Au choix, depuis la racine du projet :

- **Notebook :** ouvrir `projet3_TJ_final.ipynb` (`jupyter notebook`), puis *Run All*.
- **Script :** `python src/experiments.py --data BSDS500/BSDS500/data`

Le script ne produit pas `comparaison.png` ni `parametres.png` : ces deux figures viennent du notebook.

La recherche des paramètres (environ 30 min sur CPU) est reprise depuis `results/grille_val.csv`.
Supprimer ce fichier pour tout recalculer, notamment après une modification du code.

## Résultats (200 images test)

| Méthode | ARI ↑ | VI ↓ | Covering ↑ |
|---|---|---|---|
| Dominant Sets | **0,344** | 2,601 | **0,442** |
| K-means | 0,335 | **2,488** | 0,411 |
| Normalized Cut | 0,336 | 2,493 | 0,415 |

Les écarts d'ARI ne sont pas statistiquement significatifs (Wilcoxon, p > 0,05).
