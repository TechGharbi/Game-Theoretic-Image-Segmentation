---
title: "Segmentation d'images par théorie des jeux (ensembles dominants)"
---

## 1. Problème

On veut partitionner une image en régions cohérentes (objet, herbe, ciel…) **sans apprentissage**.
Formellement, à partir d'une image $I$, on cherche une application qui attribue à chaque pixel une étiquette
de région, de sorte que les pixels d'une même région se ressemblent et que ceux de régions différentes se distinguent.
La qualité est mesurée par comparaison avec des segmentations tracées par des humains (BSDS500).

## 2. Modèle de jeu

L'image est découpée en $n$ superpixels. On définit un jeu symétrique à deux joueurs :

- **Joueurs :** deux joueurs anonymes.
- **Stratégies pures :** chaque joueur choisit un superpixel $i \in \{1,\dots,n\}$.
- **Gain :** $A_{ij}=\exp(-\|f_i-f_j\|^2/\sigma^2)$ si $i\neq j$, et $A_{ii}=0$. Le vecteur $f_i$ contient la couleur LAB,
  la position (poids $w_{pos}$) et le contraste local (poids $w_{tex}$).
- **Stratégie mixte :** $x$ dans le simplexe $\Delta=\{x\ge 0,\ \sum_i x_i=1\}$. Le poids $x_i$ mesure l'appartenance du superpixel $i$ au groupe.

Comme $A=A^T$, le jeu est **doublement symétrique** : les deux joueurs reçoivent toujours le même gain (jeu d'intérêt commun).

- Un état $x$ est un **équilibre de Nash symétrique** si $(Ax)_i \le x^TAx$ pour tout $i$.
- $x$ est une **stratégie évolutionnairement stable (ESS)** si, de plus, pour toute meilleure réponse $y\neq x$, on a $x^TAy > y^TAy$.

Pour un jeu doublement symétrique, les ESS sont les maxima locaux stricts de la cohésion $x^TAx$ sur $\Delta$.
Sous une condition de non-dégénérescence, ils correspondent aux **ensembles dominants** (Pavan et Pelillo, 2007) :
des groupes à forte similarité interne et faible similarité avec l'extérieur. Le support de $x$ donne une région.

## 3. Méthodologie

1. **Superpixels :** SLIC (environ 300 morceaux, compacité 10).
2. **Descripteurs :** moyenne, sur chaque superpixel, de la couleur LAB, de la position et du gradient de Sobel de la luminance.
3. **Matrice de gains** $A$.
4. **Recherche d'un équilibre** depuis le barycentre du simplexe.
5. **Épluchage :** le support trouvé forme un groupe, on le retire et on recommence (au plus $K$ groupes).
   Les superpixels restants rejoignent le groupe le plus similaire.

Deux dynamiques sont comparées :

- **Réplicateurs :** $x_i \leftarrow x_i\,(Ax)_i/(x^TAx)$, au plus 1000 itérations.
- **Infection-immunisation** (Rota Bulò et al., 2011) : à chaque étape, on renforce la meilleure stratégie
  « infectante » ou on affaiblit la pire stratégie jouée. Elle annule exactement les stratégies perdantes,
  sans seuil arbitraire (tolérance $10^{-6}$, au plus 5000 itérations). C'est elle qui sert à la segmentation.

## 4. Protocole expérimental

- **Données :** BSDS500. Paramètres choisis sur les 100 images *val*, évaluation sur les 200 images *test*.
- **Références :** K-means et Normalized Cut (clustering spectral), sur les mêmes superpixels.
- **Grille :** $\sigma\in\{0{,}7;\ 1{,}5;\ 2{,}5\}$, $w_{pos}\in\{0{,}3;\ 0{,}6;\ 1\}$, $w_{tex}\in\{0;\ 2;\ 5\}$, $K\in\{3;\ 5;\ 8\}$.
  K-means n'a pas de paramètre $\sigma$. Le critère de choix est l'ARI.
- **Mesures**, moyennées sur les annotateurs humains :
  - **ARI** (Adjusted Rand Index) : accord sur les paires de pixels, corrigé du hasard (1 = identique, 0 ≈ hasard). Plus haut = mieux.
  - **VI** (Variation of Information) : $H(S\mid G)+H(G\mid S)$, l'information qui sépare la segmentation $S$ de la référence $G$. Plus bas = mieux.
  - **Covering** : $\frac1N\sum_{R\in G}|R|\max_{R'\in S} IoU(R,R')$. Plus haut = mieux.

## 5. Résultats

### Paramètres retenus (sur *val*)

| Méthode | $\sigma$ | $w_{pos}$ | $w_{tex}$ | $K$ | ARI (*val*) |
|---|---|---|---|---|---|
| Dominant Sets | 1,5 | 0,3 | 5 | 8 | 0,323 |
| K-means | – | 0,6 | 5 | 5 | 0,321 |
| Normalized Cut | 2,5 | 0,3 | 2 | 5 | 0,340 |

![Effet de sigma et du poids de la texture (val)](results/parametres.png)

### Comparaison sur *test*

| Méthode | ARI | VI | Covering |
|---|---|---|---|
| Dominant Sets | **0,344** | 2,601 | **0,442** |
| K-means | 0,335 | **2,488** | 0,411 |
| Normalized Cut | 0,336 | 2,493 | 0,415 |

| Dominant Sets contre | Écart d'ARI | Victoires / défaites | p (Wilcoxon) |
|---|---|---|---|
| K-means | +0,009 | 108 / 92 | 0,28 |
| Normalized Cut | +0,008 | 100 / 100 | 0,33 |

Les écarts d'ARI **ne sont pas statistiquement significatifs** (p > 0,05). La significativité n'a pas été testée pour VI et Covering.

![Comparaison des ARI](results/comparaison.png)

### Étude de l'équilibre (première extraction, moyenne sur *test*)

| Dynamique | Cohésion | Écart de Nash $\max_i(Ax)_i - x^TAx$ | Taille du support ($x_i>0$) |
|---|---|---|---|
| Réplicateurs | 0,9736 | 1,3e-3 | 219 |
| Infection-immunisation | 0,9742 | 1,4e-6 | 91 |

![Convergence](results/equilibre.png)

### Exemples qualitatifs

![Deux meilleurs et deux pires cas pour Dominant Sets](results/exemples.png)

## 6. Analyse et limites

- Dominant Sets a le meilleur Covering et le meilleur ARI moyen (de peu), mais la moins bonne VI :
  aucune méthode ne domine sur toutes les mesures.
- Dominant Sets utilise jusqu'à 8 groupes contre 5 pour les références, ce qui peut expliquer une partie de l'écart de VI (hypothèse non testée).
- Normalized Cut est le meilleur sur *val* mais pas sur *test* : les trois méthodes sont très proches.
- Les réplicateurs restent plus loin de l'équilibre et ne mettent pas les stratégies perdantes exactement à zéro :
  lire une région dans leurs poids demande un seuil, qui est un choix fragile.
- **Limites :** descripteurs simples ; régions non forcément connexes ; rattachement heuristique des restes ;
  plusieurs paramètres retenus sont au bord de la grille ($K$, $w_{pos}$, $w_{tex}$), donc une grille plus large pourrait les améliorer.

## 7. Conclusion et perspectives

Le modèle de jeu fournit une segmentation non supervisée, interprétable en termes d'équilibres, avec des performances
comparables à celles de K-means et de Normalized Cut. Perspectives : descripteurs de texture plus riches,
contrainte de connexité, élargissement de la grille.

## Références

- M. Pavan et M. Pelillo, *Dominant sets and pairwise clustering*, IEEE TPAMI, 2007.
- S. Rota Bulò, M. Pelillo et I. M. Bomze, *Graph-based quadratic optimization: a fast evolutionary approach*, CVIU, 2011.
- P. Arbeláez, M. Maire, C. Fowlkes et J. Malik, *Contour detection and hierarchical image segmentation*, IEEE TPAMI, 2011.
