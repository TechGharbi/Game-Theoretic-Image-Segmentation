"""Segmentation d'images par ensembles dominants (Pavan & Pelillo, 2007)."""
import numpy as np
from scipy.io import loadmat
from skimage import io, color, segmentation, filters
from sklearn.cluster import KMeans, SpectralClustering


# ---------------------------------------------------------------- joueurs
def superpixels(img, n_segments=300):
    """SLIC puis descripteur brut [L, a, b, y, x, contraste local] par superpixel."""
    sp = segmentation.slic(img, n_segments=n_segments, compactness=10, start_label=0)
    sp = np.unique(sp, return_inverse=True)[1].reshape(sp.shape)
    lab = color.rgb2lab(img) / 100
    grad = filters.sobel(lab[..., 0])                      # texture simple
    yy, xx = np.mgrid[:sp.shape[0], :sp.shape[1]] / max(sp.shape)
    data = np.dstack([lab, yy, xx, grad])
    n = sp.max() + 1
    count = np.bincount(sp.ravel(), minlength=n)
    F = np.stack([np.bincount(sp.ravel(), data[..., c].ravel(), n) / count
                  for c in range(data.shape[2])], axis=1)
    return sp, F


def weight(F, w_pos, w_tex):
    return F * np.array([1, 1, 1, w_pos, w_pos, w_tex])


def affinity(F, sigma):
    """Matrice de gains A_ij = exp(-||f_i - f_j||^2 / sigma^2), A_ii = 0."""
    d2 = ((F[:, None] - F[None]) ** 2).sum(-1)
    A = np.exp(-d2 / sigma ** 2)
    np.fill_diagonal(A, 0)
    return A


# ------------------------------------------------------------------- jeu
def nash_gap(A, x):
    """max_i (Ax)_i - x'Ax : vaut 0 exactement à un équilibre de Nash symétrique."""
    Ax = A @ x
    return float(Ax.max() - x @ Ax)


def replicator(A, iters=1000, tol=1e-12, history=None):
    """Dynamique des réplicateurs discrète, depuis le barycentre du simplexe."""
    x = np.full(len(A), 1 / len(A))
    for _ in range(iters):
        Ax = A @ x
        val = x @ Ax
        if history is not None:
            history.append((val, Ax.max() - val))
        if val <= 1e-12:
            break
        new = x * Ax / val
        done = np.abs(new - x).sum() < tol
        x = new
        if done:
            break
    return x


def inimdyn(A, iters=5000, tol=1e-6, history=None):
    """Infection-immunization (Rota Bulò et al., 2011).

    Converge vers un équilibre de Nash et annule exactement les stratégies
    perdantes : aucun seuil arbitraire n'est nécessaire pour lire le support.
    """
    n = len(A)
    x = np.full(n, 1 / n)
    Ax = A @ x
    for _ in range(iters):
        val = x @ Ax
        r = Ax - val                                   # avantage de chaque stratégie pure
        i = int(r.argmax())                            # meilleure "infection"
        weak = np.where(x > 0, r, np.inf)
        j = int(weak.argmin())                         # pire stratégie encore jouée
        gap = max(r[i], -weak[j])
        if history is not None:
            history.append((val, max(r[i], 0)))
        if gap < tol:
            break
        if r[i] >= -weak[j]:                           # infection
            k, mu = i, 1.0
        else:                                          # immunisation
            k, mu = j, x[j] / (x[j] - 1)
        slope = mu * r[k]                              # d'Ax > 0
        curv = mu ** 2 * (A[k, k] - 2 * Ax[k] + val)   # d'Ad
        step = 1.0 if curv >= 0 else min(1.0, -slope / curv)
        d = -mu * x
        d[k] += mu
        x = x + step * d
        x[x < 1e-12] = 0
        x /= x.sum()
        Ax = A @ x
    return x


def dominant_sets(A, max_k):
    """Épluchage : extraire un ensemble dominant, le retirer, recommencer."""
    labels = np.full(len(A), -1)
    for k in range(max_k):
        rest = np.flatnonzero(labels < 0)
        if len(rest) == 0:
            break
        x = inimdyn(A[np.ix_(rest, rest)])
        labels[rest[x > 0]] = k
    rest = np.flatnonzero(labels < 0)
    if len(rest):                                      # rattachement des restes
        found = np.unique(labels[labels >= 0])
        score = np.stack([A[np.ix_(rest, np.flatnonzero(labels == k))].mean(1)
                          for k in found], 1)
        labels[rest] = found[score.argmax(1)]
    return labels


# ------------------------------------------------------------- références
def kmeans(F, k):
    return KMeans(k, n_init=10, random_state=0).fit_predict(F)


def ncut(A, k):
    return SpectralClustering(k, affinity="precomputed", random_state=0).fit_predict(A + 1e-9)


# ------------------------------------------------------------- évaluation
def load(img_path, gt_path):
    img = io.imread(img_path)
    g = loadmat(gt_path)["groundTruth"]
    return img, [g[0, i]["Segmentation"][0, 0] for i in range(g.shape[1])]


def metrics(seg, truths):
    """(ARI, VI, Covering) moyennés sur les annotateurs. VI : plus bas = mieux."""
    out = []
    for t in truths:
        _, s = np.unique(seg, return_inverse=True)
        _, g = np.unique(t, return_inverse=True)
        s, g = s.ravel(), g.ravel()
        C = np.bincount(g * (s.max() + 1) + s, minlength=(g.max() + 1) * (s.max() + 1))
        C = C.reshape(g.max() + 1, s.max() + 1).astype(float)
        N = C.sum()
        a, b = C.sum(1), C.sum(0)
        pairs = lambda v: (v * (v - 1) / 2).sum()
        expected = pairs(a) * pairs(b) / (N * (N - 1) / 2)
        maxi = (pairs(a) + pairs(b)) / 2
        ari = (pairs(C) - expected) / (maxi - expected) if maxi != expected else 1.0
        H = lambda v: -(v[v > 0] / N * np.log2(v[v > 0] / N)).sum()
        vi = 2 * H(C.ravel()) - H(a) - H(b)
        iou = C / (a[:, None] + b[None] - C)
        cover = (a * iou.max(1)).sum() / N
        out.append((ari, vi, cover))
    return np.mean(out, axis=0)
