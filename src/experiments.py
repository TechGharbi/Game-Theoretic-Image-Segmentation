"""Réglage sur val (100 images), évaluation finale sur test (200 images).

Usage : python src/experiments.py --data <dossier BSDS500/data>
Le réglage est reprenable : les lignes déjà dans results/grille_val.csv sont sautées.
"""
import argparse, itertools, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from skimage import segmentation

sys.path.insert(0, str(Path(__file__).parent))
from dsseg import *

SIGMAS = [0.7, 1.5, 2.5]
W_POS = [0.3, 0.6, 1.0]
W_TEX = [0, 2, 5]
KS = [3, 5, 8]
NAMES = {"ds": "Dominant Sets", "km": "K-means", "nc": "Normalized Cut"}


def segment(method, F, sigma, w_pos, w_tex, k):
    Fw = weight(F, w_pos, w_tex)
    if method == "km":
        return kmeans(Fw, int(k))
    fn = dominant_sets if method == "ds" else ncut
    return fn(affinity(Fw, sigma), int(k))


def split(root, name):
    for p in sorted((root / "images" / name).glob("*.jpg")):
        img, truths = load(p, root / "groundTruth" / name / (p.stem + ".mat"))
        sp, F = superpixels(img)
        yield p.stem, img, sp, F, truths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default=Path("results"), type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)

    # 1. réglage, avec le même protocole pour les trois méthodes
    gpath = args.out / "grille_val.csv"
    grid = pd.read_csv(gpath) if gpath.exists() else pd.DataFrame(
        columns=["method", "sigma", "w_pos", "w_tex", "k", "ARI", "VI", "Covering"])
    done = {(r.method, float(r.sigma), float(r.w_pos), float(r.w_tex), int(r.k))
            for r in grid.itertuples()}
    todo = [(m, float(s), float(p), float(t), k)
            for m in NAMES for s, p, t, k in itertools.product(
                SIGMAS if m != "km" else [0], W_POS, W_TEX, KS)]
    todo = [c for c in todo if c not in done]
    if todo:
        val = list(split(args.data, "val"))
        for cfg in todo:
            m, s, p, t, k = cfg
            r = np.mean([metrics(segment(m, F, s, p, t, k)[sp], g)
                         for _, _, sp, F, g in val], axis=0)
            with open(gpath, "a") as f:
                if f.tell() == 0:
                    f.write(",".join(grid.columns) + "\n")
                f.write(",".join(map(str, [*cfg, *r])) + "\n")
        grid = pd.read_csv(gpath)
    best = {m: grid.loc[grid[grid.method == m].ARI.idxmax()] for m in NAMES}
    pd.DataFrame(best).T.to_csv(args.out / "meilleurs_parametres.csv", index=False)

    # 2. évaluation sur test
    rows, keep = [], {}
    for name, img, sp, F, g in split(args.data, "test"):
        for m, b in best.items():
            seg = segment(m, F, b.sigma, b.w_pos, b.w_tex, b.k)[sp]
            rows.append((name, m, *metrics(seg, g)))
            keep[name, m] = seg
        keep[name, "img"], keep[name, "gt"] = img, g[0]
    res = pd.DataFrame(rows, columns=["image", "method", "ARI", "VI", "Covering"])
    res.to_csv(args.out / "resultats_test.csv", index=False)

    summary = res.groupby("method")[["ARI", "VI", "Covering"]].mean().loc[list(NAMES)]
    summary.rename(index=NAMES).to_csv(args.out / "tableau_resume.csv")
    print(summary.round(3))

    ari = res.pivot(index="image", columns="method", values="ARI")
    stats = []
    for other in ["km", "nc"]:
        d = ari.ds - ari[other]
        stats.append((NAMES[other], d.mean(), int((d > 0).sum()), int((d < 0).sum()),
                      wilcoxon(d).pvalue))
    stats = pd.DataFrame(stats, columns=["contre", "ecart_ARI", "victoires", "defaites", "p_wilcoxon"])
    stats.to_csv(args.out / "tests_statistiques.csv", index=False)
    print(stats)

    # 3. vérification de l'équilibre sur les images de test
    b = best["ds"]
    checks = []
    for name, img, sp, F, g in split(args.data, "test"):
        A = affinity(weight(F, b.w_pos, b.w_tex), b.sigma)
        for algo, fn in [("replicateurs", replicator), ("infection-immunisation", inimdyn)]:
            x = fn(A)
            checks.append((algo, x @ A @ x, nash_gap(A, x), int((x > 0).sum())))
    checks = pd.DataFrame(checks, columns=["dynamique", "cohesion", "ecart_Nash", "support"])
    eq = checks.groupby("dynamique").mean()
    eq.to_csv(args.out / "equilibre.csv")
    print(eq)

    # 4. figures
    hist = {"replicateurs": [], "infection-immunisation": []}
    name = ari.index[0]
    sp, F = superpixels(keep[name, "img"])
    A = affinity(weight(F, b.w_pos, b.w_tex), b.sigma)
    replicator(A, history=hist["replicateurs"])
    inimdyn(A, history=hist["infection-immunisation"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for label, h in hist.items():
        h = np.array(h)
        ax[0].plot(h[:, 0], label=label)
        ax[1].semilogy(np.maximum(h[:, 1], 1e-12), label=label)
    ax[0].set(title="Cohésion x'Ax", xlabel="itération")
    ax[1].set(title="Écart à l'équilibre de Nash", xlabel="itération")
    ax[0].legend()
    plt.tight_layout(); plt.savefig(args.out / "equilibre.png", dpi=130); plt.close()

    order = ari.ds.sort_values(ascending=False).index
    picks = list(order[:2]) + list(order[-2:])
    fig, ax = plt.subplots(4, 5, figsize=(17, 12))
    for row, name in zip(ax, picks):
        img = keep[name, "img"]
        views = [(img, name), (keep[name, "gt"], "Humain")] + [
            (keep[name, m], f"{NAMES[m]} : {ari.loc[name, m]:.2f}") for m in NAMES]
        for i, (axis, (v, title)) in enumerate(zip(row, views)):
            if i:
                v = segmentation.mark_boundaries(img, v, color=(1, 0, 0), mode="thick")
            axis.imshow(v); axis.set_title(title); axis.axis("off")
    plt.tight_layout(); plt.savefig(args.out / "exemples.png", dpi=100); plt.close()


if __name__ == "__main__":
    main()
