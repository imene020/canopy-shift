"""Train on 2020 summer tiles, test on two new acquisitions, compare adaptation strategies (3 seeds).
Writes results/results.json, results/iou.png and results/examples.png."""
import json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from canopy.synth import dataset
from canopy.train import train, predict, iou, calib_ece
from canopy.adapt import hist_match, adabn, finetune

SEEDS = [0, 1, 2]
TARGETS = ["2023_spring_B", "2017_autumn_C"]
METHODS = ["source only", "histogram matching", "AdaBN (no labels)", "augmentation",
           "augmentation + AdaBN", "fine-tune, 5 labelled tiles"]


def main():
    os.makedirs("results", exist_ok=True)
    t0 = time.time()
    res = {d: {m: [] for m in METHODS} for d in ["2020_summer_A"] + TARGETS}
    ece = {d: {m: [] for m in METHODS} for d in ["2020_summer_A"] + TARGETS}
    for s in SEEDS:
        X, Y = dataset("2020_summer_A", 400, 100 + s)
        m0 = train(X, Y, epochs=8, seed=s); m1 = train(X, Y, epochs=8, aug=True, seed=s)
        Xs, Ys = dataset("2020_summer_A", 100, 900 + s)
        for m, mod in [("source only", m0), ("augmentation", m1)]:
            P = predict(mod, Xs); res["2020_summer_A"][m].append(iou(P, Ys)); ece["2020_summer_A"][m].append(calib_ece(P, Ys))
        for d in TARGETS:
            Xt, Yt = dataset(d, 100, 500 + s); Xu, _ = dataset(d, 100, 700 + s); Xk, Yk = dataset(d, 5, 300 + s)
            preds = {"source only": predict(m0, Xt),
                     "histogram matching": predict(m0, hist_match(Xt, X[:50])),
                     "AdaBN (no labels)": predict(adabn(m0, Xu), Xt),
                     "augmentation": predict(m1, Xt),
                     "augmentation + AdaBN": predict(adabn(m1, Xu), Xt),
                     "fine-tune, 5 labelled tiles": predict(finetune(m0, Xk, Yk, seed=s), Xt)}
            for m, P in preds.items():
                res[d][m].append(iou(P, Yt)); ece[d][m].append(calib_ece(P, Yt))
        print("seed", s, "done", round(time.time() - t0), "s")
    summ = {d: {m: {"IoU": round(float(np.mean(v)), 3), "IoU_sd": round(float(np.std(v)), 3),
                    "ECE": round(float(np.mean(ece[d][m])), 3)}
                for m, v in res[d].items() if v} for d in res}
    json.dump({"seeds": SEEDS, "train_tiles": 400, "test_tiles": 100, "results": summ,
               "runtime_s": round(time.time() - t0)}, open("results/results.json", "w"), indent=2)
    for d, r in summ.items():
        print(d); [print("  ", m, r[m]) for m in r]

    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.38; x = np.arange(len(METHODS))
    for k, (d, c) in enumerate(zip(TARGETS, ["#2471a3", "#c0392b"])):
        ax.bar(x + (k - 0.5) * w, [summ[d][m]["IoU"] for m in METHODS], w,
               yerr=[summ[d][m]["IoU_sd"] for m in METHODS], color=c, label=d)
    ax.axhline(summ["2020_summer_A"]["source only"]["IoU"], ls="--", c="k", lw=1, label="same-date test")
    ax.set_xticks(x, METHODS, rotation=15, fontsize=8); ax.set_ylabel("canopy IoU"); ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("results/iou.png", dpi=150)

    X, Y = dataset("2020_summer_A", 400, 100); m0 = train(X, Y, epochs=8, seed=0)
    fig, ax = plt.subplots(3, 4, figsize=(10, 7.5))
    for r, d in enumerate(["2020_summer_A"] + TARGETS):
        Xt, Yt = dataset(d, 1, 42); Xk, Yk = dataset(d, 5, 300)
        mm = m0 if r == 0 else finetune(m0, Xk, Yk)
        for c, (img, t) in enumerate([(Xt[0].transpose(1, 2, 0), d), (Yt[0], "true canopy"),
                                      (predict(m0, Xt)[0] > .5, "source model"), (predict(mm, Xt)[0] > .5, "after 5-tile fine-tune" if r else "")]):
            ax[r, c].imshow(img); ax[r, c].set_title(t, fontsize=8); ax[r, c].axis("off")
    fig.tight_layout(); fig.savefig("results/examples.png", dpi=110)


if __name__ == "__main__":
    main()
