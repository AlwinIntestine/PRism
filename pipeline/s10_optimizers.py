"""s10 - Optimizers and loss functions, compared on a real PRISM task (PyTorch, NOT deployed).

What this script does
---------------------
The syllabus lists optimizers (SGD, mini-batch SGD, momentum, Adagrad, RMSprop, Adadelta, Adam) and
loss functions (binary cross-entropy, hinge, MSE, ...). scikit-learn's MLPClassifier only offers SGD
(+momentum) and Adam, so this script uses PyTorch (the brief allows torch only here) to train a small
multilayer perceptron on a real question from the project:

    "Will an OUTSIDE contributor's pull request (author_insider == 0) be merged?"

Inputs are exactly the merge model's inputs: add_engineered() + make_preprocessor(svd_components=100),
fitted on TRAIN only, which gives a dense, standardised matrix (100 SVD text dimensions + scaled
numeric features + language one-hot).

Experiments (every choice is made on VALIDATION; test is used once at the very end):
  1. Optimizers: same network (1 hidden layer, 32 ReLU units), same initial weights, same epochs,
     same loss (BCEWithLogitsLoss); only the optimizer changes. A tiny learning-rate grid per
     optimizer is chosen on the validation loss.
  2. Losses: same network trained with Adam using binary cross-entropy, hinge loss and MSE on the
     sigmoid output.
  3. A single-layer perceptron (no hidden layer = logistic regression trained by gradient descent).
  4. Overfitting: a wide network (256 units, 100 epochs) where train and val loss drift apart, and
     early stopping on the validation loss.
  5. Ablations of the chosen configuration (without text, without repo features), val only.
Finally the configuration with the best validation AUC (among runs that output probabilities, i.e.
trained with BCE) is refitted on train+val and evaluated once on test.

Outputs: reports/s10_optimizers.json, reports/s10_optimizers.md, reports/figures/s10_*.png
Run:     python pipeline/s10_optimizers.py
"""
import copy
import json
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")   # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from prism.config import DATA, FIGURES, REPORTS, RANDOM_STATE  # noqa: E402
from prism.features import add_engineered, make_preprocessor  # noqa: E402

NAME = "s10_optimizers"
torch.set_num_threads(4)      # other jobs share this machine
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

HIDDEN = 32          # hidden units of the main network
EPOCHS = 30          # same number of epochs for every optimizer / loss
BATCH = 64           # mini-batch size
SGD1_MAX_ROWS = 2000  # batch-size-1 SGD is slow in Python (one optimizer step per row, 3 lrs x 30 epochs);
                      # if train is bigger, use a fixed subsample so the script stays under 10 minutes

# Learning-rate grid per optimizer: the middle value is the usual/standard one; the grid is tiny and
# picked on the VALIDATION loss after EPOCHS epochs.
LR_GRID = {
    "SGD (batch 1)":   [0.001, 0.003, 0.01],
    "Mini-batch SGD":  [0.03, 0.1, 0.3],
    "SGD + momentum":  [0.003, 0.01, 0.03],
    "Adagrad":         [0.003, 0.01, 0.03],
    "RMSprop":         [0.0003, 0.001, 0.003],
    "Adadelta":        [0.3, 1.0, 3.0],
    "Adam":            [0.0003, 0.001, 0.003],
}

# Colours: fixed categorical order (one per optimizer), so a series keeps its colour in every figure.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


# ---------------------------------------------------------------------------- data
def load_data():
    df = pd.read_pickle(DATA / "pairs.pkl")
    df = df[(df["author_insider"] == 0) & df["split"].isin(["train", "val", "test"])].copy()
    df = df[df["merged"].notna()]
    df = add_engineered(df)
    return df[df.split == "train"], df[df.split == "val"], df[df.split == "test"]


def to_matrix(pre, frame):
    """ColumnTransformer output -> float32 numpy (torch works in float32)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # e.g. all-NaN repo columns on the partial slice
        return np.asarray(pre.transform(frame), dtype=np.float32)


def fit_matrix(pre, frame):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(pre.fit_transform(frame), dtype=np.float32)


# ---------------------------------------------------------------------------- model
def make_net(n_inputs, hidden):
    """hidden=0 -> single-layer perceptron (one linear unit = logistic regression).
    hidden>0 -> multilayer perceptron with one hidden ReLU layer. The output is one raw score f(x)."""
    torch.manual_seed(RANDOM_STATE)   # same seed -> identical initial weights for every run
    if hidden == 0:
        return nn.Sequential(nn.Linear(n_inputs, 1))
    return nn.Sequential(nn.Linear(n_inputs, hidden), nn.ReLU(), nn.Linear(hidden, 1))


def make_optimizer(name, params, lr):
    if name in ("SGD (batch 1)", "Mini-batch SGD"):
        return torch.optim.SGD(params, lr=lr)
    if name == "SGD + momentum":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name == "Adagrad":
        return torch.optim.Adagrad(params, lr=lr)
    if name == "RMSprop":
        return torch.optim.RMSprop(params, lr=lr)
    if name == "Adadelta":
        return torch.optim.Adadelta(params, lr=lr)
    if name == "Adam":
        return torch.optim.Adam(params, lr=lr)
    raise ValueError(name)


def loss_value(loss_name, scores, y01):
    """The training loss. scores = raw network outputs f(x); y01 = targets in {0, 1}."""
    if loss_name == "bce":
        # binary cross-entropy on the logit; the "with logits" version is numerically stable
        return nn.functional.binary_cross_entropy_with_logits(scores, y01)
    if loss_name == "hinge":
        y_pm = 2 * y01 - 1   # hinge needs targets -1 / +1
        return torch.clamp(1 - y_pm * scores, min=0).mean()
    if loss_name == "mse":
        return ((torch.sigmoid(scores) - y01) ** 2).mean()
    raise ValueError(loss_name)


def evaluate(net, X, y01, loss_name):
    """Loss on a whole set (no gradients) plus the raw scores."""
    net.eval()
    with torch.no_grad():
        s = net(X).squeeze(1)
        return float(loss_value(loss_name, s, y01)), s.numpy()


def train(Xtr, ytr, Xva, yva, hidden, opt_name, lr, epochs, batch, loss_name="bce",
          early_stop_patience=None, max_rows=None):
    """Plain training loop. Returns a dict with per-epoch losses, the trained net and val scores.

    Each step: forward pass -> loss -> loss.backward() (backpropagation: autograd applies the chain
    rule from the loss back through every layer to get d loss / d weight) -> optimizer.step().
    """
    if max_rows is not None and len(Xtr) > max_rows:
        idx = torch.from_numpy(np.random.RandomState(RANDOM_STATE).choice(len(Xtr), max_rows, replace=False))
        Xtr, ytr = Xtr[idx], ytr[idx]
    net = make_net(Xtr.shape[1], hidden)
    opt = make_optimizer(opt_name, net.parameters(), lr)
    gen = torch.Generator().manual_seed(RANDOM_STATE)   # same shuffling order for every run
    hist = {"train_loss": [], "val_loss": []}
    best = {"val_loss": np.inf, "epoch": 0, "state": copy.deepcopy(net.state_dict())}
    n = len(Xtr)
    for epoch in range(1, epochs + 1):
        net.train()
        order = torch.randperm(n, generator=gen)
        for start in range(0, n, batch):
            b = order[start:start + batch]
            opt.zero_grad()
            loss = loss_value(loss_name, net(Xtr[b]).squeeze(1), ytr[b])
            loss.backward()
            opt.step()
        tr_loss, _ = evaluate(net, Xtr, ytr, loss_name)
        va_loss, _ = evaluate(net, Xva, yva, loss_name) if Xva is not None else (np.nan, None)
        if not np.isfinite(tr_loss):   # a too-large learning rate can blow up; stop that run
            hist["train_loss"].append(None)
            hist["val_loss"].append(None)
            break
        hist["train_loss"].append(tr_loss)
        hist["val_loss"].append(va_loss)
        if va_loss < best["val_loss"]:
            best = {"val_loss": va_loss, "epoch": epoch, "state": copy.deepcopy(net.state_dict())}
        if early_stop_patience and epoch - best["epoch"] >= early_stop_patience:
            break   # val loss has not improved for `patience` epochs
    if early_stop_patience:
        net.load_state_dict(best["state"])   # early stopping keeps the best-on-val weights
    return {"net": net, "hist": hist, "best_epoch": best["epoch"], "best_val_loss": best["val_loss"],
            "epochs_run": len(hist["train_loss"])}


def score_metrics(y, scores, as_logits=True):
    """AUC (ranking), log loss and Brier score (probability quality). Scores are raw logits.
    AUC is computed from the continuous scores (never from 0/1 predictions)."""
    scores = np.asarray(scores, dtype=np.float64)   # float64: in float32, sigmoid(20) rounds to exactly 1.0
    p = 1 / (1 + np.exp(-scores)) if as_logits else scores
    # tiny clip only to avoid log(0); a bigger clip (e.g. 1e-6) would hide confident mistakes and make
    # this log loss disagree with the BCE training/validation loss printed for the same run
    p = np.clip(p, 1e-15, 1 - 1e-15)
    ok = np.isfinite(p).all()
    return {"auc": round(float(roc_auc_score(y, scores)), 4) if ok else None,
            "log_loss": round(float(log_loss(y, p, labels=[0, 1])), 4) if ok else None,
            "brier": round(float(brier_score_loss(y, p)), 4) if ok else None}


def baselines(train_df, eval_df):
    """Simple baselines the network must beat (brief section 6)."""
    y = eval_df["merged"].astype(int).values
    base = train_df["merged"].mean()
    out = {"majority (train merge rate)": score_metrics(y, np.full(len(y), base), as_logits=False)}
    out["majority (train merge rate)"]["auc"] = 0.5   # a constant cannot rank
    rate = eval_df["repo_outsider_merge_rate"].fillna(train_df["repo_outsider_merge_rate"].median())
    rate = rate.fillna(base).clip(0.01, 0.99).values   # all-NaN on a partial slice -> constant
    out["repo outsider merge rate"] = score_metrics(y, rate, as_logits=False)
    if len(np.unique(rate)) == 1:
        out["repo outsider merge rate"]["auc"] = 0.5
    gfi = np.where(eval_df["label_gfi"].fillna(0).values == 1, 0.6, 0.4)  # ranking-only baseline
    out["good-first-issue label"] = {"auc": round(float(roc_auc_score(y, gfi)), 4), "log_loss": None,
                                     "brier": None}
    return out


def r(x, k=4):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


# ---------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    tr_df, va_df, te_df = load_data()
    # repo_missing_share: rows with no repo history yet (partial data slice) -> repo stats are imputed
    counts = {s: {"rows": len(d), "merge_rate": r(d["merged"].mean()),
                  "repo_missing_share": r(d["repo_history_missing"].fillna(1).mean())}
              for s, d in (("train", tr_df), ("val", va_df), ("test", te_df))}
    print("rows", counts)

    pre = make_preprocessor(svd_components=100)
    Xtr = torch.from_numpy(fit_matrix(pre, tr_df))     # fitted on TRAIN only
    Xva = torch.from_numpy(to_matrix(pre, va_df))
    ytr = torch.tensor(tr_df["merged"].astype(float).values, dtype=torch.float32)
    yva = torch.tensor(va_df["merged"].astype(float).values, dtype=torch.float32)
    yva_np = yva.numpy().astype(int)
    print("input dimension", Xtr.shape[1])

    def val_summary(run, loss_name="bce"):
        _, s = evaluate(run["net"], Xva, yva, loss_name)
        h = run["hist"]
        m = score_metrics(yva_np, s)
        return {"final_train_loss": r(h["train_loss"][-1]), "final_val_loss": r(h["val_loss"][-1]),
                "best_val_loss": r(run["best_val_loss"]), "best_epoch": run["best_epoch"],
                "epochs_run": run["epochs_run"], "val_auc": m["auc"], "val_log_loss": m["log_loss"],
                "val_brier": m["brier"]}

    results = {"script": NAME, "rows": counts, "input_dim": int(Xtr.shape[1]),
               "setup": {"hidden_units": HIDDEN, "epochs": EPOCHS, "batch_size": BATCH,
                         "sgd_batch1_max_rows": SGD1_MAX_ROWS, "lr_grid": LR_GRID,
                         "lr_choice": "lowest validation BCE after the fixed number of epochs",
                         "seed": RANDOM_STATE}}
    results["baselines_val"] = baselines(tr_df, va_df)

    # ---------------- Experiment 1: optimizers
    exp1, curves, candidates = {}, {}, {}
    for opt_name, lrs in LR_GRID.items():
        batch = 1 if opt_name == "SGD (batch 1)" else BATCH
        max_rows = SGD1_MAX_ROWS if batch == 1 else None
        grid = {}
        best_run, best_lr = None, None
        for lr in lrs:
            ts = time.time()
            run = train(Xtr, ytr, Xva, yva, HIDDEN, opt_name, lr, EPOCHS, batch, max_rows=max_rows)
            summ = val_summary(run) if run["hist"]["val_loss"][-1] is not None else {"diverged": True}
            summ["seconds"] = round(time.time() - ts, 1)
            grid[str(lr)] = summ
            print(f"{opt_name:16s} lr={lr:<7} {summ}")
            fv = summ.get("final_val_loss")
            if fv is not None and (best_run is None or fv < grid[str(best_lr)]["final_val_loss"]):
                best_run, best_lr = run, lr
        exp1[opt_name] = {"chosen_lr": best_lr, "batch_size": batch,
                          "subsampled_to": max_rows if max_rows and len(Xtr) > max_rows else None,
                          "chosen": grid[str(best_lr)], "grid": grid}
        curves[opt_name] = best_run["hist"]
        candidates[f"MLP-{HIDDEN} {opt_name} (lr {best_lr})"] = {
            "hidden": HIDDEN, "opt": opt_name, "lr": best_lr, "batch": batch, "epochs": EPOCHS,
            "loss": "bce", "max_rows": max_rows, "val_auc": grid[str(best_lr)]["val_auc"],
            "val_log_loss": grid[str(best_lr)]["val_log_loss"]}
    results["experiment1_optimizers"] = exp1

    # ---------------- Experiment 2: losses (same network, Adam, lr 0.001)
    exp2, loss_curves = {}, {}
    for loss_name in ("bce", "hinge", "mse"):
        run = train(Xtr, ytr, Xva, yva, HIDDEN, "Adam", 0.001, EPOCHS, BATCH, loss_name=loss_name)
        summ = val_summary(run, loss_name)
        summ["note"] = {"bce": "log loss of sigmoid(f): a real probability",
                        "hinge": "sigmoid(f) is NOT a calibrated probability; log loss shown only for comparison",
                        "mse": "sigmoid(f) trained to be close to 0/1 in squared error"}[loss_name]
        exp2[loss_name] = summ
        loss_curves[loss_name] = run["hist"]
        print("loss", loss_name, summ)
        if loss_name != "bce":   # BCE+Adam is already a candidate from experiment 1 style runs
            candidates[f"MLP-{HIDDEN} Adam, {loss_name} loss"] = {
                "hidden": HIDDEN, "opt": "Adam", "lr": 0.001, "batch": BATCH, "epochs": EPOCHS,
                "loss": loss_name, "max_rows": None, "val_auc": summ["val_auc"],
                "val_log_loss": summ["val_log_loss"]}
    results["experiment2_losses"] = exp2

    # ---------------- Single-layer perceptron (logistic regression by gradient descent)
    run = train(Xtr, ytr, Xva, yva, 0, "Adam", 0.001, EPOCHS, BATCH)
    results["single_layer_perceptron"] = val_summary(run)
    print("perceptron", results["single_layer_perceptron"])
    candidates["Single-layer perceptron, Adam"] = {
        "hidden": 0, "opt": "Adam", "lr": 0.001, "batch": BATCH, "epochs": EPOCHS, "loss": "bce",
        "max_rows": None, "val_auc": results["single_layer_perceptron"]["val_auc"],
        "val_log_loss": results["single_layer_perceptron"]["val_log_loss"]}

    # ---------------- Overfitting: wide net, many epochs; then early stopping
    wide = train(Xtr, ytr, Xva, yva, 256, "Adam", 0.001, 100, BATCH)
    wide_es = train(Xtr, ytr, Xva, yva, 256, "Adam", 0.001, 100, BATCH, early_stop_patience=10)
    results["overfitting"] = {"wide_256_100_epochs": val_summary(wide),
                              "wide_256_early_stopping_patience10": val_summary(wide_es)}
    print("overfit", results["overfitting"])
    candidates["MLP-256 Adam, early stopping"] = {
        "hidden": 256, "opt": "Adam", "lr": 0.001, "batch": BATCH, "epochs": wide_es["best_epoch"],
        "loss": "bce", "max_rows": None, "val_auc": results["overfitting"]["wide_256_early_stopping_patience10"]["val_auc"],
        "val_log_loss": results["overfitting"]["wide_256_early_stopping_patience10"]["val_log_loss"]}
    candidates["MLP-256 Adam, 100 epochs"] = {
        "hidden": 256, "opt": "Adam", "lr": 0.001, "batch": BATCH, "epochs": 100, "loss": "bce",
        "max_rows": None, "val_auc": results["overfitting"]["wide_256_100_epochs"]["val_auc"],
        "val_log_loss": results["overfitting"]["wide_256_100_epochs"]["val_log_loss"]}

    # ---------------- Choose on VALIDATION: best val AUC among BCE-trained runs (they give probabilities)
    prob_cands = {k: v for k, v in candidates.items() if v["loss"] == "bce" and v["val_auc"] is not None}
    # ties (equal AUC to 4 decimals) go to the smaller network: simpler model, same evidence
    chosen_name = max(prob_cands, key=lambda k: (prob_cands[k]["val_auc"], -prob_cands[k]["hidden"]))
    chosen = prob_cands[chosen_name]
    results["candidates_val_auc"] = {k: v["val_auc"] for k, v in candidates.items()}
    results["candidates_val_log_loss"] = {k: v["val_log_loss"] for k, v in candidates.items()}
    results["chosen"] = {"name": chosen_name, "config": {k: v for k, v in chosen.items() if not k.startswith("val_")},
                         "val_auc": chosen["val_auc"], "val_log_loss": chosen["val_log_loss"],
                         "why": "highest validation AUC among runs trained with binary cross-entropy "
                                "(hinge/MSE runs were excluded because their outputs are not probabilities); "
                                "ties go to the smaller network"}
    print("chosen", chosen_name)

    # ---------------- Ablations of the chosen config (val only)
    abl = {}
    for label, kw in (("without text", {"text": False}), ("without repo features", {"repo": False})):
        p2 = make_preprocessor(svd_components=100, **kw)
        A_tr = torch.from_numpy(fit_matrix(p2, tr_df))
        A_va = torch.from_numpy(to_matrix(p2, va_df))
        run = train(A_tr, ytr, A_va, yva, chosen["hidden"], chosen["opt"], chosen["lr"], chosen["epochs"],
                    chosen["batch"], max_rows=chosen["max_rows"])
        _, s = evaluate(run["net"], A_va, yva, "bce")
        abl[label] = score_metrics(yva_np, s)
    abl["all features (chosen)"] = {"auc": chosen["val_auc"], "log_loss": chosen["val_log_loss"]}
    results["ablations_val"] = abl
    print("ablations", abl)

    # ---------------- Final: refit preprocessing + chosen network on train+val, evaluate ONCE on test
    trva_df = pd.concat([tr_df, va_df])
    pre_f = make_preprocessor(svd_components=100)
    X_all = torch.from_numpy(fit_matrix(pre_f, trva_df))
    X_te = torch.from_numpy(to_matrix(pre_f, te_df))
    y_all = torch.tensor(trva_df["merged"].astype(float).values, dtype=torch.float32)
    y_te = te_df["merged"].astype(int).values
    final = train(X_all, y_all, None, None, chosen["hidden"], chosen["opt"], chosen["lr"], chosen["epochs"],
                  chosen["batch"], max_rows=chosen["max_rows"])
    _, s_te = evaluate(final["net"], X_te, torch.tensor(y_te, dtype=torch.float32), "bce")
    test_m = score_metrics(y_te, s_te)
    pred = (s_te > 0).astype(int)   # threshold 0.5 on the probability
    test_m["accuracy_at_0.5"] = round(float((pred == y_te).mean()), 4)
    # constant guesses for context (reported only, nothing is chosen with them)
    test_m["accuracy_always_merged"] = round(float(y_te.mean()), 4)
    test_m["accuracy_always_not_merged"] = round(float(1 - y_te.mean()), 4)
    test_m["confusion_matrix_at_0.5 [[TN,FP],[FN,TP]]"] = [
        [int(((pred == 0) & (y_te == 0)).sum()), int(((pred == 1) & (y_te == 0)).sum())],
        [int(((pred == 0) & (y_te == 1)).sum()), int(((pred == 1) & (y_te == 1)).sum())]]
    results["test"] = {"chosen": test_m, "baselines_test": baselines(trva_df, te_df)}
    print("test", results["test"])

    # ---------------- Compare with the deployed merge model, only if s9 has been run
    s9 = REPORTS / "s9_merge.json"
    if s9.exists():
        try:
            j = json.loads(s9.read_text())
            results["s9_merge_reference"] = {k: j[k] for k in ("rows", "chosen", "test", "val") if k in j}
        except Exception as e:   # never fail this script because of another script's report
            results["s9_merge_reference"] = f"could not read s9_merge.json: {e}"
    results["runtime_seconds"] = round(time.time() - t0, 1)

    make_figures(curves, loss_curves, wide, wide_es)
    (REPORTS / f"{NAME}.json").write_text(json.dumps(results, indent=2))
    write_md(results)
    print("done in", results["runtime_seconds"], "s")


# ---------------------------------------------------------------------------- figures
def style(ax, title, ylabel):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def make_figures(curves, loss_curves, wide, wide_es):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for i, (name, h) in enumerate(curves.items()):
        ep = np.arange(1, len(h["train_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], color=COLORS[i], lw=2, label=name)
        axes[1].plot(ep, h["val_loss"], color=COLORS[i], lw=2, label=name)
    style(axes[0], "Train loss (BCE), same net and start weights", "binary cross-entropy")
    style(axes[1], "Validation loss (BCE)", "")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="center right")
    fig.tight_layout(rect=(0, 0, 0.85, 1))   # leave room on the right for the legend
    fig.savefig(FIGURES / "s10_optimizer_curves.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    h = wide["hist"]
    ep = np.arange(1, len(h["train_loss"]) + 1)
    ax.plot(ep, h["train_loss"], color=COLORS[0], lw=2, label="train loss")
    ax.plot(ep, h["val_loss"], color=COLORS[1], lw=2, label="validation loss")
    ax.axvline(wide_es["best_epoch"], color="#52514e", lw=1, ls="--")
    ax.annotate(f"early stopping keeps epoch {wide_es['best_epoch']}", (wide_es["best_epoch"], ax.get_ylim()[1]),
                xytext=(4, -14), textcoords="offset points", fontsize=8, color="#52514e")
    style(ax, "Overfitting: 256 hidden units, Adam, 100 epochs", "binary cross-entropy")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "s10_overfitting.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------- markdown
def fmt(x):
    return "-" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x))


def write_md(R):
    c = R["rows"]
    e1, e2 = R["experiment1_optimizers"], R["experiment2_losses"]
    ov = R["overfitting"]
    L = []
    L.append("# s10 - Optimizers and loss functions on a real PRISM task (PyTorch, not deployed)\n")
    L.append("**Task.** Predict whether an *outside* contributor's PR (author is not OWNER/MEMBER/COLLABORATOR) "
             "gets merged. Inputs are the merge model's inputs: `add_engineered` + `make_preprocessor(svd_components=100)` "
             f"fitted on train only -> a dense standardised matrix with {R['input_dim']} columns. "
             "Split by time (train < 2025-07-01 <= val < 2026-01-01 <= test). Every choice below was made on validation; "
             "test was used once, for the single configuration chosen on validation.\n")
    L.append("| split | rows | merge rate | rows with no repo history |\n|---|---|---|---|")
    for s in ("train", "val", "test"):
        L.append(f"| {s} | {c[s]['rows']} | {fmt(c[s]['merge_rate'])} | {c[s]['repo_missing_share']:.0%} |")
    L.append("\nThe merge rate falls from train to test (distribution shift), so test numbers are expected to be "
             "lower than validation numbers.\n")
    L.append("**Why this script exists.** The syllabus lists seven optimizers and several losses. scikit-learn's "
             "`MLPClassifier` only offers SGD (with momentum) and Adam, so this one script uses PyTorch "
             "(`torch.optim.SGD`, `Adagrad`, `RMSprop`, `Adadelta`, `Adam`) to compare them fairly. "
             "The network is a multilayer perceptron with one hidden layer "
             f"({R['setup']['hidden_units']} ReLU units) and one output score f(x). "
             "This network is **not deployed**; the deployed merge model comes from s9.\n")

    L.append("## Backpropagation in plain words\n")
    L.append("For each mini-batch the network computes its outputs (forward pass), the loss compares them with the "
             "true labels, and `loss.backward()` asks PyTorch's autograd to compute, for every weight, how much the "
             "loss would change if that weight changed a little (the gradient). It does this with the chain rule, "
             "starting at the loss and going backwards layer by layer: output layer first, then the ReLU, then the "
             "hidden layer - each layer reuses the gradient already computed for the layer above it. "
             "`optimizer.step()` then moves every weight a small step against its gradient. The optimizers below "
             "differ only in *how* they turn gradients into steps.\n")

    L.append("## Baselines (validation)\n")
    L.append("| baseline | val AUC | val log loss |\n|---|---|---|")
    for k, v in R["baselines_val"].items():
        L.append(f"| {k} | {fmt(v['auc'])} | {fmt(v['log_loss'])} |")
    L.append("\nThe majority baseline predicts the training merge rate for everyone (AUC 0.5 by definition); "
             "its log loss is the bar a model must get under to be giving any useful probabilities.\n")

    L.append("## Experiment 1 - optimizers\n")
    L.append(f"Same network, same initial weights (seed {R['setup']['seed']}), same shuffling order, "
             f"{R['setup']['epochs']} epochs, loss = binary cross-entropy (`BCEWithLogitsLoss`). Batch size "
             f"{R['setup']['batch_size']} except true SGD (batch 1). Each optimizer got a 3-value learning-rate grid "
             "around a commonly used value (PyTorch defaults: Adagrad 0.01, Adadelta 1.0, Adam 0.001; RMSprop 0.001 is "
             "the Keras default; plain SGD has no default, so 0.1 for mini-batch, 0.01 with momentum, 0.003 for batch 1) "
             "and the value with the lowest validation loss after the last epoch was kept.\n")
    L.append("| optimizer | lr grid | chosen lr | final train loss | final val loss | best val loss (epoch) | val AUC | seconds |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k, v in e1.items():
        ch = v["chosen"]
        L.append(f"| {k} | {', '.join(str(x) for x in R['setup']['lr_grid'][k])} | {v['chosen_lr']} | "
                 f"{fmt(ch['final_train_loss'])} | {fmt(ch['final_val_loss'])} | {fmt(ch['best_val_loss'])} "
                 f"({ch['best_epoch']}) | {fmt(ch['val_auc'])} | {ch['seconds']} |")
    lowest = [k for k, v in e1.items() if v["chosen_lr"] == min(R["setup"]["lr_grid"][k])]
    if len(lowest) == len(e1):
        L.append("\n**Every optimizer picked the smallest learning rate in its grid.** So the grid edge was hit: "
                 "a still smaller rate might be better, and with a fixed 30 epochs the comparison largely rewards "
                 "the run that overfits least, not the optimizer that learns best.")
    elif lowest:
        L.append(f"\nPicked the smallest learning rate in the grid (grid edge hit): {', '.join(lowest)}.")
    vals = [v["chosen"]["val_auc"] for v in e1.values() if v["chosen"].get("val_auc") is not None]
    spread = max(vals) - min(vals)
    L.append(f"\nAll val AUCs lie between {min(vals):.3f} and {max(vals):.3f} (spread {spread:.3f}). "
             + (f"That is within the chance variation of one {c['val']['rows']}-row validation split (about +/-0.02), "
                "so the optimizers end up roughly equal here - what differs is the shape of the curves."
                if spread <= 0.04 else
                "Part of that spread is real, but one validation split of this size still moves by about +/-0.02 by chance."))
    sub = e1["SGD (batch 1)"]["subsampled_to"]
    L.append("\n" + (f"Note: batch-1 SGD was trained on a fixed random subsample of {sub} training rows to keep the "
                     f"runtime down (one Python step per row; the machine is shared). It therefore saw fewer rows "
                     f"than the others ({sub} of {c['train']['rows']}), so its row in the table is not a perfectly "
                     "fair comparison - it shows how batch-1 updates behave, not which optimizer is best." if sub else
                     "Batch-1 SGD used all training rows (no subsample was needed)."))
    L.append("\n![optimizer loss curves](figures/s10_optimizer_curves.png)\n")
    L.append("**What each optimizer does** (g = gradient, w = weight, lr = learning rate):\n")
    L.append("- **SGD, batch 1 (stochastic gradient descent):** `w -= lr * g` after *every single example*. Very noisy "
             "steps, many of them per epoch; the noise can help escape bad spots but makes the loss jumpy and it is slow in Python.")
    L.append("- **Mini-batch SGD:** the same rule, but g is the average gradient over 64 examples - less noise, far fewer "
             "steps, and vectorised maths makes each step cheap.")
    L.append("- **Momentum (0.9):** keeps a running 'velocity' `v = 0.9*v + g` and steps `w -= lr * v`, so consistent "
             "directions build up speed and zig-zags cancel out.")
    L.append("- **Adagrad:** divides each weight's step by the square root of the *sum of all its past squared gradients*; "
             "rarely-updated weights get big steps, but the effective learning rate only ever shrinks, so training can stall.")
    L.append("- **RMSprop:** like Adagrad but uses a *moving average* of squared gradients instead of the full sum, so the "
             "step size does not shrink to zero.")
    L.append("- **Adadelta:** also a moving average of squared gradients, and it additionally scales the step by a moving "
             "average of past *updates*, so it needs almost no learning-rate tuning (lr=1.0 is the standard value).")
    L.append("- **Adam:** momentum (moving average of g) + RMSprop (moving average of g^2) with a bias correction for the "
             "first steps. It is the usual default because it works well with little tuning.\n")

    L.append("## Experiment 2 - loss functions (same network, Adam, lr 0.001)\n")
    L.append("| loss | final train loss (own units) | val AUC | val log loss of sigmoid(f) | val Brier |\n|---|---|---|---|---|")
    names = {"bce": "binary cross-entropy", "hinge": "hinge, targets +/-1: mean(max(0, 1 - y*f(x)))",
             "mse": "MSE on sigmoid(f)"}
    for k, v in e2.items():
        L.append(f"| {names[k]} | {fmt(v['final_train_loss'])} | {fmt(v['val_auc'])} | {fmt(v['val_log_loss'])} | {fmt(v['val_brier'])} |")
    L.append("\nAUC only measures ranking, so all three losses can be compared on it. Log loss and Brier measure "
             "probabilities: the hinge model's sigmoid(f) is not meant to be a probability (hinge only cares that "
             "y*f(x) > 1, i.e. the right side of the margin), so its log loss is shown only for comparison.\n")
    L.append("**Why binary cross-entropy is the natural choice.** If the model says P(merged) = p, the likelihood of one "
             "observed label y is p^y (1-p)^(1-y). Minimising the average of -log of that (the BCE) is exactly "
             "**maximum likelihood** for a Bernoulli model. Its minimiser is the true probability, so the outputs are "
             "probabilities we can multiply with the other parts of the final PRISM score. Hinge gives a margin score, "
             "not a probability. In theory MSE on a sigmoid gives weak gradients when the prediction is confidently "
             "wrong (the sigmoid is flat there), so it can learn more slowly; BCE's gradient there is large.\n")
    maj_val = R["baselines_val"]["majority (train merge rate)"]["log_loss"]
    aucs2 = [v["val_auc"] for v in e2.values()]
    above = [names[k].split(",")[0] for k, v in e2.items() if v["val_log_loss"] is not None and v["val_log_loss"] > maj_val]
    L.append(f"**What the numbers actually show.** The three losses give almost the same val AUC "
             f"({min(aucs2):.3f}-{max(aucs2):.3f}), so on this data the choice of loss hardly changes the ranking; the case "
             "for BCE is the probability argument above, not a measured win. "
             + (f"After 30 epochs at lr 0.001 the val log loss of {', '.join(above)} is *worse* than the majority "
                f"baseline's ({fmt(maj_val)}): {'this run has' if len(above) == 1 else 'these runs have'} overfitted "
                f"(BCE's best val loss was at epoch "
                f"{e2['bce']['best_epoch']} of 30). Experiment 1's Adam at lr 0.0003 overfits less."
                if above else "") + "\n")

    sl = R["single_layer_perceptron"]
    L.append("## Single-layer perceptron (reference)\n")
    L.append("No hidden layer: one linear unit + sigmoid, trained by Adam on BCE - this is logistic regression fitted "
             f"by gradient descent. Val AUC **{fmt(sl['val_auc'])}**, val log loss {fmt(sl['val_log_loss'])} "
             f"(MLP-{R['setup']['hidden_units']} with Adam: AUC {fmt(e1['Adam']['chosen']['val_auc'])}, "
             f"log loss {fmt(e1['Adam']['chosen']['val_log_loss'])}).\n")

    w, we = ov["wide_256_100_epochs"], ov["wide_256_early_stopping_patience10"]
    L.append("## Overfitting and early stopping\n")
    L.append("| run | epochs run | final train loss | final val loss | best val loss (epoch) | val AUC |\n|---|---|---|---|---|---|")
    L.append(f"| 256 units, 100 epochs | {w['epochs_run']} | {fmt(w['final_train_loss'])} | {fmt(w['final_val_loss'])} | "
             f"{fmt(w['best_val_loss'])} ({w['best_epoch']}) | {fmt(w['val_auc'])} |")
    L.append(f"| 256 units, early stopping (patience 10, best weights restored) | {we['epochs_run']} | "
             f"{fmt(we['final_train_loss'])} | {fmt(we['final_val_loss'])} | {fmt(we['best_val_loss'])} ({we['best_epoch']}) | "
             f"{fmt(we['val_auc'])} |")
    L.append("\nWith many more weights than examples, the training loss keeps falling while the validation loss bottoms "
             "out and then rises: the network is memorising the training rows. This is how overfitting is *detected* "
             "(train vs validation curves). Early stopping watches the validation loss and keeps the weights from its "
             "best epoch. (The 'final' row values of the early-stopping run are at the epoch training stopped; the "
             "AUC is for the restored best weights.)\n")
    L.append("![overfitting](figures/s10_overfitting.png)\n")

    L.append("## Chosen configuration and test result\n")
    L.append("Validation AUC of every candidate:\n")
    L.append("| candidate | val AUC | val log loss |\n|---|---|---|")
    for k, v in R["candidates_val_auc"].items():
        L.append(f"| {k} | {fmt(v)} | {fmt(R['candidates_val_log_loss'][k])} |")
    ch = R["chosen"]
    L.append(f"\n**Chosen on validation:** {ch['name']} - {ch['why']}. It was refitted (preprocessing and network, "
             f"{ch['config']['epochs']} epochs) on train+val and evaluated once on test.\n")
    if ch["config"]["hidden"] > 0:
        sl_auc = R["single_layer_perceptron"]["val_auc"]
        L.append(f"The chosen network beats the single-layer perceptron (logistic regression) on validation by "
                 f"{ch['val_auc'] - sl_auc:+.3f} AUC ({fmt(ch['val_auc'])} vs {fmt(sl_auc)}). "
                 + ("That is within the +/-0.02 noise of one validation split, so the hidden layer is not clearly "
                    "worth it here." if ch["val_auc"] - sl_auc < 0.02 else "") + "\n")
    if ch["config"]["hidden"] == 0:
        best_mlp = max((v for k, v in R["candidates_val_auc"].items()
                        if k.startswith("MLP") and "hinge" not in k and "mse" not in k and v is not None))
        L.append("**Plainly: the hidden layer did not help.** On validation, no multilayer perceptron beat the "
                 f"single-layer perceptron (logistic regression); the best BCE-trained MLP reached {fmt(best_mlp)} "
                 f"against {fmt(ch['val_auc'])}, so the simplest model was chosen. With this little data (about "
                 f"{c['train']['rows']} training rows) the extra non-linear capacity mostly goes into overfitting.\n")
    t = R["test"]["chosen"]
    L.append("| test | AUC | log loss | Brier |\n|---|---|---|---|")
    L.append(f"| chosen network | {fmt(t['auc'])} | {fmt(t['log_loss'])} | {fmt(t['brier'])} |")
    for k, v in R["test"]["baselines_test"].items():
        L.append(f"| baseline: {k} | {fmt(v['auc'])} | {fmt(v['log_loss'])} | {fmt(v['brier'])} |")
    L.append(f"\nAccuracy at threshold 0.5: {fmt(t['accuracy_at_0.5'])}; confusion matrix [[TN, FP], [FN, TP]] = "
             f"{t['confusion_matrix_at_0.5 [[TN,FP],[FN,TP]]']}. For context, always guessing 'merged' (the training "
             f"majority) scores {fmt(t['accuracy_always_merged'])} and always guessing 'not merged' scores "
             f"{fmt(t['accuracy_always_not_merged'])} on test"
             + (" - the network's accuracy is below the second, because the merge rate dropped on test and the "
                "0.5 threshold was not adjusted. Accuracy is the wrong yardstick under this shift; AUC and log loss "
                "are what matter." if t["accuracy_at_0.5"] < t["accuracy_always_not_merged"] else ".") + "\n")
    if t["auc"] < ch["val_auc"]:
        L.append(f"Test AUC ({fmt(t['auc'])}) is lower than the chosen model's val AUC ({fmt(ch['val_auc'])}). Two "
                 "reasons: the merge rate and the mix of repos drift over time, and the chosen model is the best of "
                 f"{len(R['candidates_val_auc'])} candidates on the same validation split, so its val AUC is a little "
                 "optimistic (picking the maximum of noisy scores).\n")
    maj = R["test"]["baselines_test"]["majority (train merge rate)"]["log_loss"]
    beats = t["log_loss"] is not None and t["log_loss"] < maj
    L.append(("The network's test log loss is below the majority baseline's, so its probabilities carry real information. "
              if beats else
              "**The network's test log loss is NOT better than the majority baseline**: its probabilities are no better "
              "than predicting the average merge rate, even if its ranking (AUC) is above 0.5. ") +
             "Note that the merge rate changes between splits (see the row-count table), which hurts probability "
             "quality on later data.\n")

    L.append("## Ablations of the chosen configuration (validation)\n")
    L.append("| inputs | val AUC | val log loss |\n|---|---|---|")
    for k, v in R["ablations_val"].items():
        L.append(f"| {k} | {fmt(v.get('auc'))} | {fmt(v.get('log_loss'))} |")
    full_auc = R["ablations_val"]["all features (chosen)"]["auc"]
    for k in ("without text", "without repo features"):
        a = R["ablations_val"][k]["auc"]
        if a is not None and full_auc is not None:
            # a change under 0.01 AUC is reported as "hardly changes": it is far inside the noise
            word = ("hardly changes" if abs(a - full_auc) < 0.01 else "lowers" if a < full_auc else "does NOT lower")
            L.append(f"\n- Removing {k[8:]} {word} validation AUC ({fmt(a)} vs {fmt(full_auc)}).")
    L.append(f"\nA single validation split of {c['val']['rows']} rows moves by about +/-0.02 AUC by chance, so small "
             "differences here are not evidence either way.\n")

    if "s9_merge_reference" in R:
        L.append("## Comparison with the deployed merge model (s9)\n")
        L.append("s9 is the deployed model; its report entries are copied into the json under `s9_merge_reference`. "
                 "Both scripts use the same population (outside contributors) and the same time split; s9's numbers "
                 "below are at threshold 0.5 (AUC and log loss do not depend on the threshold). Differences of "
                 "about 0.02 AUC are within noise.\n")
        try:   # s9 may have been run on an older data snapshot; then the numbers are not comparable
            n9 = R["s9_merge_reference"]["rows"]["outsider"]["val"]["n"]
            if n9 != c["val"]["rows"]:
                L.append(f"**Not comparable as it stands:** s9_merge.json was produced on an older data snapshot "
                         f"(val n={n9}, here n={c['val']['rows']}). Re-run s9 before comparing these rows.\n")
        except (KeyError, TypeError):
            pass
        try:   # s9's report layout belongs to another script, so read it defensively
            s9 = R["s9_merge_reference"]
            v9 = s9["chosen"]["val_metrics_at_0.5"]
            t9 = s9["test"]["chosen_at_0.5"]
            L.append("| model | val AUC | val log loss | test AUC | test log loss |\n|---|---|---|---|---|")
            L.append(f"| s9 deployed: {s9['chosen']['name']} (val n={v9.get('n')}) | {fmt(round(v9['roc_auc'], 4))} | "
                     f"{fmt(round(v9['log_loss'], 4))} | {fmt(round(t9['roc_auc'], 4))} | {fmt(round(t9['log_loss'], 4))} |")
            L.append(f"| s10 chosen: {R['chosen']['name']} | {fmt(R['chosen']['val_auc'])} | {fmt(R['chosen']['val_log_loss'])} | {fmt(R['test']['chosen']['auc'])} | "
                     f"{fmt(R['test']['chosen']['log_loss'])} |\n")
        except (KeyError, TypeError):
            L.append("(s9's report has a different layout; see the json for its raw entries.)\n")
    else:
        L.append("(reports/s9_merge.json did not exist when this ran, so there is no comparison with the deployed model.)\n")

    L.append("## Honest caveats\n")
    L.append("- The differences between optimizers on a dataset this size are small and partly noise: one seed, one split. "
             "The curves show *how* they train (speed, smoothness) more reliably than which ends up best.")
    L.append("- The learning-rate grid is tiny (3 values); a worse optimizer might look better with more tuning.")
    L.append("- Several runs reach their best validation loss well before the last epoch and then get worse (look at "
             "the 'best val loss (epoch)' column), so picking the learning rate by the val loss *after the last epoch* "
             "tends to favour the smallest learning rate - partly a contest of which run overfits least in the fixed "
             "number of epochs. Early stopping or weight decay would be the fix in a real model.")
    L.append("- This is a side study for the syllabus; the network is not deployed.\n")

    L.append("## Syllabus topics covered (and where)\n")
    L.append("- **Optimizers:** stochastic gradient descent (batch 1), mini-batch gradient descent, momentum, Adagrad, RMSprop, "
             "Adadelta, Adam - `make_optimizer()` and `train()` in `pipeline/s10_optimizers.py`.")
    L.append("- **Loss functions:** binary cross-entropy, hinge, MSE - `loss_value()`; log loss / Brier as metrics in `score_metrics()`.")
    L.append("- **Neural networks:** perceptron (single layer) and multilayer perceptron - `make_net()`; backpropagation - "
             "`loss.backward()` inside `train()`.")
    L.append("- **Maximum likelihood:** BCE = Bernoulli negative log-likelihood (Experiment 2 discussion).")
    L.append("- **Overfitting and how to detect it; early stopping:** `train(..., early_stop_patience=10)`, overfitting figure.")
    L.append("- **Data preprocessing:** scaling, imputation, TF-IDF + SVD (dimensionality reduction) via `make_preprocessor`; "
             "time-based train/validation/test split.")
    L.append("- **Evaluation:** ROC AUC, confusion matrix, baselines - `score_metrics()`, `baselines()`.")
    L.append(f"\nRuntime: {R['runtime_seconds']} s.")
    (REPORTS / f"{NAME}.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
