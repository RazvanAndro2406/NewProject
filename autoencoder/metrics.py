import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
import matplotlib.pyplot as plt
from ae_pipeline import tune_threshold

@torch.no_grad()
def _collect_scores(model, loader, device):
    """Computes all candidate anomaly scores for a single DataLoader."""
    model.eval()
    has_encode = hasattr(model, "encode")

    scores = {
        "MSE (baseline)": [],
        "MAE (L1)": [],
        "L4 error": [],
        "Max-Abs (L_inf)": [],
        "Top-16 MSE": [],
        "Top-32 MSE": [],
        "Cosine Distance": [],
    }
    if has_encode:
        scores["Latent Norm ||z||^2"] = []

    labels = []

    for x_batch, y_batch in loader:
        x = x_batch.to(device)
        x_hat = model(x)
        diff = x - x_hat
        sq_diff = diff ** 2
        mse = sq_diff.mean(dim=1)

        scores["MSE (baseline)"].append(mse.cpu().numpy())
        scores["MAE (L1)"].append(diff.abs().mean(dim=1).cpu().numpy())
        scores["L4 error"].append((diff ** 4).mean(dim=1).cpu().numpy())
        scores["Max-Abs (L_inf)"].append(diff.abs().max(dim=1).values.cpu().numpy())
        scores["Top-16 MSE"].append(sq_diff.topk(16, dim=1).values.mean(dim=1).cpu().numpy())
        scores["Top-32 MSE"].append(sq_diff.topk(32, dim=1).values.mean(dim=1).cpu().numpy())

        if hasattr(model, "b_dec"):
            cos_sim = F.cosine_similarity(x - model.b_dec, x_hat - model.b_dec, dim=1)
        else:
            cos_sim = F.cosine_similarity(x, x_hat, dim=1)
        scores["Cosine Distance"].append((1.0 - cos_sim).cpu().numpy())

        if has_encode:
            enc_out = model.encode(x)
            z = enc_out[0] if isinstance(enc_out, tuple) else enc_out
            z_norm = (z ** 2).mean(dim=1)
            scores["Latent Norm ||z||^2"].append(z_norm.cpu().numpy())

        labels.append(y_batch.numpy())

    scores = {k: np.concatenate(v) for k, v in scores.items()}
    return scores, np.concatenate(labels)


def _error_summary_df(train_0, val_0, test_0, val_1, test_1):
    """Builds the [Reconstruction Error Summary] DataFrame."""
    splits = [
        ("Train (Class 0)", train_0),
        ("Val   (Class 0)", val_0),
        ("Test  (Class 0)", test_0),
        ("Val   (Class 1)", val_1),
        ("Test  (Class 1)", test_1),
    ]
    rows = []
    for name, arr in splits:
        rows.append({
            "Split": name,
            "Count": len(arr),
            "Mean": np.mean(arr),
            "Median": np.median(arr),
            "Std": np.std(arr),
            "P95": np.percentile(arr, 95),
            "Max": np.max(arr),
            "Min": np.min(arr),
        })
    return pd.DataFrame(rows)

def benchmark_scorers(
    model,
    train_loader,
    val_loader,
    test_loader,
    device,
    metric: str = "F1",
    num_steps: int = 1000,
    logger=None,
    show_all_tables: bool = True,
):
    train_scores, train_y = _collect_scores(model, train_loader, device)
    val_scores, val_y = _collect_scores(model, val_loader, device)
    test_scores, test_y = _collect_scores(model, test_loader, device)

    if "Latent Norm ||z||^2" in test_scores:
        tr_mse = train_scores["MSE (baseline)"][train_y == 0]
        tr_z = train_scores["Latent Norm ||z||^2"][train_y == 0]

        mse_mean, mse_std = tr_mse.mean(), tr_mse.std() + 1e-12
        z_mean, z_std = tr_z.mean(), tr_z.std() + 1e-12

        def _combine(s_dict, lam=0.18):
            mse_n = (s_dict["MSE (baseline)"] - mse_mean) / mse_std
            z_n = (s_dict["Latent Norm ||z||^2"] - z_mean) / z_std
            return mse_n + lam * z_n

        combo_name = "Z(MSE) + 0.18*Z(||z||^2)"
        train_scores[combo_name] = _combine(train_scores)
        val_scores[combo_name] = _combine(val_scores)
        test_scores[combo_name] = _combine(test_scores)

    rows = []
    best_f1 = -1.0
    best_metric = None
    summary_tables = {}
    results = {}

    for name in test_scores:
        tr_s = train_scores[name][train_y == 0]
        va_s, te_s = val_scores[name], test_scores[name]
        print(f"\n[---------- {name}-----------]\n")
        # Use your existing tune_threshold function
        res = tune_threshold(
            val_errors=va_s,
            val_labels=val_y,
            num_steps=num_steps,
            logger=logger,
            metric=metric,
        )
        opt_thresh = res["optimal_threshold"]

        # Evaluate on test set
        preds = (te_s > opt_thresh).astype(int)
        prec = precision_score(test_y, preds, zero_division=0)
        rec = recall_score(test_y, preds, zero_division=0)
        f1 = f1_score(test_y, preds, zero_division=0)
        roc = roc_auc_score(test_y, te_s)
        pr = average_precision_score(test_y, te_s)

        rows.append((name, prec, rec, f1, roc, pr, opt_thresh))

        if f1 > best_f1:
            best_f1 = f1
            best_metric = name

        summary_tables[name] = _error_summary_df(
            tr_s,
            va_s[val_y == 0],
            te_s[test_y == 0],
            va_s[val_y == 1],
            te_s[test_y == 1],
        )

        results[name] = {
        "train_errors": tr_s,
        "val_errors": va_s,
        "val_labels": val_y,
        "test_errors": te_s,
        "test_labels": test_y,
        "thresholds": res,
    }

    # Print comparison summary table
    header = f"\n{'Metric':<22} | {'Prec':>7} | {'Rec':>7} | {'F1':>7} | {'ROC-AUC':>8} | {'PR-AUC':>8} | {'Val Thresh':>10}\n" + "-" * 86
    lines = [header]
    for name, prec, rec, f1, roc, pr, opt_thresh in rows:
        lines.append(
            f"{name:<22} | {prec:>7.4f} | {rec:>7.4f} | {f1:>7.4f} | {roc:>8.4f} | {pr:>8.4f} | {opt_thresh:>10.6f}"
        )
    table_msg = "\n".join(lines)
    logger.log(table_msg) if logger else print(table_msg)

    # Print [Reconstruction Error Summary] tables
    metrics_to_show = list(summary_tables.keys()) if show_all_tables else [best_metric]
    for name in metrics_to_show:
        msg = (
            f"\n[Reconstruction Error Summary - {name}]\n"
            + summary_tables[name].to_string(index=False, float_format=lambda x: f"{x:.6f}")
        )
        logger.log(msg) if logger else print(msg)

    return results,best_metric



def plot_scorer_diagnostics(results: dict, metric_name: str):
    data = results[metric_name]
    train_errors = data["train_errors"]
    val_errors, val_labels = data["val_errors"], data["val_labels"]
    test_errors, test_labels = data["test_errors"], data["test_labels"]
    opt_thresh = data["thresholds"]["optimal_threshold"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    use_log = min(g.min() for g in [train_errors, val_errors, test_errors]) > 0
    # --- Left: Inference Error by Split (log scale) ---
    raw_groups = [
        train_errors,
        val_errors[val_labels == 0],
        test_errors[test_labels == 0],
        val_errors[val_labels == 1],
        test_errors[test_labels == 1],
    ]
    groups = [np.clip(g, 1e-12, None) for g in raw_groups] if use_log else raw_groups

    group_labels = ["Train (0)", "Val (0)", "Test (0)", "Val (1)", "Test (1)"]

    bp = axes[0].boxplot(
        groups,
        tick_labels=group_labels,
        patch_artist=True,
        flierprops=dict(marker=".", markersize=3, alpha=0.35),
    )

    colors = ["steelblue", "darkorange", "cornflowerblue", "crimson", "firebrick"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    axes[0].axhline(
        max(opt_thresh, 1e-12) if use_log else opt_thresh,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=f"Optimal Threshold ({opt_thresh:.6f})",
    )

    if use_log:
        axes[0].set_yscale("log")
        axes[0].set_ylabel(f"{metric_name} (log scale)")
    else:
        axes[0].set_ylabel(metric_name)
    axes[0].set_title(f"{metric_name} by Split")
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.3)

    # --- Right: Precision-Recall Curves (Val vs. Test) ---
    val_prec, val_rec, _ = precision_recall_curve(val_labels, val_errors)
    test_prec, test_rec, _ = precision_recall_curve(test_labels, test_errors)

    val_pr_auc = average_precision_score(val_labels, val_errors)
    test_pr_auc = average_precision_score(test_labels, test_errors)

    axes[1].plot(val_rec, val_prec, color="green", linewidth=2, label=f"Val PR-AUC = {val_pr_auc:.4f}")
    axes[1].plot(test_rec, test_prec, color="crimson", linewidth=2, linestyle="--", label=f"Test PR-AUC = {test_pr_auc:.4f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_xlim(0, 1.02)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title(f"Precision-Recall Curve ({metric_name})")
    axes[1].legend(loc="lower left")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()