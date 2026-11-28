"""Orchestrate Stage B (fine-tuning depth study) and Stage C (custom head & FishLensFusion ablations)."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.train import train_run
from src.utils import PROJECT_ROOT, configure_local_caches, load_config

CNN_BACKBONES = {"resnet50", "efficientnet_b0", "mobilenetv3_large_100", "convnext_tiny"}
VIT_BACKBONES = {"vit_base_patch16_224", "swin_tiny_patch4_window7_224"}


def select_stage_b_candidates(stage_a_csv: Path) -> list[str]:
    """Select top 3 backbones from Stage A validation Macro-F1, mixing CNN and ViT."""
    df = pd.read_csv(stage_a_csv)
    best_per_bb = df.groupby("backbone", as_index=False)["val_macro_f1"].max().sort_values("val_macro_f1", ascending=False)
    ordered = best_per_bb["backbone"].tolist()

    top_cnns = [b for b in ordered if b in CNN_BACKBONES]
    top_vits = [b for b in ordered if b in VIT_BACKBONES]

    chosen: list[str] = []
    if top_vits:
        chosen.append(top_vits[0])
    for b in top_cnns:
        if len(chosen) < 3:
            chosen.append(b)
    for b in ordered:
        if b not in chosen and len(chosen) < 3:
            chosen.append(b)
    return chosen


def save_comparison_chart(df: pd.DataFrame, out_path: Path) -> None:
    """Save a clean horizontal bar chart comparing Stage B & C validation Macro-F1."""
    plot_df = df.sort_values("best_val_macro_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(5, 0.45 * len(plot_df))))
    colors = ["#4C78A8" if s == "B" else "#F58518" for s in plot_df["stage"]]
    ax.barh(plot_df["run_name"], plot_df["best_val_macro_f1"], color=colors)
    ax.set_xlabel("Validation Macro-F1")
    ax.set_title("FishLens Stage B (blue) vs Stage C (orange) Validation Macro-F1")
    xmin = max(0.85, float(plot_df["best_val_macro_f1"].min()) - 0.01)
    ax.set_xlim(xmin, 1.002)
    for i, v in enumerate(plot_df["best_val_macro_f1"]):
        ax.text(v + 0.0005, i, f"{v:.4f}", va="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_cached(cfg: dict[str, Any], run_name: str, cache_path: Path, results_map: dict[str, Any]) -> dict[str, Any]:
    """Run training or reuse cached result when resuming."""
    ckpt_path = PROJECT_ROOT / cfg["paths"]["models_dir"] / f"{run_name}_best.pt"
    if run_name in results_map and ckpt_path.exists():
        print(f"[resume skip] {run_name} already completed (val_macro_f1={results_map[run_name]['best_val_macro_f1']:.4f})")
        return results_map[run_name]
    res = train_run(cfg, run_name=run_name)
    results_map[run_name] = res
    cache_path.write_text(json.dumps(results_map, indent=2), encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage B and Stage C experiments.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()

    configure_local_caches()
    base_cfg = load_config(args.config)
    stage_a_csv = PROJECT_ROOT / "artifacts" / "stage_a_results.csv"
    candidates = select_stage_b_candidates(stage_a_csv)
    print(f"Stage B selected top-3 backbones (from Stage A validation Macro-F1): {candidates}")

    cache_path = PROJECT_ROOT / "artifacts" / "stage_bc_cache.json"
    results_map: dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    # === STAGE B: Fine-tuning depth study ===
    stage_b_rows: list[dict[str, Any]] = []
    for bb in candidates:
        for mode in ("partial", "full"):
            cfg = copy.deepcopy(base_cfg)
            t = cfg["training"]
            t["stage"] = "B"
            t["backbone"] = bb
            t["fusion_type"] = "none"
            t["pooling_type"] = "avg"
            t["head_type"] = "linear"
            t["unfreeze_mode"] = mode
            t["unfrozen_blocks"] = 2
            t["epochs"] = args.epochs
            t["warmup_epochs"] = 1 if mode == "full" else 0
            t["batch_size"] = args.batch_size
            t["lr"] = 2e-4 if mode == "full" else 3e-4
            t["backbone_lr_mult"] = 0.1 if mode == "full" else 0.2
            t["early_stopping_patience"] = 4

            run_name = f"stageB_{bb}_{mode}"
            res = run_cached(cfg, run_name, cache_path, results_map)
            res["backbone_name"] = bb
            stage_b_rows.append(res)

    stage_b_df = pd.DataFrame(stage_b_rows).sort_values("best_val_macro_f1", ascending=False).reset_index(drop=True)
    stage_b_df.to_csv(PROJECT_ROOT / "artifacts" / "stage_b_results.csv", index=False)

    best_b = stage_b_df.iloc[0]
    best_bb = str(best_b["backbone_name"])
    best_mode = str(best_b["unfreeze_mode"])

    cnn_rows = stage_b_df[stage_b_df["backbone_name"].isin(CNN_BACKBONES)]
    vit_rows = stage_b_df[stage_b_df["backbone_name"].isin(VIT_BACKBONES)]
    best_cnn = str(cnn_rows.iloc[0]["backbone_name"]) if len(cnn_rows) else "convnext_tiny"
    best_vit = str(vit_rows.iloc[0]["backbone_name"]) if len(vit_rows) else "vit_base_patch16_224"

    print(f"\nStage B winner: {best_bb} ({best_mode}) val_macro_f1={best_b['best_val_macro_f1']:.4f}")
    print(f"Best CNN={best_cnn}, Best ViT={best_vit} -> proceeding to Stage C!")

    # === STAGE C: Custom head + pooling + FishLensFusion ===
    ablation_rows: list[dict[str, Any]] = [
        {
            **best_b.to_dict(),
            "ablation_step": f"1. Baseline ({best_bb}, avg + linear)",
        }
    ]

    # C1: Custom FishLensHead with avg pooling
    cfg_c1 = copy.deepcopy(base_cfg)
    t = cfg_c1["training"]
    t.update(
        {
            "stage": "C",
            "backbone": best_bb,
            "fusion_type": "none",
            "pooling_type": "avg",
            "head_type": "custom",
            "unfreeze_mode": best_mode,
            "unfrozen_blocks": 2,
            "epochs": args.epochs,
            "warmup_epochs": 1 if best_mode == "full" else 0,
            "batch_size": args.batch_size,
            "lr": 2e-4 if best_mode == "full" else 3e-4,
            "backbone_lr_mult": 0.1 if best_mode == "full" else 0.2,
            "early_stopping_patience": 4,
        }
    )
    res_c1 = run_cached(cfg_c1, f"stageC_{best_bb}_avg_customhead", cache_path, results_map)
    ablation_rows.append({**res_c1, "ablation_step": f"2. + FishLensHead ({best_bb}, avg)"})

    # C2: Custom FishLensHead + GeM (CNN) or AttentionPool (ViT)
    custom_pool = "gem" if best_bb in CNN_BACKBONES else "attn"
    cfg_c2 = copy.deepcopy(cfg_c1)
    cfg_c2["training"]["pooling_type"] = custom_pool
    res_c2 = run_cached(cfg_c2, f"stageC_{best_bb}_{custom_pool}_customhead", cache_path, results_map)
    ablation_rows.append({**res_c2, "ablation_step": f"3. + {custom_pool.upper()} pooling + FishLensHead"})

    # C3-C5: FishLens-Fusion variants (concat, gated, cross_attn)
    for idx, ftype in enumerate(("concat", "gated", "cross_attn"), start=4):
        cfg_f = copy.deepcopy(base_cfg)
        tf = cfg_f["training"]
        tf.update(
            {
                "stage": "C",
                "fusion_type": ftype,
                "cnn_backbone": best_cnn,
                "vit_backbone": best_vit,
                "unfreeze_mode": "partial",
                "unfrozen_blocks": 2,
                "epochs": args.epochs,
                "warmup_epochs": 0,
                "batch_size": args.batch_size,
                "lr": 3e-4,
                "backbone_lr_mult": 0.2,
                "early_stopping_patience": 4,
            }
        )
        res_f = run_cached(cfg_f, f"stageC_fusion_{ftype}", cache_path, results_map)
        ablation_rows.append(
            {**res_f, "ablation_step": f"{idx}. FishLensFusion ({ftype}: {best_cnn} + {best_vit})"}
        )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(PROJECT_ROOT / "artifacts" / "ablation_val.csv", index=False)

    all_bc_df = pd.DataFrame(stage_b_rows + ablation_rows[1:]).sort_values("best_val_macro_f1", ascending=False).reset_index(drop=True)
    all_bc_df.to_csv(PROJECT_ROOT / "artifacts" / "model_comparison_val.csv", index=False)

    screenshots_dir = PROJECT_ROOT / base_cfg["paths"]["screenshots_dir"]
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    save_comparison_chart(all_bc_df, screenshots_dir / "training_result.png")

    print("\n=== STAGE B + STAGE C VALIDATION LEADERBOARD ===")
    cols = ["run_name", "stage", "best_val_macro_f1", "val_accuracy", "val_lowest_class_f1", "gpu_latency_ms", "total_params"]
    print(all_bc_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
