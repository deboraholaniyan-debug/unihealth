from __future__ import annotations

import argparse
from pathlib import Path

from unihealth.six_modal_poc import build_poc_batch, run_six_modality_poc


def main() -> int:
    parser = argparse.ArgumentParser(description="Run UniHealth six-modality fusion/prediction POC")
    parser.add_argument("--external-root", default=str(Path.home() / "Documents" / "UniHealth_Data"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default="outputs/six_modality_poc")
    args = parser.parse_args()

    project = Path.cwd().resolve()
    batch = build_poc_batch(project, args.external_root, seed=args.seed)
    report = run_six_modality_poc(
        batch=batch,
        image_checkpoint=Path(args.external_root) / "images/nih_chestxray/image_branch_results/nih_densenet121_image_branch_best.pt",
        audio_checkpoint=project / "models/icbhi_audio_branch.pt",
        clinical_checkpoint=project / "models/unihealth_supervised_best.pt",
        output_dir=project / args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
    )
    print("\n=== UNIHEALTH SIX-MODALITY POC ===")
    print(f"Status: {report['status']}")
    print(f"Labelled landmarks: {report['n_total_labelled_landmarks']}")
    print(f"Train/test: {report['n_train']}/{report['n_test']} (patient grouped)")
    print(f"Fused representation: {report['fused_embedding_shape']}")
    print("Mean fusion weights:")
    for name, value in report["mean_test_fusion_weights"].items():
        print(f"  {name:16s} {value:.4f}")
    print("Diagnostic metrics only:")
    for name, value in report["metrics"].items():
        print(f"  {name}: {value:.4f}")
    print(f"\nOutputs: {project / args.output_dir}")
    print("WARNING: synthetic cross-cohort alignment; not clinical performance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
