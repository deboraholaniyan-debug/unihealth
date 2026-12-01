
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\audio\icbhi\processed_16khz"
)

MANIFEST_PATH = DATA_ROOT / "icbhi_16khz_manifest.csv"
OUTPUT_DIR = DATA_ROOT / "wav2vec2_embeddings"

MODEL_NAME = "facebook/wav2vec2-base"
TARGET_SAMPLE_RATE = 16000
DEFAULT_BATCH_SIZE = 4
SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract frozen wav2vec 2.0 embeddings for ICBHI cycles."
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    embedding_path = OUTPUT_DIR / "wav2vec2_embeddings.npy"
    output_manifest_path = OUTPUT_DIR / "wav2vec2_embedding_manifest.csv"
    metadata_path = OUTPUT_DIR / "extraction_metadata.json"

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    if (
        not args.force
        and embedding_path.exists()
        and output_manifest_path.exists()
        and metadata_path.exists()
    ):
        print("Existing embeddings found.")
        print(f"Embeddings: {embedding_path}")
        print(f"Manifest: {output_manifest_path}")
        print("Use --force to extract them again.")
        return

    frame = pd.read_csv(MANIFEST_PATH, low_memory=False)

    required_columns = {
        "cycle_id",
        "patient_id",
        "split",
        "cycle_label",
        "cycle_label_name",
        "audio_path",
        "target_sample_rate",
    }

    missing = required_columns.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing manifest columns: {sorted(missing)}")

    if frame.empty:
        raise ValueError("The input manifest is empty.")

    if frame["cycle_id"].duplicated().any():
        raise ValueError("Duplicate cycle_id values found.")

    if frame["audio_path"].isna().any():
        raise ValueError("Missing audio paths found.")

    if not frame["target_sample_rate"].eq(TARGET_SAMPLE_RATE).all():
        raise ValueError("Not all segments have a 16 kHz target sample rate.")

    valid_splits = {"train", "validation", "test"}
    if not set(frame["split"].unique()).issubset(valid_splits):
        raise ValueError("Unexpected split value in manifest.")

    # Verify that patient-level partitions remain disjoint.
    patient_sets = {
        split: set(frame.loc[frame["split"] == split, "patient_id"])
        for split in valid_splits
    }

    for first, second in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:
        overlap = patient_sets[first].intersection(patient_sets[second])
        if overlap:
            raise ValueError(
                f"Patient leakage between {first} and {second}: {len(overlap)}"
            )

    print("=" * 68)
    print("UNIHealth WAV2VEC 2.0 EMBEDDING EXTRACTION")
    print("=" * 68)
    print(f"Cycles: {len(frame):,}")
    print(f"Model: {MODEL_NAME}")
    print(f"Batch size: {args.batch_size}")
    print("Device: CPU")

    print("\nLoading pretrained wav2vec 2.0 model...")

    feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)

    model = Wav2Vec2Model.from_pretrained(MODEL_NAME)
    model.eval()
    model.to("cpu")

    for parameter in model.parameters():
        parameter.requires_grad = False

    embedding_dim = int(model.config.hidden_size)

    print(f"Backbone hidden dimension: {embedding_dim}")

    # Keep manifest order unchanged so each embedding row maps exactly
    # to the corresponding row in the output manifest.
    all_embeddings = []

    paths = frame["audio_path"].astype(str).tolist()

    with torch.inference_mode():
        for start in tqdm(
            range(0, len(frame), args.batch_size),
            desc="Extracting embeddings",
        ):
            batch_paths = paths[start:start + args.batch_size]
            waveforms = []

            for audio_path in batch_paths:
                path = Path(audio_path)

                if not path.exists():
                    raise FileNotFoundError(f"Audio file not found: {path}")

                waveform, sample_rate = sf.read(
                    str(path),
                    dtype="float32",
                    always_2d=False,
                )

                if waveform.ndim != 1:
                    raise ValueError(
                        f"Expected mono audio, received shape {waveform.shape}: {path}"
                    )

                if sample_rate != TARGET_SAMPLE_RATE:
                    raise ValueError(
                        f"Unexpected sample rate {sample_rate}: {path}"
                    )

                if len(waveform) == 0 or not np.isfinite(waveform).all():
                    raise ValueError(f"Invalid waveform: {path}")

                waveforms.append(waveform)

            inputs = feature_extractor(
                waveforms,
                sampling_rate=TARGET_SAMPLE_RATE,
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            )

            input_values = inputs["input_values"].to("cpu")
            raw_attention_mask = inputs.get("attention_mask")

            # The standard facebook/wav2vec2-base checkpoint uses
            # group-normalised feature extraction. For this configuration,
            # do not pass an attention mask into the backbone.
            model_kwargs = {"input_values": input_values}

            if (
                raw_attention_mask is not None
                and getattr(model.config, "feat_extract_norm", "group") == "layer"
            ):
                model_kwargs["attention_mask"] = raw_attention_mask

            outputs = model(**model_kwargs)
            hidden = outputs.last_hidden_state

            if raw_attention_mask is not None:
                input_lengths = raw_attention_mask.sum(dim=1)

                output_lengths = model._get_feat_extract_output_lengths(
                    input_lengths
                )

                output_lengths = output_lengths.clamp(
                    min=1,
                    max=hidden.shape[1],
                )

                positions = torch.arange(hidden.shape[1]).unsqueeze(0)
                valid_mask = positions < output_lengths.unsqueeze(1)

                valid_mask = valid_mask.to(hidden.dtype).unsqueeze(-1)

                pooled = (
                    (hidden * valid_mask).sum(dim=1)
                    / valid_mask.sum(dim=1).clamp(min=1.0)
                )
            else:
                pooled = hidden.mean(dim=1)

            pooled = pooled.cpu().numpy().astype(np.float32)

            if not np.isfinite(pooled).all():
                raise ValueError("Non-finite embeddings encountered.")

            all_embeddings.append(pooled)

    embeddings = np.concatenate(all_embeddings, axis=0)

    if embeddings.shape != (len(frame), embedding_dim):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Final embedding matrix contains non-finite values.")

    # Save in the same order as the original manifest.
    np.save(embedding_path, embeddings)

    output_manifest = frame.copy().reset_index(drop=True)
    output_manifest["embedding_row"] = np.arange(len(output_manifest))

    output_manifest.to_csv(output_manifest_path, index=False)

    metadata = {
        "model_name": MODEL_NAME,
        "embedding_dimension": embedding_dim,
        "number_of_cycles": int(len(frame)),
        "target_sample_rate": TARGET_SAMPLE_RATE,
        "batch_size": args.batch_size,
        "device": "cpu",
        "pooling": "masked_mean_pooling",
        "backbone_frozen": True,
        "seed": SEED,
        "embedding_file": str(embedding_path),
        "manifest_file": str(output_manifest_path),
        "patient_grouped_splits_preserved": True,
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 68)
    print("EMBEDDING EXTRACTION SUMMARY")
    print("=" * 68)
    print(f"Embedding matrix: {embeddings.shape}")
    print(f"Embedding dimension: {embedding_dim}")
    print(f"Cycles processed: {len(embeddings):,}")
    print(f"Finite values: {np.isfinite(embeddings).all()}")
    print(f"Embeddings saved: {embedding_path}")
    print(f"Manifest saved: {output_manifest_path}")
    print(f"Metadata saved: {metadata_path}")
    print("\nSplit distribution:")
    print(output_manifest["split"].value_counts().to_string())
    print("\nEmbedding extraction completed successfully.")


if __name__ == "__main__":
    main()
