import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import butter, sosfiltfilt, welch, detrend

INPUT_DIR = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\video\quality_assessment\rppg_roi_signals"
)

OUTPUT_DIR = INPUT_DIR / "signal_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REGIONS = ["forehead", "left_cheek", "right_cheek"]
CHANNELS = ["R", "G", "B"]

LOW_HZ = 0.7
HIGH_HZ = 3.0
WINDOW_SECONDS = 1.6
SEGMENT_SECONDS = 30
SEGMENT_STEP_SECONDS = 15

def pos_signal(rgb, fps):
    """
    Plane-Orthogonal-to-Skin projection.
    Input shape: samples x 3 (RGB).
    """
    n = len(rgb)
    window = max(2, int(round(WINDOW_SECONDS * fps)))
    pulse = np.zeros(n, dtype=float)
    weights = np.zeros(n, dtype=float)

    for start in range(0, n - window + 1, max(1, window // 2)):
        end = start + window
        block = rgb[start:end].astype(float).T

        means = np.mean(block, axis=1, keepdims=True)
        if np.any(means <= 0):
            continue

        normalized = block / means

        s1 = normalized[1] - normalized[2]
        s2 = -2 * normalized[0] + normalized[1] + normalized[2]

        std2 = np.std(s2)
        if std2 < 1e-8:
            continue

        alpha = np.std(s1) / std2
        h = s1 + alpha * s2
        h -= np.mean(h)

        pulse[start:end] += h
        weights[start:end] += 1

    valid = weights > 0
    pulse[valid] /= weights[valid]

    if not np.all(valid):
        indices = np.arange(n)
        pulse = np.interp(
            indices, indices[valid], pulse[valid]
        )

    return pulse


def analyse_signal(signal, fps):
    signal = np.asarray(signal, dtype=float)

    if len(signal) < int(fps * 20):
        return None

    signal = detrend(signal)

    sos = butter(
        3, [LOW_HZ, HIGH_HZ],
        btype="bandpass", fs=fps, output="sos"
    )

    try:
        filtered = sosfiltfilt(sos, signal)
    except ValueError:
        return None

    nperseg = min(len(filtered), int(fps * 20))

    frequencies, power = welch(
        filtered,
        fs=fps,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant"
    )

    band = (
        (frequencies >= LOW_HZ) &
        (frequencies <= HIGH_HZ)
    )

    if np.sum(band) < 3:
        return None

    f = frequencies[band]
    p = power[band]

    peak_index = np.argmax(p)
    peak_frequency = f[peak_index]
    peak_power = p[peak_index]

    # Power in a narrow neighbourhood around the dominant peak
    peak_region = np.abs(f - peak_frequency) <= 0.1
    background_region = ~peak_region

    peak_energy = np.sum(p[peak_region])
    background_energy = np.sum(p[background_region])

    snr_db = 10 * np.log10(
        (peak_energy + 1e-12) /
        (background_energy + 1e-12)
    )

    concentration = peak_energy / (np.sum(p) + 1e-12)

    return {
        "dominant_frequency_hz": float(peak_frequency),
        "estimated_bpm": float(peak_frequency * 60),
        "peak_power": float(peak_power),
        "snr_db": float(snr_db),
        "spectral_concentration": float(concentration)
    }


def segment_analysis(signal, fps, filename, region, method):
    results = []

    segment_length = int(SEGMENT_SECONDS * fps)
    step = int(SEGMENT_STEP_SECONDS * fps)

    for start in range(0, len(signal) - segment_length + 1, step):
        end = start + segment_length
        result = analyse_signal(signal[start:end], fps)

        if result is None:
            continue

        result.update({
            "video": filename,
            "region": region,
            "method": method,
            "start_seconds": start / fps,
            "end_seconds": end / fps
        })

        results.append(result)

    return results


files = sorted(INPUT_DIR.glob("*_rgb_signals.csv"))

if not files:
    raise FileNotFoundError(
        f"No RGB signal CSV files found in {INPUT_DIR}"
    )

overall_results = []
segment_results = []

for file in files:
    print(f"\nAnalysing: {file.name}")
    df = pd.read_csv(file)

    if len(df) < 600:
        print("Insufficient samples; skipping.")
        continue

    times = df["time_seconds"].to_numpy()
    fps = 1.0 / np.median(np.diff(times))

    if not np.isfinite(fps) or fps <= 0:
        print("Invalid sampling frequency; skipping.")
        continue

    filename = file.name.replace("_rgb_signals.csv", "")

    for region in REGIONS:
        columns = [f"{region}_{c}" for c in CHANNELS]

        if not all(c in df.columns for c in columns):
            continue

        rgb = df[columns].to_numpy(dtype=float)

        if not np.isfinite(rgb).all():
            print(f"Missing RGB values: {region}")
            continue

        # POS-based signal
        pos = pos_signal(rgb, fps)

        # Green channel as a simple comparison
        green = rgb[:, 1]

        for method, signal in [
            ("POS", pos),
            ("Green", green)
        ]:
            result = analyse_signal(signal, fps)

            if result is None:
                continue

            result.update({
                "video": filename,
                "region": region,
                "method": method,
                "sampling_rate_hz": fps,
                "duration_seconds": len(signal) / fps
            })

            overall_results.append(result)

            segment_results.extend(
                segment_analysis(
                    signal, fps, filename, region, method
                )
            )

            print(
                f"  {region:12s} {method:6s} "
                f"BPM={result['estimated_bpm']:.1f}, "
                f"SNR={result['snr_db']:.2f} dB"
            )

overall = pd.DataFrame(overall_results)
segments = pd.DataFrame(segment_results)

overall.to_csv(
    OUTPUT_DIR / "rppg_overall_metrics.csv",
    index=False
)

segments.to_csv(
    OUTPUT_DIR / "rppg_segment_metrics.csv",
    index=False
)

if not overall.empty:
    print("\n========== OVERALL SIGNAL METRICS ==========")
    print(
        overall[
            ["video", "region", "method",
             "estimated_bpm", "snr_db",
             "spectral_concentration"]
        ].to_string(index=False)
    )

print("\n========== SEGMENT SUMMARY ==========")

if not segments.empty:
    stability = (
        segments.groupby(
            ["video", "region", "method"]
        )
        .agg(
            segments=("estimated_bpm", "count"),
            median_bpm=("estimated_bpm", "median"),
            bpm_std=("estimated_bpm", "std"),
            median_snr_db=("snr_db", "median"),
            median_concentration=("spectral_concentration", "median")
        )
        .reset_index()
    )

    stability.to_csv(
        OUTPUT_DIR / "rppg_stability_summary.csv",
        index=False
    )

    print(stability.to_string(index=False))

print(f"\nResults saved in: {OUTPUT_DIR}")
