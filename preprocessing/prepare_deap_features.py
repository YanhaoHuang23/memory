import os
import json
import argparse
import pickle
from typing import List, Tuple

import numpy as np
from scipy.io import loadmat
from scipy.signal import welch


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def parse_bands(band_str: str) -> List[Tuple[str, float, float]]:
    bands = []
    for item in band_str.split(","):
        name, rng = item.split(":")
        low, high = rng.split("-")
        bands.append((name.strip(), float(low), float(high)))
    return bands


def threshold_label(score: float) -> int:
    """
    Final label rule requested by user:
      score <= 4 -> 0
      score > 4  -> 1
    """
    return int(float(score) > 4.0)


def compute_bandpower_windows(
    eeg_ct: np.ndarray,
    fs: float,
    bands: List[Tuple[str, float, float]],
    window_sec: float,
    step_sec: float,
) -> np.ndarray:
    """
    eeg_ct: [C, T]
    returns: [num_windows, C, num_bands]
    """
    C, T = eeg_ct.shape
    win = int(round(window_sec * fs))
    step = int(round(step_sec * fs))

    if T < win:
        return np.zeros((0, C, len(bands)), dtype=np.float32)

    feats = []
    for start in range(0, T - win + 1, step):
        seg = eeg_ct[:, start:start + win]  # [C, win]
        freqs, psd = welch(seg, fs=fs, nperseg=min(win, 256), axis=-1)

        ch_feats = []
        for _, low, high in bands:
            mask = (freqs >= low) & (freqs < high)
            if not np.any(mask):
                bp = np.zeros((C,), dtype=np.float32)
            else:
                bp = np.log(np.trapz(psd[:, mask], freqs[mask], axis=-1) + 1e-8).astype(np.float32)
            ch_feats.append(bp)

        feats.append(np.stack(ch_feats, axis=-1))  # [C, num_bands]

    return np.stack(feats, axis=0).astype(np.float32)


def compute_bandpower_full_segment(
    eeg_ct: np.ndarray,
    fs: float,
    bands: List[Tuple[str, float, float]],
) -> np.ndarray:
    """
    Compute one bandpower reference for the whole baseline segment.

    eeg_ct: [C, T]
    return: [C, num_bands]
    """
    C, T = eeg_ct.shape
    freqs, psd = welch(eeg_ct, fs=fs, nperseg=min(T, 256), axis=-1)

    ch_feats = []
    for _, low, high in bands:
        mask = (freqs >= low) & (freqs < high)
        if not np.any(mask):
            bp = np.zeros((C,), dtype=np.float32)
        else:
            bp = np.log(np.trapz(psd[:, mask], freqs[mask], axis=-1) + 1e-8).astype(np.float32)
        ch_feats.append(bp)

    return np.stack(ch_feats, axis=-1).astype(np.float32)  # [C, num_bands]


def load_deap_subject(subject_path: str):
    """
    Support both:
      - .mat with variables {'data', 'labels'}
      - .dat (official python pickle files often named s01.dat, ...)
    Returns:
      data:   [40, 40, 8064]
      labels: [40, 4]
    """
    ext = os.path.splitext(subject_path)[1].lower()

    if ext == ".mat":
        z = loadmat(subject_path)
        if "data" not in z or "labels" not in z:
            raise KeyError(f"{subject_path} does not contain 'data' and 'labels'. Found keys: {list(z.keys())}")
        data = z["data"]
        labels = z["labels"]
    elif ext == ".dat":
        with open(subject_path, "rb") as f:
            z = pickle.load(f, encoding="latin1")
        if "data" not in z or "labels" not in z:
            raise KeyError(f"{subject_path} does not contain 'data' and 'labels'. Found keys: {list(z.keys())}")
        data = z["data"]
        labels = z["labels"]
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

    data = np.asarray(data, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)

    if data.shape != (40, 40, 8064):
        raise ValueError(f"Unexpected data shape {data.shape}, expected (40, 40, 8064)")
    if labels.shape[0] != 40 or labels.shape[1] < 4:
        raise ValueError(f"Unexpected labels shape {labels.shape}, expected (40, >=4)")

    return data, labels


def preprocess_deap_subject(
    subject_path: str,
    fs: float,
    label_mode: str,
    bands: List[Tuple[str, float, float]],
    window_sec: float,
    step_sec: float,
    use_baseline_correction: bool,
):
    """
    Input official preprocessed DEAP subject data:
      data: [40, 40, 8064]
      labels: [40, 4]

    We use:
      - first 32 channels only
      - first 3 sec as baseline
      - last 60 sec as stimulus

    Baseline correction strategy:
      - stimulus: sliding-window bandpower
      - baseline: whole 3-second segment -> one bandpower reference
      - corrected stimulus = stimulus_bandpower - baseline_bandpower
    """
    data, labels = load_deap_subject(subject_path)

    label_idx_map = {
        "valence": 0,
        "arousal": 1,
        "dominance": 2,
        "liking": 3,
    }
    if label_mode not in label_idx_map:
        raise ValueError(f"Unsupported label_mode={label_mode}")

    score_idx = label_idx_map[label_mode]

    xs, ys, trial_ids, raw_scores = [], [], [], []

    baseline_points = int(3 * fs)  # 384 if fs=128
    total_points = data.shape[-1]
    if total_points != 8064:
        raise ValueError(f"Expected 8064 points, got {total_points}")

    for t in range(40):
        trial = data[t]            # [40, 8064]
        eeg = trial[:32]           # [32, 8064]

        baseline = eeg[:, :baseline_points]   # [32, 384]
        stimulus = eeg[:, baseline_points:]   # [32, 7680]

        stim_feat = compute_bandpower_windows(
            stimulus, fs=fs, bands=bands, window_sec=window_sec, step_sec=step_sec
        )
        if stim_feat.shape[0] == 0:
            continue

        if use_baseline_correction:
            base_ref = compute_bandpower_full_segment(
                baseline, fs=fs, bands=bands
            )  # [32, num_bands]
            stim_feat = stim_feat - base_ref[None, :, :]

        score = float(labels[t, score_idx])
        label = threshold_label(score)

        xs.append(stim_feat.astype(np.float32))
        ys.append(np.full((stim_feat.shape[0],), label, dtype=np.int64))
        trial_ids.append(np.full((stim_feat.shape[0],), t, dtype=np.int64))
        raw_scores.append(np.full((stim_feat.shape[0],), score, dtype=np.float32))

    if len(xs) == 0:
        return {
            "x": np.zeros((0, 32, len(bands)), dtype=np.float32),
            "y": np.zeros((0,), dtype=np.int64),
            "trial_ids": np.zeros((0,), dtype=np.int64),
            "raw_scores": np.zeros((0,), dtype=np.float32),
        }

    x = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0)
    tid = np.concatenate(trial_ids, axis=0)
    rs = np.concatenate(raw_scores, axis=0)

    # no z-score here; do it inside LOSO fold using train subjects only
    return {"x": x, "y": y, "trial_ids": tid, "raw_scores": rs}


def subject_id_from_name(filename: str) -> int:
    stem = os.path.splitext(os.path.basename(filename))[0]
    digits = "".join([c for c in stem if c.isdigit()])
    if digits == "":
        raise ValueError(f"Cannot parse subject id from {filename}")
    return int(digits)


def main():
    parser = argparse.ArgumentParser(
        description="Convert DEAP official preprocessed subject files to NPZ format for LOSO training."
    )
    parser.add_argument("--input_dir", type=str, default="data/DEAP/preprocess/")
    parser.add_argument("--out_dir", type=str, default="data/DEAP/valence/")
    parser.add_argument(
        "--label_mode",
        type=str,
        default="valence",
        choices=["valence", "arousal", "dominance", "liking"]
    )
    parser.add_argument("--fs", type=float, default=128.0)
    parser.add_argument("--window_sec", type=float, default=4.0)
    parser.add_argument("--step_sec", type=float, default=2.0)
    parser.add_argument("--bands", type=str, default="theta:4-8,alpha:8-13,beta:13-30,gamma:30-45")
    parser.add_argument(
        "--no_baseline_correction",
        action="store_true",
        help="If set, do not subtract baseline bandpower reference from stimulus bandpower"
    )
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    bands = parse_bands(args.bands)

    files = sorted([
        f for f in os.listdir(args.input_dir)
        if f.lower().endswith(".dat") or f.lower().endswith(".mat")
    ])
    if len(files) == 0:
        raise FileNotFoundError(f"No .dat or .mat files found in {args.input_dir}")

    manifest = {
        "input_dir": args.input_dir,
        "out_dir": args.out_dir,
        "label_mode": args.label_mode,
        "label_rule": "score <= 4 -> 0, score > 4 -> 1",
        "fs": args.fs,
        "window_sec": args.window_sec,
        "step_sec": args.step_sec,
        "bands": bands,
        "baseline_correction": not args.no_baseline_correction,
        "baseline_correction_type": "whole_3s_baseline_bandpower_subtraction",
        "subjects": [],
    }

    for f in files:
        subject_path = os.path.join(args.input_dir, f)
        sid = subject_id_from_name(f)

        out = preprocess_deap_subject(
            subject_path=subject_path,
            fs=args.fs,
            label_mode=args.label_mode,
            bands=bands,
            window_sec=args.window_sec,
            step_sec=args.step_sec,
            use_baseline_correction=not args.no_baseline_correction,
        )

        save_path = os.path.join(args.out_dir, f"subject_{sid:02d}.npz")
        np.savez_compressed(
            save_path,
            x=out["x"],
            y=out["y"],
            trial_ids=out["trial_ids"],
            raw_scores=out["raw_scores"],
        )

        manifest["subjects"].append({
            "subject_id": sid,
            "source_file": f,
            "saved_file": os.path.basename(save_path),
            "num_samples": int(out["x"].shape[0]),
            "num_channels": int(out["x"].shape[1]) if out["x"].shape[0] > 0 else 32,
            "num_bands": int(out["x"].shape[2]) if out["x"].shape[0] > 0 else len(bands),
            "class_balance": {
                "0": int((out["y"] == 0).sum()),
                "1": int((out["y"] == 1).sum()),
            },
        })

        print(
            f"[subject {sid:02d}] samples={out['x'].shape[0]} "
            f"class0={(out['y'] == 0).sum()} class1={(out['y'] == 1).sum()} -> {save_path}"
        )

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\nSaved manifest:", manifest_path)


if __name__ == "__main__":
    main()