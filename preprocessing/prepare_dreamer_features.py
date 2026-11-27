import os
import json
import argparse
from typing import Dict, List, Tuple, Any

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, iirnotch, welch


def set_seed(seed: int = 42):
    np.random.seed(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def maybe_transpose_eeg(x: np.ndarray, expected_channels: int = 14) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"EEG trial must be 2D, got shape={x.shape}")
    if x.shape[0] == expected_channels:
        return x
    if x.shape[1] == expected_channels:
        return x.T
    if x.shape[0] < x.shape[1]:
        return x
    return x.T


def bandpass_filter(
    x: np.ndarray,
    fs: float,
    low: float = 0.5,
    high: float = 45.0,
    order: int = 4
) -> np.ndarray:
    b, a = butter(order, [low / (fs / 2.0), high / (fs / 2.0)], btype="band")
    return filtfilt(b, a, x, axis=-1)


def notch_filter(
    x: np.ndarray,
    fs: float,
    freq: float = 50.0,
    q: float = 30.0
) -> np.ndarray:
    b, a = iirnotch(w0=freq / (fs / 2.0), Q=q)
    return filtfilt(b, a, x, axis=-1)


def common_average_reference(x: np.ndarray) -> np.ndarray:
    return x - x.mean(axis=0, keepdims=True)


def parse_bands(band_str: str) -> List[Tuple[str, float, float]]:
    bands = []
    for item in band_str.split(","):
        name, rng = item.split(":")
        low, high = rng.split("-")
        bands.append((name.strip(), float(low), float(high)))
    return bands


def compute_bandpower_windows(
    eeg_ct: np.ndarray,
    fs: float,
    bands: List[Tuple[str, float, float]],
    window_sec: float,
    step_sec: float,
) -> np.ndarray:
    """
    eeg_ct: [C, T]
    return: [num_windows, C, num_bands]
    """
    C, T = eeg_ct.shape
    win = int(round(window_sec * fs))
    step = int(round(step_sec * fs))

    if T < win:
        return np.zeros((0, C, len(bands)), dtype=np.float32)

    feats = []
    for start in range(0, T - win + 1, step):
        seg = eeg_ct[:, start:start + win]
        freqs, psd = welch(seg, fs=fs, nperseg=min(win, 256), axis=-1)

        ch_feats = []
        for _, low, high in bands:
            mask = (freqs >= low) & (freqs < high)
            if not np.any(mask):
                bp = np.zeros((C,), dtype=np.float32)
            else:
                bp = np.log(np.trapz(psd[:, mask], freqs[mask], axis=-1) + 1e-8).astype(np.float32)
            ch_feats.append(bp)

        # [C, num_bands]
        feats.append(np.stack(ch_feats, axis=-1))

    return np.stack(feats, axis=0).astype(np.float32)


def _get_nested(obj: Any, keys: List[str], default=None):
    for k in keys:
        if isinstance(obj, dict) and k in obj:
            return obj[k]
    return default


def load_dreamer_mat(mat_path: str):
    mat = loadmat(mat_path, simplify_cells=True)
    root = mat.get("DREAMER", mat)
    if isinstance(root, np.ndarray) and root.shape == ():
        root = root.item()
    if not isinstance(root, dict):
        raise ValueError("Could not parse DREAMER root as dict.")

    data = root.get("Data", None)
    eeg_fs = float(root.get("EEG_SamplingRate", root.get("EEG_Sam", 128)))

    if data is None:
        raise KeyError(f"Could not find 'Data' in DREAMER root. Keys: {list(root.keys())}")

    if isinstance(data, list):
        subjects = data
    elif isinstance(data, np.ndarray):
        subjects = data.tolist()
        if len(subjects) > 0 and isinstance(subjects[0], list):
            subjects = [s for row in subjects for s in (row if isinstance(row, list) else [row])]
    else:
        raise ValueError(f"Unsupported Data type: {type(data)}")

    return subjects, eeg_fs


def threshold_label(score: float, threshold: float) -> int:
    return int(float(score) >= float(threshold))


def preprocess_subject(
    subj: Dict[str, Any],
    fs: float,
    label_mode: str,
    threshold: float,
    bands: List[Tuple[str, float, float]],
    window_sec: float,
    step_sec: float,
    apply_notch: bool,
    apply_bandpass: bool,
    apply_car: bool,
    expected_channels: int = 14,
):
    eeg_struct = subj["EEG"]
    baseline_list = _get_nested(eeg_struct, ["baseline", "Baseline"])
    stimuli_list = _get_nested(eeg_struct, ["stimuli", "Stimuli"])

    if baseline_list is None or stimuli_list is None:
        raise KeyError(
            f"Could not find EEG baseline/stimuli. "
            f"EEG keys={list(eeg_struct.keys()) if isinstance(eeg_struct, dict) else type(eeg_struct)}"
        )

    score_key_map = {
        "valence": ["ScoreValence", "scoreValence", "Valence"],
        "arousal": ["ScoreArousal", "scoreArousal", "Arousal"],
        "dominance": ["ScoreDominance", "scoreDominance", "Dominance"],
    }
    scores = _get_nested(subj, score_key_map[label_mode])
    if scores is None:
        raise KeyError(f"Could not find score field for {label_mode}. Subject keys={list(subj.keys())}")
    scores = np.asarray(scores).reshape(-1)

    xs, ys, trial_ids, raw_scores = [], [], [], []
    n_trials = min(len(stimuli_list), len(baseline_list), len(scores))

    for t in range(n_trials):
        base = maybe_transpose_eeg(baseline_list[t], expected_channels=expected_channels)
        stim = maybe_transpose_eeg(stimuli_list[t], expected_channels=expected_channels)

        if apply_notch:
            base = notch_filter(base, fs=fs)
            stim = notch_filter(stim, fs=fs)
        if apply_bandpass:
            base = bandpass_filter(base, fs=fs)
            stim = bandpass_filter(stim, fs=fs)
        if apply_car:
            base = common_average_reference(base)
            stim = common_average_reference(stim)

        base_feat = compute_bandpower_windows(base, fs, bands, window_sec, step_sec)
        stim_feat = compute_bandpower_windows(stim, fs, bands, window_sec, step_sec)

        if stim_feat.shape[0] == 0:
            continue

        # baseline correction
        if base_feat.shape[0] > 0:
            base_ref = base_feat.mean(axis=0, keepdims=True)
            stim_feat = stim_feat - base_ref

        label = threshold_label(scores[t], threshold)

        xs.append(stim_feat.astype(np.float32))
        ys.append(np.full((stim_feat.shape[0],), label, dtype=np.int64))
        trial_ids.append(np.full((stim_feat.shape[0],), t, dtype=np.int64))
        raw_scores.append(np.full((stim_feat.shape[0],), float(scores[t]), dtype=np.float32))

    if len(xs) == 0:
        return {
            "x": np.zeros((0, expected_channels, len(bands)), dtype=np.float32),
            "y": np.zeros((0,), dtype=np.int64),
            "trial_ids": np.zeros((0,), dtype=np.int64),
            "raw_scores": np.zeros((0,), dtype=np.float32),
        }

    x = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0)
    tid = np.concatenate(trial_ids, axis=0)
    rs = np.concatenate(raw_scores, axis=0)

    # 注意：这里不再做 z-score
    return {"x": x, "y": y, "trial_ids": tid, "raw_scores": rs}


def main():
    parser = argparse.ArgumentParser(description="Prepare DREAMER EEG bandpower features for LOSO training.")
    parser.add_argument("--mat_path", type=str, default="data/DREAMER/DREAMER.mat")
    parser.add_argument("--out_dir", type=str, default="data/DREAMER/DREAMER_pre/valence")
    parser.add_argument("--label_mode", type=str, default="valence", choices=["valence", "arousal", "dominance"])
    parser.add_argument("--threshold", type=float, default=3.0)
    parser.add_argument("--window_sec", type=float, default=1.0)
    parser.add_argument("--step_sec", type=float, default=0.5)
    parser.add_argument("--bands", type=str, default="theta:4-8,alpha:8-13,beta:13-30,gamma:30-45")
    parser.add_argument("--no_notch", action="store_true")
    parser.add_argument("--no_bandpass", action="store_true")
    parser.add_argument("--no_car", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dir(args.out_dir)

    subjects, eeg_fs = load_dreamer_mat(args.mat_path)
    bands = parse_bands(args.bands)

    manifest = {
        "mat_path": args.mat_path,
        "num_subjects": len(subjects),
        "eeg_fs": eeg_fs,
        "label_mode": args.label_mode,
        "threshold": args.threshold,
        "window_sec": args.window_sec,
        "step_sec": args.step_sec,
        "bands": bands,
        "normalization": "none_in_preprocessing",
        "subjects": [],
    }

    for sid, subj in enumerate(subjects, start=1):
        out = preprocess_subject(
            subj=subj,
            fs=eeg_fs,
            label_mode=args.label_mode,
            threshold=args.threshold,
            bands=bands,
            window_sec=args.window_sec,
            step_sec=args.step_sec,
            apply_notch=not args.no_notch,
            apply_bandpass=not args.no_bandpass,
            apply_car=not args.no_car,
            expected_channels=14,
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
            "file": os.path.basename(save_path),
            "num_samples": int(out["x"].shape[0]),
            "num_channels": int(out["x"].shape[1]) if out["x"].shape[0] > 0 else 14,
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