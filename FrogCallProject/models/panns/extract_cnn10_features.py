#!/usr/bin/env python3
"""
Colab:
  !git clone https://github.com/qiuqiangkong/audioset_tagging_cnn
  !pip install torchlibrosa librosa
  !wget -O Cnn10_mAP=0.380.pth "https://zenodo.org/records/3987831/files/Cnn10_mAP%3D0.380.pth?download=1"
  !python extract_cnn10_features.py --manifest /content/drive/MyDrive/.../manifest.csv \
        --checkpoint Cnn10_mAP=0.380.pth --panns-repo audioset_tagging_cnn \
        --out /content/drive/MyDrive/.../features
"""
import argparse
import json
import os
import sys

import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

# Official PANNs CNN10 hyper-parameters (must match the checkpoint)
PANNS_CFG = dict(sample_rate=32000, window_size=1024, hop_size=320,
                 mel_bins=64, fmin=50, fmax=14000, classes_num=527)
CLIP_SECONDS = 3.0
META_COLS = ["clip_id", "audio_path", "recording_id", "site", "split"]


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def load_cnn10(panns_repo, checkpoint_path, device):
    sys.path.insert(0, os.path.join(panns_repo, "pytorch"))
    sys.path.insert(0, os.path.join(panns_repo, "utils"))
    from models import Cnn10  # official implementation

    model = Cnn10(**PANNS_CFG)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    # spectrogram/logmel buffers are frozen and also stored in the checkpoint,
    # so a correct load has no missing/unexpected keys at all.
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch\n missing={missing}\n unexpected={unexpected}")
    print(f"[ok] loaded {os.path.basename(checkpoint_path)}: "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, all keys matched")
    model.to(device).eval()  # eval(): disables SpecAugment, mixup and dropout
    for p in model.parameters():  # frozen encoder
        p.requires_grad_(False)

    # capture fc1 input (pooled conv features) without editing official code
    feats = {}
    model.fc1.register_forward_hook(lambda m, inp, out: feats.__setitem__("pool", inp[0].detach()))
    return model, feats


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
class ClipDataset(Dataset):
    def __init__(self, paths, audio_root=None):
        self.paths = paths
        self.audio_root = audio_root
        self.n = int(round(CLIP_SECONDS * PANNS_CFG["sample_rate"]))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        if self.audio_root and not os.path.isabs(p):
            p = os.path.join(self.audio_root, p)
        try:
            # same loading as official PANNs inference: resample to 32 kHz, mono
            wav, _ = librosa.load(p, sr=PANNS_CFG["sample_rate"], mono=True)
            ok = True
        except Exception as e:  # keep going, report at the end
            print(f"[warn] failed to load {p}: {e}")
            wav, ok = np.zeros(self.n, np.float32), False
        # fixed length 3 s: pad with zeros / trim
        if len(wav) < self.n:
            wav = np.pad(wav, (0, self.n - len(wav)))
        wav = wav[: self.n].astype(np.float32)
        return torch.from_numpy(wav), ok


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--species-json", default=None, help="defaults to species.json next to manifest")
    ap.add_argument("--checkpoint", required=True, help="Cnn10_mAP=0.380.pth")
    ap.add_argument("--panns-repo", default="audioset_tagging_cnn")
    ap.add_argument("--out", required=True)
    ap.add_argument("--audio-root", default=None, help="prefix for relative audio_path values")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--save-audioset", action="store_true", help="also save 527-dim AudioSet probs")
    ap.add_argument("--limit", type=int, default=None, help="only first N clips (quick test)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] device={device}")
    os.makedirs(args.out, exist_ok=True)

    # ---- manifest + species ----
    man = pd.read_csv(args.manifest)
    missing = [c for c in META_COLS if c not in man.columns]
    if missing:
        sys.exit(f"[error] manifest missing columns {missing}")
    label_cols = [c for c in man.columns if c not in META_COLS]
    sp_json = args.species_json or os.path.join(os.path.dirname(args.manifest), "species.json")
    species = json.load(open(sp_json))["species"] if os.path.exists(sp_json) else label_cols
    if len(species) != len(label_cols):
        print(f"[warn] species.json has {len(species)} names but manifest has "
              f"{len(label_cols)} label columns {label_cols}")
    man = man[man.split.isin(args.splits)].reset_index(drop=True)
    if args.limit:
        man = man.head(args.limit)
    assert not man.clip_id.duplicated().any(), "duplicate clip_id in manifest"
    print(f"[info] {len(man)} clips  " + str(man.split.value_counts().to_dict()))

    # ---- model ----
    model, hook = load_cnn10(args.panns_repo, args.checkpoint, device)

    # ---- extract ----
    loader = DataLoader(ClipDataset(man.audio_path.tolist(), args.audio_root),
                        batch_size=args.batch_size, num_workers=args.num_workers,
                        shuffle=False, pin_memory=(device == "cuda"))
    pool, fc1, probs, oks = [], [], [], []
    with torch.inference_mode():
        for wav, ok in tqdm(loader, desc="CNN10"):
            out = model(wav.to(device))
            fc1.append(out["embedding"].cpu().numpy())
            pool.append(hook["pool"].cpu().numpy())
            if args.save_audioset:
                probs.append(out["clipwise_output"].cpu().numpy())
            oks.append(ok.numpy())
    pool, fc1, oks = np.concatenate(pool), np.concatenate(fc1), np.concatenate(oks)
    print(f"[info] emb_pool {pool.shape}, emb_fc1 {fc1.shape}, failed loads: {(~oks).sum()}")

    # ---- save ----
    arrays = dict(
        clip_id=man.clip_id.to_numpy(str), recording_id=man.recording_id.to_numpy(str),
        site=man.site.to_numpy(str), split=man.split.to_numpy(str),
        labels=man[label_cols].to_numpy(np.int8), label_cols=np.array(label_cols),
        species=np.array(species), emb_pool=pool.astype(np.float32),
        emb_fc1=fc1.astype(np.float32), load_ok=oks,
    )
    if args.save_audioset:
        arrays["audioset_probs"] = np.concatenate(probs).astype(np.float32)
    np.savez_compressed(os.path.join(args.out, "cnn10_features.npz"), **arrays)
    man[META_COLS].assign(row=np.arange(len(man)), load_ok=oks).to_csv(
        os.path.join(args.out, "cnn10_index.csv"), index=False)

    # ---- preprocessing details (task 14: save with the embeddings) ----
    import hashlib, subprocess, datetime
    md5 = hashlib.md5(open(args.checkpoint, "rb").read()).hexdigest()
    try:
        commit = subprocess.check_output(["git", "-C", args.panns_repo, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    details = dict(
        model="PANNs Cnn10 (official qiuqiangkong/audioset_tagging_cnn, pytorch/models.py)",
        panns_repo_commit=commit,
        checkpoint=os.path.basename(args.checkpoint), checkpoint_md5=md5,
        model_config=PANNS_CFG,
        audio=dict(loader=f"librosa {librosa.__version__} load(sr=32000, mono=True)",
                   target_sample_rate=PANNS_CFG["sample_rate"], channels="mono (channel average)",
                   clip_seconds=CLIP_SECONDS, length_fix="zero-pad end / trim to 96000 samples"),
        encoder="frozen (eval mode, requires_grad=False, inference_mode); no SpecAugment/mixup/dropout",
        embeddings=dict(emb_fc1="official output_dict['embedding'] = ReLU(fc1(pool)), 512-d",
                        emb_pool="input of fc1 = max+mean pooled conv_block4 features, 512-d"),
        manifest=os.path.abspath(args.manifest), splits=args.splits,
        n_clips=int(len(man)), n_failed_loads=int((~oks).sum()),
        species_order=species, label_cols=label_cols,
        torch=torch.__version__, device=device,
        created=datetime.datetime.now().isoformat(timespec="seconds"),
    )
    with open(os.path.join(args.out, "cnn10_preprocessing.json"), "w") as f:
        json.dump(details, f, indent=2)

    # ---- sanity check: does the pretrained model hear frogs/insects? ----
    labels_csv = os.path.join(args.panns_repo, "metadata", "class_labels_indices.csv")
    if args.save_audioset and os.path.exists(labels_csv):
        names = pd.read_csv(labels_csv)["display_name"].tolist()
        P = arrays["audioset_probs"]
        rows = []
        for i in range(min(20, len(man))):
            top = np.argsort(-P[i])[:5]
            rows.append(dict(clip_id=man.clip_id[i],
                             top5=" | ".join(f"{names[j]} {P[i, j]:.2f}" for j in top)))
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "sanity_top_audioset_labels.csv"), index=False)
        print(pd.DataFrame(rows).head(5).to_string(index=False))
    print(f"[done] saved to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
