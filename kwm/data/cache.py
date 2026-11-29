"""Precomputes frozen-encoder tokens for a dataset so training never runs the encoder (see docs/subsystems/perception.md).

Usage::

    python -m kwm.data.cache --root data/pusht_noise --out data/cache/pusht_dinowm_196 [--episodes 100]

For every episode of ``train/`` and ``val/`` this decodes the video, applies
DINO-WM's image pipeline, runs the frozen DINOv2 ViT-S/14 and saves the patch
tokens of **every env step** as ``<out>/<split>/episode_00000.pt`` with shape
(T, 196, 384) in float16. Every step is kept because training windows can
start at any offset. ``PushTTrajectories(cache_dir=out)`` reads them back.

Size: one frame is 196 x 384 x 2 bytes = 150 KB. pusht_noise has 18,500
episodes of 100-300 steps, so the full cache is several hundred GB. That is
why DINO-WM encodes frames on the fly instead. Use ``--episodes`` to cache a
subset, or train from video (``data.use_cache=false``). Reproducing DINO-WM's
planning result with its released checkpoint needs no cache at all.

The tokens are DINO-WM's 196-patch tokens (frames resized to 196 px), not the
256-patch tokens K-WM's own config describes; see
kwm/models/dino_wm/encoder.py.

For K-WM: K-WM is meant to train from cached tokens (its encoders are frozen,
docs/subsystems/perception.md "Feature cache"), so a K-WM cache would be
built the same way, with K-WM's encoder settings (224 px, 256 patches) and
possibly a fixed PCA (kwm/data/pca.py) applied afterwards.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from kwm.data.datasets import PushTTrajectories, read_video
from kwm.models.dino_wm.encoder import DinoV2Encoder, preprocess_frames


@torch.no_grad()
def build_cache(root: str | Path, out: str | Path, encoder: torch.nn.Module, episodes: int | None = None,
                batch_size: int = 256, device: str = "cpu", splits=("train", "val")) -> int:
    """Encode every frame of every episode. Skips episodes already cached. Returns the number written.

    Args:
        root: dataset folder holding train/ and val/.
        out: cache folder; tokens go to <out>/<split>/episode_00000.pt.
        encoder: maps (n, 3, 224, 224) images to (n, P, dim) tokens, e.g. DinoV2Encoder.
        episodes: only the first N episodes of each split.
        batch_size: frames per encoder call (bounds GPU memory).
        device: where the encoder runs.
        splits: which split folders to encode.
    """
    encoder = encoder.to(device).eval()
    written = 0
    for split in splits:
        trajs = PushTTrajectories(Path(root) / split, n_episodes=episodes)
        trajs.cache_dir = Path(out)  # only so trajs.cache_path() gives the output path
        (Path(out) / split).mkdir(parents=True, exist_ok=True)
        for idx in range(len(trajs)):
            path = trajs.cache_path(idx)
            if path.exists():
                continue  # resumable: a rerun only encodes what is missing
            # Every frame of the episode: (T, H, W, 3) uint8 -> (T, 3, 224, 224) in [-1, 1].
            images = preprocess_frames(torch.from_numpy(read_video(trajs.video_path(idx))))
            # Encode batch_size frames at a time, store as float16 to halve the disk
            # size, and join the batches back into (T, P, dim).
            tokens = torch.cat([encoder(images[i : i + batch_size].to(device)).half().cpu()
                                for i in range(0, len(images), batch_size)])
            torch.save(tokens, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").rename(path)  # never leave a half-written file behind
            written += 1
    return written


def main() -> None:
    """Command-line entry point; the flags mirror ``build_cache``'s arguments."""
    # The description is the first paragraph of this module's docstring.
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", default="data/pusht_noise")
    p.add_argument("--out", default="data/cache/pusht_dinowm_196")
    p.add_argument("--episodes", type=int, default=None, help="only the first N episodes of each split")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    n = build_cache(args.root, args.out, DinoV2Encoder("dinov2_vits14"), args.episodes, args.batch_size, args.device)
    print(f"wrote {n} episodes to {args.out}")


if __name__ == "__main__":
    main()
