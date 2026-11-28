"""Precompute frozen-encoder tokens for a dataset, so training never runs the encoder."""

from __future__ import annotations


def build_cache(encoder_cfg, frames_root: str, out_dir: str, batch_size: int = 64) -> None:
    """STUB: encode every frame with the named encoder and write (T, N, d) FP16 tensors per episode."""
    raise NotImplementedError("Token cache builder is not written yet")
