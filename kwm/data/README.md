# `kwm/data`

Push-T data utilities, trajectory and window datasets, and offline frozen-encoder token caching.

`pusht.py` and `datasets.py` stay free of `kwm.models.*` and `torchvision` imports to keep package boundaries clean.

## Contents

| File | What it holds |
| --- | --- |
| [pusht.py](pusht.py) | `PUSHT_STATS` (DINO-WM's fixed normalization means, stds, and `action_scale`) plus pure-PyTorch image transforms (`resize_short_side`, `center_crop`, `preprocess_frames` mapping uint8 RGB frames to `[-1, 1]`) |
| [datasets.py](datasets.py) | `read_video` (selective PyAV mp4 decoding), `PushTTrajectories` (loads a `train/` or `val/` split, normalizes actions/proprio, reads frames from video or memory-mapped `.npy` cache), `PushTWindows` (slices overlapping trajectory windows and chunks consecutive actions), and `build_datasets()` |
| [cache.py](cache.py) | CLI (`python -m kwm.data.cache`) and `build_cache()` to precompute frozen DINOv2 patch tokens per episode as float16 `.npy` files so training can run with `data.use_cache=true model.load_encoder=false` |
| [`__init__.py`](__init__.py) | Package marker |
