"""Download DINO-WM's Push-T dataset and checkpoint from its OSF project.

Usage::

    uv run python -m kwm.download                  # both
    uv run python -m kwm.download --only checkpoint
    uv run python -m kwm.download --only dataset
    uv run python -m kwm.download --list           # just print what OSF holds

Puts them where the configs expect them::

    data/pusht_noise/train/...            (configs/data/pusht_dinowm.yaml: root)
    data/pusht_noise/val/...
    checkpoints/pusht/model_latest.pth    (model.checkpoint=checkpoints/pusht/model_latest.pth)

Where the files come from
-------------------------
DINO-WM's README (github.com/gaoyuezhou/dino_wm) links one OSF project for
both, https://osf.io/bmw48, shared through a view-only key. Instead of
hard-coding OSF file ids, this script asks OSF's public JSON API for the
project's file tree (https://api.osf.io/v2/nodes/bmw48/files/osfstorage/)
and finds the files by name:

- dataset: a zip whose name contains ``pusht_noise`` (README: "unzip them";
  the unzipped folder is ``pusht_noise/`` with ``train/`` and ``val/``)
- checkpoint: a ``model_latest.pth`` whose path contains ``pusht``, either as
  a plain file or inside a zip under the ``checkpoints`` folder. On OSF this
  is ``/checkpoints/outputs.zip`` (953 MB), which holds every environment's
  model; only the Push-T one is extracted. DINO-WM's plan.py reads
  ``<ckpt_base_path>/outputs/<model_name>/checkpoints/model_latest.pth``.

The layout OSF had on 2026-11-28 (``--list``)::

     953.2 MB  /checkpoints/outputs.zip
    2785.3 MB  /datasets/pusht_noise.zip
               /datasets/point_maze.zip, wall_single.zip, deformable.zip + .z01-.z03 (never touched)

If OSF's layout differs from that, the script stops and prints every file it
found, so the right one can be picked by hand (or the matching rules below
adjusted). Files already in place are skipped, and partial downloads resume.

Only the Python standard library is used.

How the script runs, top to bottom (``main``)::

    list_files()        ask OSF's API for every file in the project (paginated, folder by folder)
    get_checkpoint()    find_checkpoint -> download it, or find_checkpoint_zip -> download -> extract_checkpoint
    get_dataset()       find_dataset_zip -> download -> extract_dataset -> delete the zip

For K-WM: nothing here is model-specific beyond the file names. K-WM trains
on the same pusht_noise dataset, so it needs only ``--only dataset``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

OSF_NODE = "bmw48"
OSF_VIEW_ONLY = "a56a296ce3b24cceaf408383a175ce28"  # the key in DINO-WM's README links
OSF_API = "https://api.osf.io/v2"
USER_AGENT = "kwm-download/0.1 (python urllib)"


@dataclass
class RemoteFile:
    """One file in the OSF project, as listed by its API."""

    path: str   # e.g. "/checkpoints/outputs/pusht/checkpoints/model_latest.pth"
    size: int
    url: str    # download link

    @property
    def name(self) -> str:
        """The last part of the path, e.g. "model_latest.pth"."""
        return self.path.rstrip("/").rsplit("/", 1)[-1]


# ------------------------------------------------------------------ OSF


def _with_key(url: str, key: str | None) -> str:
    """Add ``?view_only=<key>`` to a URL (keeping any query it has), unless it already has one.

    OSF's view-only links grant read access to a private project; every API
    and download request has to carry the key.
    """
    if not key:
        return url
    parts = urllib.parse.urlsplit(url)  # scheme, host, path, query, fragment
    query = dict(urllib.parse.parse_qsl(parts.query))
    query.setdefault("view_only", key)
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))


def _get_json(url: str) -> dict:
    """GET a URL and parse the JSON:API response."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.api+json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def list_files(api: str = OSF_API, node: str = OSF_NODE, key: str | None = OSF_VIEW_ONLY, max_depth: int = 8) -> list[RemoteFile]:
    """Every file in the project's OSF Storage, walking folders breadth-first."""
    files: list[RemoteFile] = []
    # Breadth-first search over folders: a queue of (folder listing URL, depth).
    queue = [(f"{api}/nodes/{node}/files/osfstorage/", 0)]
    while queue:
        url, depth = queue.pop(0)
        while url:  # follow pagination
            page = _get_json(_with_key(url, key))
            for item in page.get("data", []):
                a = item["attributes"]
                if a.get("kind") == "folder":
                    # A folder: queue its own listing URL to visit later.
                    if depth < max_depth:
                        queue.append((item["relationships"]["files"]["links"]["related"]["href"], depth + 1))
                else:
                    # materialized_path is the full path inside the project, e.g. /datasets/pusht_noise.zip.
                    files.append(RemoteFile(a.get("materialized_path") or a["name"], int(a.get("size") or 0),
                                            item["links"]["download"]))
            url = (page.get("links") or {}).get("next")  # None on the last page
    return files


def download(f: RemoteFile, dest: Path, key: str | None = OSF_VIEW_ONLY) -> Path:
    """Download to dest, resuming a .part file if one is there. Checks the size OSF reports.

    Bytes go to ``<dest>.part`` first and are renamed to ``dest`` only once
    complete, so ``dest`` existing always means a whole file.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (not f.size or dest.stat().st_size == f.size):
        print(f"  already have {dest}")
        return dest
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if have:
        # HTTP range request: "send me everything from byte `have` onwards".
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(_with_key(f.url, key), headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:  # server ignored the range: start over (206 = Partial Content)
            have = 0
        total = f.size or (have + int(r.headers.get("Content-Length") or 0))
        with open(part, "ab" if have else "wb") as out:
            done, last = have, -1
            while chunk := r.read(1 << 20):  # 1 MiB at a time
                out.write(chunk)
                done += len(chunk)
                pct = int(100 * done / total) if total else -1
                if pct != last and pct % 5 == 0:  # print progress every 5%; \r rewrites the same line
                    print(f"\r  {f.name}: {done / 1e9:.2f} / {total / 1e9:.2f} GB ({pct}%)", end="", flush=True)
                    last = pct
    print()
    if f.size and part.stat().st_size != f.size:
        raise RuntimeError(f"{f.name}: got {part.stat().st_size} bytes, OSF says {f.size}. Run again to resume.")
    part.rename(dest)
    return dest


# ------------------------------------------------------------- matching


def find_dataset_zip(files: list[RemoteFile]) -> RemoteFile | None:
    """The pusht_noise zip, preferring the shortest path if several match; None if there is none."""
    hits = [f for f in files if "pusht_noise" in f.name.lower() and f.name.lower().endswith(".zip")]
    return min(hits, key=lambda f: len(f.path)) if hits else None


def find_checkpoint(files: list[RemoteFile]) -> RemoteFile | None:
    """A plain (unzipped) Push-T model_latest.pth on OSF, or None. On today's OSF there is none."""
    hits = [f for f in files if f.name == "model_latest.pth" and "pusht" in f.path.lower()]
    return min(hits, key=lambda f: len(f.path)) if hits else None


def find_checkpoint_zip(files: list[RemoteFile]) -> RemoteFile | None:
    """A .zip in a checkpoints folder, or with "checkpoint" in its name (OSF: /checkpoints/outputs.zip)."""
    hits = [f for f in files if f.name.lower().endswith(".zip") and "checkpoint" in f.path.lower()]
    return min(hits, key=lambda f: len(f.path)) if hits else None


def is_mac_junk(name: str) -> bool:
    """macOS archive junk: anything under __MACOSX/, and AppleDouble "._" files."""
    parts = name.split("/")
    return "__MACOSX" in parts or parts[-1].startswith("._") or parts[-1] == ".DS_Store"


def pick_pusht_member(names: list[str]) -> str:
    """The Push-T model_latest.pth among a checkpoints zip's members.

    Prefers a path with a folder named exactly ``pusht`` (e.g.
    ``outputs/pusht/checkpoints/model_latest.pth``). Stops with a listing of
    the candidates if that does not single one out.
    """
    names = [n for n in names if not is_mac_junk(n)]
    # Loose match: "pusht" anywhere in the path (also catches e.g. pusht_old/).
    hits = [n for n in names if n.endswith("model_latest.pth") and "pusht" in n.lower()]
    # Strict match: some folder on the path is named exactly "pusht".
    exact = [n for n in hits if "pusht" in n.lower().split("/")[:-1]]
    # Take the strict match if it is unique, else the loose one if that is unique.
    for group in (exact, hits):
        if len(group) == 1:
            return group[0]
    pths = [n for n in names if n.endswith(".pth")]
    raise SystemExit(
        ("Several Push-T checkpoints in the zip; pick one by hand:\n  " + "\n  ".join(hits)) if hits else
        ("No Push-T model_latest.pth in the zip. Its .pth files:\n  " + "\n  ".join(pths[:50] or ["(none)"]))
    )


def _layout_error(what: str, files: list[RemoteFile]) -> SystemExit:
    """An error that lists every OSF file, so a changed layout can be fixed by hand. The caller raises it."""
    listing = "\n".join(f"  {f.path}  ({f.size / 1e6:.1f} MB)" for f in sorted(files, key=lambda f: f.path))
    return SystemExit(
        f"Could not find {what} on OSF. Its layout is not what this script expects.\n"
        f"Files found in osf.io/{OSF_NODE}:\n{listing or '  (none)'}\n"
        "Download the right file by hand from the OSF page, or adjust the find_* rules in kwm/download.py."
    )


# -------------------------------------------------------------- placing


def extract_dataset(zip_path: Path, data_dir: Path) -> Path:
    """Unzip so that <data_dir>/pusht_noise/{train,val} exist, whatever folder prefix the zip uses."""
    target = data_dir / "pusht_noise"
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if not is_mac_junk(n)]
        # Find the folder prefix by locating train/states.pth, whatever folders the zip wraps it in.
        marker = next((n for n in names if n.endswith("train/states.pth")), None)
        if marker is None:
            raise SystemExit(f"{zip_path.name} has no train/states.pth; first entries: {names[:10]}")
        prefix = marker[: -len("train/states.pth")]  # e.g. "pusht_noise/" or "data/pusht_noise/"
        print(f"  extracting {zip_path.name} (prefix {prefix!r}) to {target}")
        for info in z.infolist():
            if not info.filename.startswith(prefix) or info.is_dir() or is_mac_junk(info.filename):
                continue
            rel = info.filename[len(prefix):]  # path inside pusht_noise/, e.g. "train/obses/episode_000.mp4"
            if not rel:
                continue
            out = target / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)  # streams, so large members never sit in memory
    return target


def extract_checkpoint(zip_path: Path, dest: Path) -> Path:
    """Pull the Push-T model_latest.pth (and its hydra.yaml, if any) out of a checkpoints zip."""
    with zipfile.ZipFile(zip_path) as z:
        member = pick_pusht_member(z.namelist())
        dest.parent.mkdir(parents=True, exist_ok=True)
        with z.open(member) as src, open(dest, "wb") as dst:
            shutil.copyfileobj(src, dst)
        # DINO-WM's training config sits next to the checkpoints folder:
        # outputs/pusht/checkpoints/model_latest.pth -> outputs/pusht/hydra.yaml.
        hydra = member.rsplit("/checkpoints/", 1)[0] + "/hydra.yaml"
        if hydra in z.namelist():
            with z.open(hydra) as src, open(dest.parent / "hydra.yaml", "wb") as dst:
                shutil.copyfileobj(src, dst)
    print(f"  extracted {member} to {dest}")
    return dest


def dataset_present(data_dir: Path) -> bool:
    """True if both <data_dir>/pusht_noise/train and /val look unzipped (have states.pth)."""
    root = data_dir / "pusht_noise"
    return all((root / s / "states.pth").exists() for s in ("train", "val"))


def get_dataset(files: list[RemoteFile], data_dir: Path, downloads: Path, keep_zip: bool, key) -> None:
    """Make sure <data_dir>/pusht_noise/{train,val} exist: find, download and unzip the dataset if not."""
    if dataset_present(data_dir):
        print(f"dataset: already at {data_dir / 'pusht_noise'}, skipping")
        return
    remote = find_dataset_zip(files)
    if remote is None:
        raise _layout_error("the pusht_noise dataset zip", files)
    print(f"dataset: {remote.path} ({remote.size / 1e9:.1f} GB)")
    zip_path = download(remote, downloads / remote.name, key)
    extract_dataset(zip_path, data_dir)
    if not dataset_present(data_dir):
        raise SystemExit(f"after unzipping, {data_dir / 'pusht_noise'} still lacks train/ or val/")
    if not keep_zip:
        zip_path.unlink()


def get_checkpoint(files: list[RemoteFile], dest: Path, downloads: Path, keep_zip: bool, key) -> None:
    """Make sure the Push-T checkpoint is at ``dest``: a plain file on OSF if there is one, else from inside a zip."""
    if dest.exists():
        print(f"checkpoint: already at {dest}, skipping")
        return
    # Case 1: a loose model_latest.pth on OSF.
    remote = find_checkpoint(files)
    if remote is not None:
        print(f"checkpoint: {remote.path} ({remote.size / 1e6:.0f} MB)")
        download(remote, dest, key)
        hydra = next((f for f in files if f.path == remote.path.rsplit("/checkpoints/", 1)[0] + "/hydra.yaml"), None)
        if hydra is not None:
            download(hydra, dest.parent / "hydra.yaml", key)  # DINO-WM's training config, for reference
        return
    # Case 2 (OSF's layout today): every env's checkpoints in one zip.
    remote = find_checkpoint_zip(files)
    if remote is None:
        raise _layout_error("the Push-T checkpoint (model_latest.pth, or a checkpoints zip)", files)
    print(f"checkpoint: inside {remote.path} ({remote.size / 1e9:.1f} GB)")
    zip_path = download(remote, downloads / remote.name, key)
    extract_checkpoint(zip_path, dest)
    if not keep_zip:
        zip_path.unlink()


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point. ``argv`` lets tests call it without a subprocess."""
    p = argparse.ArgumentParser(description="Download DINO-WM's Push-T dataset and checkpoint from OSF.")
    p.add_argument("--only", choices=["dataset", "checkpoint"], help="fetch just one of the two")
    p.add_argument("--list", action="store_true", help="print the OSF file tree and exit")
    p.add_argument("--data-dir", default="data", type=Path, help="pusht_noise/ goes in here")
    p.add_argument("--checkpoint", default="checkpoints/pusht/model_latest.pth", type=Path)
    p.add_argument("--downloads", default="data/downloads", type=Path, help="where zips are kept while unzipping")
    p.add_argument("--keep-zip", action="store_true", help="keep the zips after unzipping")
    p.add_argument("--api", default=OSF_API, help=argparse.SUPPRESS)  # tests point this at a local server
    p.add_argument("--view-only", default=OSF_VIEW_ONLY, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    try:
        files = list_files(args.api, OSF_NODE, args.view_only)
    except OSError as e:
        sys.exit(f"Could not reach OSF's API ({args.api}): {e}\n"
                 f"Check your connection, or download by hand from https://osf.io/{OSF_NODE}/?view_only={OSF_VIEW_ONLY}")
    if args.list:
        for f in sorted(files, key=lambda f: f.path):
            print(f"{f.size / 1e6:10.1f} MB  {f.path}")
        return
    if args.only in (None, "checkpoint"):
        get_checkpoint(files, args.checkpoint, args.downloads, args.keep_zip, args.view_only)
    if args.only in (None, "dataset"):
        get_dataset(files, args.data_dir, args.downloads, args.keep_zip, args.view_only)
    print("done")


if __name__ == "__main__":
    main()
