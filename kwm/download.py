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
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

OSF_NODE = "bmw48"                                  # DINO-WM's OSF project id
OSF_VIEW_ONLY = "a56a296ce3b24cceaf408383a175ce28"  # the key in DINO-WM's README links
OSF_API = "https://api.osf.io/v2"                   # OSF's public JSON:API
USER_AGENT = "kwm-download/0.1 (python urllib)"     # a generic client name for the requests


@dataclass
class RemoteFile:
    """One file in the OSF project, as listed by its API."""

    path: str  # e.g. "/checkpoints/outputs/pusht/checkpoints/model_latest.pth"
    size: int  # bytes, as OSF reports it (0 if unknown)
    url: str   # download link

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
    if not key:                                        # no key: leave the URL alone
        return url
    parts = urllib.parse.urlsplit(url)                 # scheme, host, path, query, fragment
    query = dict(urllib.parse.parse_qsl(parts.query))  # existing ?a=1&b=2 as a dict
    query.setdefault("view_only", key)                 # add the key unless one is already there
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))


def _get_json(url: str) -> dict:
    """GET a URL and parse the JSON:API response."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.api+json"})
    with urllib.request.urlopen(req, timeout=60) as r:  # give up after 60 s without a response
        return json.load(r)


def list_files(api: str = OSF_API, node: str = OSF_NODE, key: str | None = OSF_VIEW_ONLY, max_depth: int = 8) -> list[RemoteFile]:
    """Every file in the project's OSF Storage, walking folders breadth-first."""
    files: list[RemoteFile] = []                         # everything found so far
    # Breadth-first search over folders: a queue of (folder listing URL, depth).
    queue = [(f"{api}/nodes/{node}/files/osfstorage/", 0)]
    while queue:                                         # until every folder has been listed
        url, depth = queue.pop(0)                        # take the oldest queued folder (FIFO = breadth-first)
        while url:                                       # follow pagination
            page = _get_json(_with_key(url, key))        # one page of the folder listing
            for item in page.get("data", []):            # files and subfolders on this page
                a = item["attributes"]                   # name, kind, size, path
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
    dest.parent.mkdir(parents=True, exist_ok=True)              # make the target folder if needed
    # Already downloaded and the right size
    if dest.exists() and (not f.size or dest.stat().st_size == f.size):
        print(f"  already have {dest}")
        return dest
    part = dest.with_name(dest.name + ".part")                  # e.g. outputs.zip.part
    have = part.stat().st_size if part.exists() else 0          # bytes already on disk from an interrupted run
    if f.size and have == f.size:                               # previous run finished writing .part right before rename
        part.replace(dest)
        return dest
    if f.size and have > f.size:                                # stale/oversized .part: restart cleanly instead of HTTP 416
        have = 0
    headers = {"User-Agent": USER_AGENT}                        # request headers
    if have:                                                    # resume
        # HTTP range request: "send me everything from byte `have` onwards".
        headers["Range"] = f"bytes={have}-"
    # The download request, with the view-only key
    req = urllib.request.Request(_with_key(f.url, key), headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:          # r streams the response body
        if have and r.status != 206:                            # server ignored the range: start over (206 = Partial Content)
            have = 0                                            # so the file is rewritten from byte 0 below
        # Expected final size, for the progress line
        total = f.size or (have + int(r.headers.get("Content-Length") or 0))
        with open(part, "ab" if have else "wb") as out:         # append when resuming, else start a new file
            done, last = have, -1                               # bytes written so far; last printed percentage
            while chunk := r.read(1 << 20):                     # 1 MiB at a time
                out.write(chunk)                                # save this MiB
                done += len(chunk)                              # progress
                pct = int(100 * done / total) if total else -1  # percent done, or -1 if the size is unknown
                if pct != last and pct % 5 == 0:                # print progress every 5%; \r rewrites the same line
                    print(f"\r  {f.name}: {done / 1e9:.2f} / {total / 1e9:.2f} GB ({pct}%)", end="", flush=True)
                    last = pct                                  # so each 5% step prints once
    print()                                                     # end the progress line
    if f.size and part.stat().st_size != f.size:                # truncated download
        raise RuntimeError(f"{f.name}: got {part.stat().st_size} bytes, OSF says {f.size}. Run again to resume.")
    part.replace(dest)                                          # complete: give it its real name
    return dest


# ------------------------------------------------------------- matching


def find_dataset_zip(files: list[RemoteFile]) -> RemoteFile | None:
    """The pusht_noise zip, preferring the shortest path if several match; None if there is none."""
    # E.g. /datasets/pusht_noise.zip
    hits = [f for f in files if "pusht_noise" in f.name.lower() and f.name.lower().endswith(".zip")]
    return min(hits, key=lambda f: len(f.path)) if hits else None


def find_checkpoint(files: list[RemoteFile]) -> RemoteFile | None:
    """A plain (unzipped) Push-T model_latest.pth on OSF, or None. On today's OSF there is none."""
    # A loose Push-T checkpoint file
    hits = [f for f in files if f.name == "model_latest.pth" and "pusht" in f.path.lower()]
    return min(hits, key=lambda f: len(f.path)) if hits else None


def find_checkpoint_zip(files: list[RemoteFile]) -> RemoteFile | None:
    """A .zip in a checkpoints folder, or with "checkpoint" in its name (OSF: /checkpoints/outputs.zip)."""
    # E.g. /checkpoints/outputs.zip
    hits = [f for f in files if f.name.lower().endswith(".zip") and "checkpoint" in f.path.lower()]
    return min(hits, key=lambda f: len(f.path)) if hits else None


def is_mac_junk(name: str) -> bool:
    """macOS archive junk: anything under __MACOSX/, and AppleDouble "._" files."""
    parts = name.split("/")  # the folders and file name of a zip member
    return "__MACOSX" in parts or parts[-1].startswith("._") or parts[-1] == ".DS_Store"


def pick_pusht_member(names: list[str]) -> str:
    """The Push-T model_latest.pth among a checkpoints zip's members.

    Prefers a path with a folder named exactly ``pusht`` (e.g.
    ``outputs/pusht/checkpoints/model_latest.pth``). Stops with a listing of
    the candidates if that does not single one out.
    """
    names = [n for n in names if not is_mac_junk(n)]  # drop __MACOSX/ and ._ files first
    # Loose match: exact basename model_latest.pth with "pusht" anywhere in the path.
    hits = [n for n in names if n.rsplit("/", 1)[-1] == "model_latest.pth" and "pusht" in n.lower()]
    # Strict match: some folder on the path is named exactly "pusht".
    exact = [n for n in hits if "pusht" in n.lower().split("/")[:-1]]
    # Take the strict match if it is unique, else the loose one if that is unique.
    for group in (exact, hits):
        if len(group) == 1:                           # exactly one candidate: that is the one
            return group[0]
    pths = [n for n in names if n.endswith(".pth")]   # for the error message
    raise SystemExit(                                 # stop with a message instead of guessing
        ("Several Push-T checkpoints in the zip; pick one by hand:\n  " + "\n  ".join(hits)) if hits else
        ("No Push-T model_latest.pth in the zip. Its .pth files:\n  " + "\n  ".join(pths[:50] or ["(none)"]))
    )


def _layout_error(what: str, files: list[RemoteFile]) -> SystemExit:
    """An error that lists every OSF file, so a changed layout can be fixed by hand. The caller raises it."""
    # One line per OSF file
    listing = "\n".join(f"  {f.path}  ({f.size / 1e6:.1f} MB)" for f in sorted(files, key=lambda f: f.path))
    return SystemExit(
        f"Could not find {what} on OSF. Its layout is not what this script expects.\n"
        f"Files found in osf.io/{OSF_NODE}:\n{listing or '  (none)'}\n"
        "Download the right file by hand from the OSF page, or adjust the find_* rules in kwm/download.py."
    )


# -------------------------------------------------------------- placing


def extract_dataset(zip_path: Path, data_dir: Path) -> Path:
    """Unzip atomically so that <data_dir>/pusht_noise/{train,val} exist, whatever folder prefix the zip uses."""
    target = data_dir / "pusht_noise"                            # where train/ and val/ must end up
    staging = data_dir / f".pusht_noise.tmp.{os.getpid()}"       # stage here so an interrupted unzip never looks complete
    with zipfile.ZipFile(zip_path) as z:                         # open the zip for reading
        names = [n for n in z.namelist() if not is_mac_junk(n)]  # every real member path
        # Find the folder prefix by locating train/states.pth at a path boundary.
        marker = next((n for n in names if n == "train/states.pth" or n.endswith("/train/states.pth")), None)
        if marker is None:                                       # not the dataset we expect
            raise SystemExit(f"{zip_path.name} has no train/states.pth; first entries: {names[:10]}")
        prefix = marker[: -len("train/states.pth")]              # e.g. "pusht_noise/" or "data/pusht_noise/"
        print(f"  extracting {zip_path.name} (prefix {prefix!r}) to {target}")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        staging_resolved = staging.resolve()
        try:
            for info in z.infolist():                            # every member, with its metadata
                # Outside pusht_noise/, a folder entry, or junk
                if not info.filename.startswith(prefix) or info.is_dir() or is_mac_junk(info.filename):
                    continue                                     # skip it
                rel = info.filename[len(prefix):]                # path inside pusht_noise/, e.g. "train/obses/episode_000.mp4"
                if not rel:                                      # the prefix folder itself
                    continue                                     # nothing to write
                out = (staging / rel).resolve()                  # same relative path under staging dir
                if not out.is_relative_to(staging_resolved):     # guard against Zip Slip ("../" traversal)
                    raise ValueError(f"refusing to extract zip entry outside {target}: {info.filename!r}")
                out.parent.mkdir(parents=True, exist_ok=True)    # create train/obses/ etc. as needed
                with z.open(info) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)                 # streams, so large members never sit in memory
            if target.exists():                                  # replace any partial prior folder only once staging succeeded
                shutil.rmtree(target)
            staging.rename(target)
        except BaseException:                                    # clean up partial staging dir on error or Ctrl-C
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            raise
    return target


def _extract_member_atomic(z: zipfile.ZipFile, member: str, dest: Path) -> None:
    """Stream one zip member to a temporary sibling file and atomically replace ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        with z.open(member) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def extract_checkpoint(zip_path: Path, dest: Path) -> Path:
    """Pull the Push-T model_latest.pth (and its hydra.yaml, if any) out of a checkpoints zip atomically."""
    with zipfile.ZipFile(zip_path) as z:                # the checkpoints zip
        member = pick_pusht_member(z.namelist())        # e.g. outputs/pusht/checkpoints/model_latest.pth
        _extract_member_atomic(z, member, dest)         # stream to temp file, then atomically replace dest
        # DINO-WM's training config sits next to the checkpoints folder:
        # outputs/pusht/checkpoints/model_latest.pth -> outputs/pusht/hydra.yaml.
        hydra = member.rsplit("/checkpoints/", 1)[0] + "/hydra.yaml"
        if hydra in z.namelist():                       # only if the zip has it
            _extract_member_atomic(z, hydra, dest.parent / "hydra.yaml")
    print(f"  extracted {member} to {dest}")
    return dest


def dataset_present(data_dir: Path) -> bool:
    """True if both <data_dir>/pusht_noise/train and /val look unzipped (have states.pth)."""
    root = data_dir / "pusht_noise"  # expected dataset folder
    return all((root / s / "states.pth").exists() for s in ("train", "val"))


def get_dataset(files: list[RemoteFile], data_dir: Path, downloads: Path, keep_zip: bool, key) -> None:
    """Make sure <data_dir>/pusht_noise/{train,val} exist: find, download and unzip the dataset if not."""
    if dataset_present(data_dir):                              # already unzipped: nothing to do
        print(f"dataset: already at {data_dir / 'pusht_noise'}, skipping")
        return
    remote = find_dataset_zip(files)                           # look for the zip on OSF
    if remote is None:
        raise _layout_error("the pusht_noise dataset zip", files)
    print(f"dataset: {remote.path} ({remote.size / 1e9:.1f} GB)")
    zip_path = download(remote, downloads / remote.name, key)  # about 2.8 GB on OSF as of 2026-11-28
    extract_dataset(zip_path, data_dir)                        # unzip into data/pusht_noise/
    if not dataset_present(data_dir):                          # sanity check after unzipping
        raise SystemExit(f"after unzipping, {data_dir / 'pusht_noise'} still lacks train/ or val/")
    if not keep_zip:                                           # free the disk space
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
        # The hydra.yaml beside it, if OSF has one
        hydra = next((f for f in files if f.path == remote.path.rsplit("/checkpoints/", 1)[0] + "/hydra.yaml"), None)
        if hydra is not None:
            download(hydra, dest.parent / "hydra.yaml", key)   # DINO-WM's training config, for reference
        return
    # Case 2 (OSF's layout today): every env's checkpoints in one zip.
    remote = find_checkpoint_zip(files)
    if remote is None:
        raise _layout_error("the Push-T checkpoint (model_latest.pth, or a checkpoints zip)", files)
    print(f"checkpoint: inside {remote.path} ({remote.size / 1e9:.1f} GB)")
    zip_path = download(remote, downloads / remote.name, key)  # the zip that holds every env's checkpoints
    extract_checkpoint(zip_path, dest)                         # pull out only the Push-T model
    if not keep_zip:                                           # free the disk space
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
    args = p.parse_args(argv)                                         # None means sys.argv

    try:
        files = list_files(args.api, OSF_NODE, args.view_only)        # one listing, shared by both downloads
    except OSError as e:                                              # network errors (URLError is an OSError)
        sys.exit(f"Could not reach OSF's API ({args.api}): {e}\n"
                 f"Check your connection, or download by hand from https://osf.io/{OSF_NODE}/?view_only={OSF_VIEW_ONLY}")
    if args.list:                                                     # --list: print and stop
        for f in sorted(files, key=lambda f: f.path):
            print(f"{f.size / 1e6:10.1f} MB  {f.path}")
        return
    if args.only in (None, "checkpoint"):                             # checkpoint first: it is the smaller download
        get_checkpoint(files, args.checkpoint, args.downloads, args.keep_zip, args.view_only)
    if args.only in (None, "dataset"):
        get_dataset(files, args.data_dir, args.downloads, args.keep_zip, args.view_only)
    print("done")


if __name__ == "__main__":                          # run as `python -m kwm.download`, not when imported
    main()
