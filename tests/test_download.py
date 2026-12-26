"""Tests for kwm.download against a local stand-in for OSF's JSON API.

The real OSF layout could not be checked when this was written (OSF was not
reachable), so these cover both layouts the script accepts: a plain
model_latest.pth and a checkpoints zip.

How the fake works: ``FakeOSF`` starts a real HTTP server on 127.0.0.1 in a
background thread, serving folder listings shaped like OSF's JSON API (split
over two pages) and file downloads (with Range support). ``run`` points
``kwm.download.main`` at it with ``--api``.
"""

from __future__ import annotations

import io
import json
import threading
import zipfile
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from kwm import download as dl


def make_zip(entries: dict[str, bytes]) -> bytes:
    """An in-memory zip with the given {member path: contents}."""
    buf = io.BytesIO()              # an in-memory file
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)  # add a member with these bytes
    return buf.getvalue()


class FakeOSF:
    """Serves /nodes/<node>/files/osfstorage/ style listings and /dl/<path> downloads."""

    def __init__(self, files: dict[str, bytes]):
        """Start serving ``files`` ({"/path": bytes}) on a free local port."""
        self.files = files                                            # "/a/b/file" -> bytes
        self.requests: list[str] = []                                 # every path requested, so tests can count downloads
        # The server builds a handler per request; partial passes it this FakeOSF
        handler = partial(self._Handler, self)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)  # port 0: the OS picks a free port
        self.base = f"http://127.0.0.1:{self.server.server_port}"     # what --api points at
        # Serve in the background; daemon threads die with the test process
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def listing(self, folder: str) -> dict:
        """The direct children of ``folder`` as OSF JSON items, split into two pages."""
        children, seen = [], set()             # listing items; subfolders already listed
        for path, data in self.files.items():
            if not path.startswith(folder):    # not inside this folder
                continue
            rest = path[len(folder):]          # the path below this folder
            head = rest.split("/", 1)[0]       # the first component: a file name or a subfolder name
            if "/" in rest:
                # Deeper than one level: list the subfolder once, not each file in it.
                if head not in seen:
                    seen.add(head)
                    sub = folder + head + "/"  # the subfolder's own path
                    children.append({"attributes": {"kind": "folder", "name": head, "materialized_path": sub},
                                     "relationships": {"files": {"links": {"related": {"href": f"{self.base}/folder{sub}"}}}}})
            else:
                children.append({"attributes": {"kind": "file", "name": head, "materialized_path": path, "size": len(data)},
                                 "links": {"download": f"{self.base}/dl{path}"}})
        # two pages, to exercise pagination
        half = len(children) // 2
        return children[:half], children[half:]

    class _Handler(BaseHTTPRequestHandler):
        """Handles one HTTP request; ``osf`` is the FakeOSF that owns the files."""
        def __init__(self, osf, *a, **k):
            """Keep a reference to the FakeOSF, then let the base class handle the request."""
            self.osf = osf
            super().__init__(*a, **k)

        def log_message(self, *a):
            """Silence the per-request log lines the base class prints."""
            pass

        def do_GET(self):
            """Route: /nodes/... and /folder/... are listings, /dl/<path> is a file download."""
            path, _, query = self.path.partition("?")             # split "/dl/x?view_only=key" into path and query
            self.osf.requests.append(self.path)                   # record it
            assert "view_only=key" in query, "every request must carry the view-only key"
            if path.startswith("/nodes/") or path.startswith("/folder"):
                # The root listing, or a subfolder
                folder = "/" if path.startswith("/nodes/") else path[len("/folder"):]
                first, second = self.osf.listing(folder)
                page2 = "page=2" in query                         # which of the two pages was asked for
                body = {"data": second if page2 else first,
                        "links": {"next": None if page2 else f"{self.osf.base}{path}?page=2"}}
                data = json.dumps(body).encode()                  # JSON bytes to send
                self.send_response(200)
            elif path.startswith("/dl/"):                         # a file download
                data = self.osf.files[path[3:]]
                rng = self.headers.get("Range")                   # e.g. "bytes=5000-" when resuming
                if rng:
                    start = int(rng.split("=")[1].split("-")[0])  # the first byte wanted
                    data = data[start:]
                    self.send_response(206)                       # 206 Partial Content: the client knows the range was honoured
                else:
                    self.send_response(200)
            else:
                self.send_response(404)                           # unknown path
                data = b""
            self.send_header("Content-Length", str(len(data)))    # the client reads exactly this many bytes
            self.end_headers()
            self.wfile.write(data)                                # the response body


@pytest.fixture(autouse=True)
def _no_proxy_for_localhost(monkeypatch):
    """Applied to every test in this file (autouse): bypass any HTTP proxy for 127.0.0.1."""
    # The fake server is local; make sure a proxy in the environment is not used for it.
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")


DATASET_ZIP = make_zip({
    "data/pusht_noise/train/states.pth": b"s-train",
    "data/pusht_noise/train/obses/episode_000.mp4": b"video",
    "data/pusht_noise/val/states.pth": b"s-val",
    "__MACOSX/junk": b"x",
})
CKPT = b"checkpoint-bytes" * 1000  # 16 KB of recognisable bytes


def run(osf: FakeOSF, tmp: Path, *extra: str) -> None:
    """Run the download CLI against the fake server, with every output under ``tmp``."""
    dl.main(["--api", osf.base, "--view-only", "key", "--data-dir", str(tmp / "data"),
             "--checkpoint", str(tmp / "checkpoints/pusht/model_latest.pth"),
             "--downloads", str(tmp / "downloads"), *extra])


def test_plain_checkpoint_and_dataset_zip(tmp_path):
    """A loose model_latest.pth plus the dataset zip; the wall checkpoint must not be picked; reruns download nothing."""
    osf = FakeOSF({
        "/datasets/pusht_noise.zip": DATASET_ZIP,
        "/checkpoints/outputs/pusht/checkpoints/model_latest.pth": CKPT,
        "/checkpoints/outputs/pusht/hydra.yaml": b"num_hist: 3",
        "/checkpoints/outputs/wall/checkpoints/model_latest.pth": b"wrong env",  # must not be picked
    })
    run(osf, tmp_path)
    assert (tmp_path / "checkpoints/pusht/model_latest.pth").read_bytes() == CKPT
    assert (tmp_path / "checkpoints/pusht/hydra.yaml").read_bytes() == b"num_hist: 3"
    root = tmp_path / "data/pusht_noise"
    assert (root / "train/states.pth").read_bytes() == b"s-train"
    assert (root / "val/states.pth").read_bytes() == b"s-val"
    assert (root / "train/obses/episode_000.mp4").exists()
    assert not (tmp_path / "downloads/pusht_noise.zip").exists()                 # zip removed after unzipping

    # A second run downloads nothing.
    n = sum(r.startswith("/dl/") for r in osf.requests)
    run(osf, tmp_path)
    assert sum(r.startswith("/dl/") for r in osf.requests) == n


def test_checkpoint_inside_a_zip_and_only_flag(tmp_path):
    """The checkpoint comes out of a zip, and --only checkpoint leaves the dataset alone."""
    osf = FakeOSF({
        "/checkpoints.zip": make_zip({"checkpoints/outputs/pusht/checkpoints/model_latest.pth": CKPT,
                                      "checkpoints/outputs/pusht/hydra.yaml": b"cfg",
                                      "checkpoints/outputs/point_maze/checkpoints/model_latest.pth": b"no"}),
        "/pusht_noise.zip": DATASET_ZIP,
    })
    run(osf, tmp_path, "--only", "checkpoint")
    assert (tmp_path / "checkpoints/pusht/model_latest.pth").read_bytes() == CKPT
    assert (tmp_path / "checkpoints/pusht/hydra.yaml").read_bytes() == b"cfg"
    assert not (tmp_path / "data/pusht_noise").exists()


def test_resumes_a_partial_download(tmp_path):
    """A .part file with the first 5000 bytes is completed with a Range request."""
    osf = FakeOSF({"/checkpoints/outputs/pusht/checkpoints/model_latest.pth": CKPT})
    dest = tmp_path / "checkpoints/pusht/model_latest.pth"
    dest.parent.mkdir(parents=True)
    # Pretend an earlier run stopped after 5000 bytes
    (dest.parent / "model_latest.pth.part").write_bytes(CKPT[:5000])
    run(osf, tmp_path, "--only", "checkpoint")
    assert dest.read_bytes() == CKPT


def test_unexpected_layout_lists_what_is_there(tmp_path):
    """With no recognisable checkpoint, the error message lists OSF's files."""
    osf = FakeOSF({"/something_else/model.ckpt": b"x"})
    with pytest.raises(SystemExit, match="something_else/model.ckpt"):
        run(osf, tmp_path, "--only", "checkpoint")


def test_list(tmp_path, capsys):
    """--list prints every remote file (capsys captures stdout)."""
    osf = FakeOSF({"/a/b.zip": b"12", "/c.txt": b"3"})
    run(osf, tmp_path, "--list")
    out = capsys.readouterr().out  # what main() printed
    assert "/a/b.zip" in out and "/c.txt" in out


def test_osf_real_layout_outputs_zip(tmp_path):
    """OSF's actual layout: every env's checkpoints in /checkpoints/outputs.zip, deformable split archives."""
    osf = FakeOSF({
        "/checkpoints/outputs.zip": make_zip({
            "outputs/pusht/checkpoints/model_latest.pth": CKPT,
            "outputs/pusht/hydra.yaml": b"num_hist: 3",
            "outputs/wall/checkpoints/model_latest.pth": b"wall",
            "outputs/point_maze/checkpoints/model_latest.pth": b"maze",
            "outputs/deformable/rope/checkpoints/model_latest.pth": b"rope",
        }),
        "/datasets/deformable.z01": b"part1",
        "/datasets/deformable.zip": b"part-last",
        "/datasets/point_maze.zip": b"maze-data",
        "/datasets/pusht_noise.zip": DATASET_ZIP,
        "/datasets/wall_single.zip": b"wall-data",
    })
    run(osf, tmp_path)
    assert (tmp_path / "checkpoints/pusht/model_latest.pth").read_bytes() == CKPT
    assert (tmp_path / "checkpoints/pusht/hydra.yaml").read_bytes() == b"num_hist: 3"
    assert sorted(p.name for p in (tmp_path / "checkpoints/pusht").iterdir()) == ["hydra.yaml", "model_latest.pth"]
    assert (tmp_path / "data/pusht_noise/train/states.pth").read_bytes() == b"s-train"
    downloaded = {r.split("?")[0] for r in osf.requests if r.startswith("/dl/")}  # which files were fetched
    # Only the two needed files, none of the other envs
    assert downloaded == {"/dl/checkpoints/outputs.zip", "/dl/datasets/pusht_noise.zip"}
    assert not (tmp_path / "downloads/outputs.zip").exists()


def test_ambiguous_pusht_members_are_listed():
    """Two loose matches is an error that lists them; an exact pusht/ folder wins over pusht_old/."""
    with pytest.raises(SystemExit, match="pusht_a/checkpoints/model_latest.pth"):
        dl.pick_pusht_member(["outputs/pusht_a/checkpoints/model_latest.pth",
                              "outputs/pusht_b/checkpoints/model_latest.pth"])
    assert dl.pick_pusht_member(["outputs/pusht/checkpoints/model_latest.pth",
                                 "outputs/pusht_old/checkpoints/model_latest.pth"]) == \
        "outputs/pusht/checkpoints/model_latest.pth"


def test_skips_macos_junk_in_both_zips(tmp_path):
    """The real outputs.zip has __MACOSX/... /._model_latest.pth beside the real checkpoint."""
    osf = FakeOSF({
        "/checkpoints/outputs.zip": make_zip({
            "outputs/pusht/checkpoints/model_latest.pth": CKPT,
            "__MACOSX/outputs/pusht/checkpoints/._model_latest.pth": b"appledouble",
            "outputs/pusht/hydra.yaml": b"cfg",
            "__MACOSX/outputs/pusht/._hydra.yaml": b"appledouble",
        }),
        "/datasets/pusht_noise.zip": make_zip({
            "pusht_noise/train/states.pth": b"s-train",
            "pusht_noise/train/._states.pth": b"appledouble",
            "pusht_noise/val/states.pth": b"s-val",
            "pusht_noise/.DS_Store": b"ds",
            "__MACOSX/pusht_noise/train/._states.pth": b"appledouble",
        }),
    })
    run(osf, tmp_path)
    assert (tmp_path / "checkpoints/pusht/model_latest.pth").read_bytes() == CKPT
    assert (tmp_path / "checkpoints/pusht/hydra.yaml").read_bytes() == b"cfg"
    root = tmp_path / "data/pusht_noise"
    assert (root / "train/states.pth").read_bytes() == b"s-train"
    # Any macOS junk that got extracted
    junk = [p for p in tmp_path.rglob("*") if p.name.startswith("._") or p.name == ".DS_Store" or "__MACOSX" in p.parts]
    assert junk == []


def test_resumes_already_complete_part_without_416(tmp_path):
    """A .part file that already has all bytes is renamed without making an HTTP Range request."""
    osf = FakeOSF({"/checkpoints/outputs/pusht/checkpoints/model_latest.pth": CKPT})
    dest = tmp_path / "checkpoints/pusht/model_latest.pth"
    dest.parent.mkdir(parents=True)
    (dest.parent / "model_latest.pth.part").write_bytes(CKPT)
    run(osf, tmp_path, "--only", "checkpoint")
    assert dest.read_bytes() == CKPT
    assert not any(r.startswith("/dl/") for r in osf.requests)


def test_extract_dataset_rejects_zip_slip(tmp_path):
    """A zip member trying to escape the target folder via '..' raises ValueError."""
    bad_zip = tmp_path / "bad.zip"
    bad_zip.write_bytes(make_zip({
        "pusht_noise/train/states.pth": b"ok",
        "pusht_noise/../../escaped.txt": b"evil",
    }))
    with pytest.raises(ValueError, match="refusing to extract"):
        dl.extract_dataset(bad_zip, tmp_path / "data")
    assert not (tmp_path / "escaped.txt").exists()
    assert not (tmp_path / "data" / "pusht_noise").exists()       # failed atomic extraction leaves no partial dataset
    assert not list((tmp_path / "data").glob(".pusht_noise.tmp.*"))


def test_exact_member_matching_ignores_substring_lookalikes(tmp_path):
    """pick_pusht_member ignores old_model_latest.pth, and extract_dataset ignores pretrain/states.pth."""
    picked = dl.pick_pusht_member([
        "outputs/pusht/checkpoints/old_model_latest.pth",
        "outputs/pusht/checkpoints/model_latest.pth",
    ])
    assert picked == "outputs/pusht/checkpoints/model_latest.pth"

    ds_zip = tmp_path / "ds.zip"
    ds_zip.write_bytes(make_zip({
        "pretrain/states.pth": b"wrong",
        "pusht_noise/train/states.pth": b"right-train",
        "pusht_noise/val/states.pth": b"right-val",
    }))
    root = dl.extract_dataset(ds_zip, tmp_path / "data")
    assert (root / "train/states.pth").read_bytes() == b"right-train"
    assert (root / "val/states.pth").read_bytes() == b"right-val"
