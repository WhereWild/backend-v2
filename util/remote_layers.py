# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Use GIS layers that are only stored on another machine.

The layers are ~1.2 TB, and a monthly rebuild only needs them to sample the new
observations. So the rebuild host doesn't need its own copy: set

    WW_REMOTE_LAYERS=user@host:/path/to/layers:/more/layers

(host, then one or more directories) and serve_remote_layers() makes every .tif
and .parquet in those directories available to util.tiles.resolve_layer_path (as
a last resort, after the local directories) for as long as the `with` block runs:

No layer file is ever copied to this machine. Rasters are read in place with
HTTP range requests, only the tiles that hold a point; the ecoregion polygons
are read into memory, as a local file would be.

It opens one ssh connection, which carries both a small read-only file server
(_SERVER, sent in the command line, nothing is installed on the other machine)
and the port forward to it. The server listens on the other machine's loopback
only and ends with the connection. If the connection drops it is opened again,
and retry_reads() redoes the reads that failed meanwhile (GDAL's own retries
don't cover a refused connection or a transfer that was cut off). A read that
still fails raises: see scripts/enrich_tree.py for why it must never turn into
"no data".

(An rclone sftp mount was tried first: it hangs on seeks deep into these files.)
"""

from __future__ import annotations

import contextlib
import functools
import http.client
import json
import os
import socket
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path, PosixPath

import rasterio.errors

SOURCE_ENV = "WW_REMOTE_LAYERS"
# Set by serve_remote_layers for this process and the ones it spawns.
_URL_ENV = "WW_REMOTE_LAYERS_URL"
READERS = int(os.environ.get("WW_REMOTE_LAYER_READERS", "4"))

# A failed read is tried this many times in all, each time after waiting up to
# _RECONNECT_WAIT_S for the other machine to answer again.
_ATTEMPTS = 5
_RECONNECT_WAIT_S = 300.0

_GDAL_ENV = {
    "GDAL_HTTP_MAX_RETRY": "6",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "GDAL_HTTP_RETRY_CODES": "ALL",
    "GDAL_HTTP_CONNECTTIMEOUT": "10",
    # Give up on (and retry) a transfer slower than 1 KB/s for 30 s.
    "GDAL_HTTP_LOW_SPEED_LIMIT": "1000",
    "GDAL_HTTP_LOW_SPEED_TIME": "30",
}

# Runs on the other machine: python3 standard library only.
_SERVER = r'''
import http.server, json, os, re, sys, threading
PORT, ROOTS = int(sys.argv[1]), sys.argv[2:]
# stdin is the ssh connection: when it closes, stop.
def watch():
    while sys.stdin.buffer.read(1): pass
    os._exit(0)
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def head(self, code, n, *extra):
        self.send_response(code)
        self.send_header("Content-Length", str(n))
        self.send_header("Accept-Ranges", "bytes")
        for k, v in extra: self.send_header(k, v)
        self.end_headers()
    def do_HEAD(self): self.go(False)
    def do_GET(self): self.go(True)
    def go(self, body):
        name = self.path.lstrip("/")
        files = {f: os.path.join(d, f) for d in reversed(ROOTS) for f in os.listdir(d) if f.endswith((".tif", ".parquet"))}
        if name == "":
            data = json.dumps({f: os.path.getsize(p) for f, p in files.items()}).encode()
            self.head(200, len(data))
            if body: self.wfile.write(data)
            return
        if name not in files:
            self.head(404, 0)
            return
        with open(files[name], "rb") as f:
            size = os.fstat(f.fileno()).st_size
            m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            a, b = (int(m[1]), min(int(m[2] or size - 1), size - 1)) if m else (0, size - 1)
            if a > b:
                self.head(416, 0, ("Content-Range", "bytes */%d" % size))
                return
            if m: self.head(206, b - a + 1, ("Content-Range", "bytes %d-%d/%d" % (a, b, size)))
            else: self.head(200, size)
            while body and a <= b:
                chunk = os.pread(f.fileno(), min(1 << 20, b - a + 1), a)
                if not chunk: raise OSError("short read")
                self.wfile.write(chunk)
                a += len(chunk)
class S(http.server.ThreadingHTTPServer):
    daemon_threads = True
    def handle_error(self, *a): pass  # the reader hung up
srv = S(("127.0.0.1", PORT), H)
threading.Thread(target=watch, daemon=True).start()
srv.serve_forever()
'''


class RemoteLayerPath(PosixPath):
    """A served layer. Works wherever a layer Path does: rasterio.open(path)
    reads it over HTTP, and so does read_bytes()."""

    def _url(self) -> str:
        return urllib.parse.unquote(self.name.partition("&url=")[2])

    def exists(self, **_kwargs) -> bool:
        # From the list made at the start: a lost connection must fail the
        # read, not make the layer look absent.
        base, _, filename = self._url().rpartition("/")
        return filename in _listing(base + "/")

    def read_bytes(self) -> bytes:
        with urllib.request.urlopen(self._url(), timeout=30) as resp:
            return resp.read()


@functools.lru_cache(maxsize=4)
def _listing(url: str) -> dict[str, int]:
    """The served files and their sizes in bytes."""
    with urllib.request.urlopen(url, timeout=20) as resp:
        return json.load(resp)


def remote_layer_path(filename: str) -> Path | None:
    """The served layer's path, or None if nothing is served or it isn't there."""
    url = os.environ.get(_URL_ENV)
    if not url or filename not in _listing(url):
        return None
    # The ?url= form survives Path, which would fold the // of a plain URL.
    # empty_dir: don't look for .aux.xml/.ovr/.msk siblings over the network.
    return RemoteLayerPath("/vsicurl?empty_dir=yes&url=" + urllib.parse.quote(url + filename, safe=""))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _connect(host: str, directories: list[str], port: int) -> subprocess.Popen:
    import shlex

    # The program goes in the command line, so stdin stays open as the "still connected" signal.
    remote = " ".join(shlex.quote(a) for a in ("python3", "-c", _SERVER, str(port), *directories))
    return subprocess.Popen(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ExitOnForwardFailure=yes",
         "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
         "-L", f"127.0.0.1:{port}:127.0.0.1:{port}", host, remote],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
    )


def _wait_ready(proc: subprocess.Popen, url: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(url, timeout=5):
                return
        except OSError as exc:
            if proc.poll() is not None:
                raise RuntimeError(f"ssh exited with code {proc.returncode} (its own message is above)") from exc
            if time.monotonic() > deadline:
                raise RuntimeError(f"no answer within {timeout_s:.0f} s: {exc}") from exc
            time.sleep(0.2)


@contextlib.contextmanager
def serve_remote_layers() -> Iterator[None]:
    """Make the layers in WW_REMOTE_LAYERS readable inside the block. Does
    nothing when it isn't set. Raises if they can't be reached at the start."""
    source = os.environ.get(SOURCE_ENV, "").strip()
    if not source:
        yield
        return
    host, *directories = source.split(":")
    if not host or not directories or not all(d.startswith("/") for d in directories):
        raise RuntimeError(f"{SOURCE_ENV} must look like host:/path/to/layers[:/more/layers], got {source!r}")

    port = _free_port()
    url = f"http://127.0.0.1:{port}/"
    proc = _connect(host, directories, port)
    stop = threading.Event()
    lock = threading.Lock()

    def keep_connected() -> None:
        nonlocal proc
        while not stop.wait(1.0):
            if proc.poll() is None:
                continue
            print(f"[remote-layers] connection to {host} lost (ssh exit code {proc.returncode}), reconnecting", flush=True)
            with lock:
                if not stop.is_set():
                    proc = _connect(host, directories, port)
            stop.wait(2.0)

    env = {**_GDAL_ENV, _URL_ENV: url}
    saved = {k: os.environ.get(k) for k in env}
    try:
        try:
            _wait_ready(proc, url, 30.0)
        except RuntimeError as exc:
            raise RuntimeError(f"can't read the remote layers at {source}: {exc}") from exc
        os.environ.update(env)
        print(f"[remote-layers] {len(_listing(url))} layer files at {source}, used where there is no local copy", flush=True)
        threading.Thread(target=keep_connected, name="remote-layers", daemon=True).start()
        yield
    finally:
        stop.set()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        with lock:
            proc.terminate()
            proc.wait()


def is_remote(path: Path) -> bool:
    return isinstance(path, RemoteLayerPath)


def retry_reads[T](path: Path, read: Callable[..., T], *args) -> T:
    """read(*args), which reads the layer at `path`. If that is a served layer
    and the read fails, wait until the server answers and do it again."""
    attempt = 1
    while True:
        try:
            return read(*args)
        except (rasterio.errors.RasterioError, OSError, http.client.HTTPException) as exc:
            if not is_remote(path) or attempt >= _ATTEMPTS:
                raise
            print(f"[remote-layers] read failed ({exc}), attempt {attempt} of {_ATTEMPTS}", flush=True)
            attempt += 1
            if not _answers_within(_RECONNECT_WAIT_S):
                raise


def _answers_within(timeout_s: float) -> bool:
    url = os.environ.get(_URL_ENV)
    deadline = time.monotonic() + timeout_s
    while url:
        with contextlib.suppress(OSError), urllib.request.urlopen(url, timeout=5):
            return True
        if time.monotonic() > deadline:
            break
        time.sleep(0.5)
    return False
