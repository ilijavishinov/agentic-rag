"""Runs a private Neo4j for this project, without Docker and without root.

    uv run python scripts/local_neo4j.py start | stop | status

The first start downloads Neo4j Community and a Java runtime into `.neo4j/`, about 200 MB. Both
come from their makers and are checked against the published checksums. To use another server,
set NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD instead.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

HOME = Path(__file__).parents[1] / ".neo4j"
NEO4J = "neo4j-community-5.26.35"
JAVA = 21
PASSWORD = "agentic-rag"


@dataclass(frozen=True)
class Server:
    """One server with its own data. All servers share the downloaded programs."""

    folder: Path
    bolt_port: int = 7687
    http_port: int = 7474

    @property
    def uri(self) -> str:
        return f"bolt://127.0.0.1:{self.bolt_port}"

    def start(self) -> None:
        install()
        if not (self.folder / "conf").exists():
            self._configure()
        self._run("neo4j", "start")
        self._wait()

    def stop(self) -> None:
        self._run("neo4j", "stop")

    def status(self) -> int:
        return self._run("neo4j", "status", check=False)

    def _configure(self) -> None:
        conf = self.folder / "conf"
        shutil.copytree(HOME / NEO4J / "conf", conf)
        folders = {name: self.folder / name for name in ("data", "logs", "run", "import")}
        for folder in folders.values():
            folder.mkdir(parents=True, exist_ok=True)
        settings = {
            **{f"server.directories.{name}": folder for name, folder in folders.items()},
            # Only this computer may connect.
            "server.bolt.listen_address": f"127.0.0.1:{self.bolt_port}",
            "server.http.listen_address": f"127.0.0.1:{self.http_port}",
            "server.memory.heap.initial_size": "512m",
            "server.memory.heap.max_size": "512m",
            "server.memory.pagecache.size": "128m",
            "dbms.usage_report.enabled": "false",
        }
        lines = [f"{key}={value}" for key, value in settings.items()]
        (conf / "neo4j.conf").write_text("\n".join(lines) + "\n")
        self._run("neo4j-admin", "dbms", "set-initial-password", PASSWORD)

    def _run(self, program: str, *arguments: str, check: bool = True) -> int:
        environment = os.environ | {
            "JAVA_HOME": str(_java_home()),
            "NEO4J_HOME": str(HOME / NEO4J),
            "NEO4J_CONF": str(self.folder / "conf"),
        }
        command = [HOME / NEO4J / "bin" / program, *arguments]
        return subprocess.run(command, env=environment, check=check).returncode

    def _wait(self, seconds: float = 90) -> None:
        """The server accepts connections some seconds after the start command returns."""
        address = f"http://127.0.0.1:{self.http_port}"
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                urllib.request.urlopen(address, timeout=2).close()
                return
            except OSError:
                time.sleep(0.3)
        raise TimeoutError(f"Neo4j did not start. See {self.folder / 'logs'}")


def install() -> None:
    if not (HOME / NEO4J).exists():
        address = f"https://dist.neo4j.org/{NEO4J}-unix.tar.gz"
        checksum = _read(f"{address}.sha256").split()[0]
        _download(address, checksum, HOME)
    if not (HOME / "java").exists():
        system = {"Linux": "linux", "Darwin": "mac"}[platform.system()]
        machine = {"x86_64": "x64", "arm64": "aarch64"}.get(platform.machine(), platform.machine())
        query = f"architecture={machine}&image_type=jre&os={system}&vendor=eclipse"
        api = f"https://api.adoptium.net/v3/assets/latest/{JAVA}/hotspot?{query}"
        package = json.loads(_read(api))[0]["binary"]["package"]
        _download(package["link"], package["checksum"], HOME / "java")


def _java_home() -> Path:
    """The folder with `bin/java`. It lies deeper in the archive for macOS."""
    return next((HOME / "java").glob("**/bin/java")).parents[1]


def _read(address: str) -> str:
    # One of the two sites refuses Python's default name.
    request = urllib.request.Request(address, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return str(response.read().decode())


def _download(address: str, checksum: str, target: Path) -> None:
    print(f"Downloading {address}", flush=True)
    HOME.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HOME) as folder:
        archive, unpacked = Path(folder) / "archive.tar.gz", Path(folder) / "unpacked"
        request = urllib.request.Request(address, headers={"User-Agent": "curl/8"})
        with urllib.request.urlopen(request, timeout=60) as response, archive.open("wb") as file:
            shutil.copyfileobj(response, file)
        with archive.open("rb") as file:
            found = hashlib.file_digest(file, "sha256").hexdigest()
        if found != checksum:
            raise ValueError(f"Wrong checksum for {address}")
        with tarfile.open(archive) as tar:
            tar.extractall(unpacked, filter="data")
        # Moved only when complete, so an interrupted download is never mistaken for a full one.
        if target == HOME:
            for item in unpacked.iterdir():
                item.rename(HOME / item.name)
        else:
            unpacked.rename(target)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) == 2 else ""
    if command not in ("start", "stop", "status"):
        sys.exit(__doc__)
    server = Server(HOME / "server")
    result = getattr(server, command)()
    if command == "start":
        print(f"Neo4j is ready on {server.uri}, with a browser on http://127.0.0.1:7474")
    sys.exit(result or 0)
