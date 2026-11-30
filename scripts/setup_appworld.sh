#!/usr/bin/env bash
# Prepare the fixed ACE fork, real AppWorld data, and an isolated Python 3.11 env.
# No API credentials are read, and no model requests are made.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
appworld_python="${APPWORLD_PYTHON:-python3.11}"
appworld_venv="${APPWORLD_VENV:-$project_dir/.venv-appworld}"
export PYTHON_DOTENV_DISABLED=1
export APPWORLD_ROOT="${APPWORLD_ROOT:-$project_dir/.appworld}"
export PYTHONPATH="$project_dir/src${PYTHONPATH:+:$PYTHONPATH}"
# --direct affects only this installer process, preserving host proxy settings.
if [[ "${1:-}" == "--direct" ]]; then
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
    shift
fi
if [[ $# -gt 0 ]]; then
    printf 'Usage: %s [--direct]\n' "$0" >&2
    exit 2
fi
"$appworld_python" -c 'import sys; assert sys.version_info >= (3, 11), "Python >=3.11 is required"'
"$appworld_python" - "$project_dir" <<'PY'
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tarfile
from urllib.request import Request, urlopen

project = Path(sys.argv[1])
source = project / "vendor" / "ace-appworld"
commit = "9f3e92155345a9159f3a8b25abc334eeca05b545"
repository = "https://github.com/ace-agent/ace-appworld"

def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": "rsi-appworld-setup"}), timeout=60) as response:
        return response.read()

metadata_path = source / "RSI_SOURCE.json"
if not source.exists():
    archive = fetch(f"https://api.github.com/repos/ace-agent/ace-appworld/tarball/{commit}")
    source.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
        for member in bundle.getmembers():
            member.name = "/".join(member.name.split("/")[1:])
            if not member.name:
                continue
            if member.name.startswith("/") or ".." in Path(member.name).parts or member.issym() or member.islnk():
                raise ValueError("Unsafe source archive member")
            bundle.extract(member, source)
    metadata = {"repository": repository, "commit": commit, "transport": "GitHub tarball",
                "archive_sha256": hashlib.sha256(archive).hexdigest()}
elif metadata_path.exists():
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("commit") != commit:
        raise RuntimeError("Existing vendor directory has a different recorded commit")
else:
    raise RuntimeError("Existing vendor directory lacks RSI_SOURCE.json; refusing to overwrite it")

# Remove upstream example credential literals before installing/importing clients.
sanitized = []
for file in source.rglob("*.py"):
    text = file.read_text()
    text, count = re.subn(
        r'''api_key\s*=\s*(["'])([^"']+)\1''',
        'api_key=os.environ.get("SAMBANOVA_API_KEY", "")', text,
    )
    if count:
        if "import os" not in text:
            text = "import os\n" + text
        file.write_text(text)
        sanitized.append({"path": str(file.relative_to(source)), "replacements": count})
if sanitized:
    metadata.setdefault("local_modifications", {})["credential_literals_removed"] = sanitized

bundles = {
    "src/appworld/.source/apps.bundle": (179048, "ed68e817a989a6dc23d9c010f21d874b8cd0420aa9321d9f18a6252da0a7d388"),
    "src/appworld/.source/tests.bundle": (171579, "f851d247dc5a3401e48a74ef29e72376c4d139a13672962e84c192d8aa377620"),
    "generate/.source/data.bundle": (1507078, "eb49a92af1500732afa32767328ac7f5c0ad4ee312c265fc21268a5541ad8eb8"),
    "generate/.source/tasks.bundle": (160921, "293f514642e9d43297a0a592c4dd16647c889917e1252ea6046ef3ceb31a773d"),
}
for relative, (size, digest) in bundles.items():
    destination = source / relative
    data = destination.read_bytes() if destination.exists() else b""
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        data = fetch(f"https://media.githubusercontent.com/media/ace-agent/ace-appworld/{commit}/{relative}")
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"LFS bundle verification failed: {relative}")
        destination.write_bytes(data)
metadata["lfs_bundles"] = {relative: {"bytes": size, "sha256": digest}
                           for relative, (size, digest) in bundles.items()}
metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
print(f"Pinned and sanitized AppWorld source: {source}")
PY

if [[ ! -x "$appworld_venv/bin/python" ]]; then
    "$appworld_python" -m venv "$appworld_venv"
fi
# AppWorld's old Pydantic schema hook breaks with current Pydantic 2.14.
"$appworld_venv/bin/python" -m pip install \
    -e "$project_dir/vendor/ace-appworld" \
    'pydantic==2.10.6' 'ipython==8.32.0' 'click<8.2' 'jinja2>=3.1.3,<4'
(
    cd -- "$project_dir/vendor/ace-appworld"
    "$appworld_venv/bin/python" -c 'from appworld.install import install_repo; install_repo()'
)
if [[ ! -d "$APPWORLD_ROOT/data/tasks" ]]; then
    mkdir -p -- "$APPWORLD_ROOT"
    "$appworld_venv/bin/python" - <<'PY'
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen
from appworld.common.constants import PASSWORD, SALT
from appworld.common.path_store import path_store
from appworld.common.utils import unpack_bundle

url = "https://s3.us-west-2.amazonaws.com/appworld.dev/data-0.1.0.bundle"
root = Path(path_store.root)
cache = root / ".tmp" / "data-0.1.0.bundle"
cache.parent.mkdir(parents=True, exist_ok=True)
with urlopen(Request(url, headers={"User-Agent": "rsi-appworld-setup"}), timeout=60) as response:
    expected_size = int(response.headers.get("Content-Length", 0))
    sha = hashlib.sha256()
    with cache.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            sha.update(chunk)
            output.write(chunk)
if expected_size and cache.stat().st_size != expected_size:
    raise RuntimeError("Incomplete AppWorld data download")
unpack_bundle(bundle_file_path=str(cache), base_directory=str(root), password=PASSWORD, salt=SALT)
provenance = {"url": url, "bytes": cache.stat().st_size, "sha256": sha.hexdigest(),
              "note": "Official whole benchmark archive; reference answers are not learning inputs outside train."}
(root / "DATA_SOURCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
print("Official data prepared:", root / "data")
PY
fi
"$appworld_venv/bin/python" -m pip check
"$appworld_venv/bin/python" -m rsi.appworld_env --root "$APPWORLD_ROOT" --smoke \
    --output "$APPWORLD_ROOT/ADAPTER_SMOKE.json"
"$appworld_venv/bin/python" -m pip freeze > "$APPWORLD_ROOT/installed-requirements.txt"
