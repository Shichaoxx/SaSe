"""Restore the original retail registration from Git and two private mount names."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


TEMPLATES = Path(__file__).resolve().parent
REPO = TEMPLATES.parents[1]
REVISION = "8c87a4adb5d23f8883bf26df963efb72d85b7b38"
FROZEN = {
    "preregistration.json": "e1d57ae2efc15350439111aeb331f864fa91d42e497ea18618dda243a0778c33",
    "launch-four.py": "d3b88b326ee26f855f2c36364f4fcb229de314797d4552d344f04ee9c1bbb8b0",
    "launch-two.py": "de352d612d90f84cbdbd184d9bd3509a899abea2cff66970398de3a75662d347",
}


def verified(name, data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name}: historical SHA-256 mismatch; check private mount names and archive revision")
    return data


def restore(home, data_root, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    # 先验内容身份，再发布目录。 / Verify every blob before publishing the package.
    files = {}
    for name, digest in FROZEN.items():
        template = (TEMPLATES / (name + ".in")).read_bytes()
        blob = template.replace(b"@ORIGINAL_HOME@", home.encode()).replace(b"@ORIGINAL_DATA@", data_root.encode())
        files[name] = verified(name, blob, digest)
    plan = json.loads(files["preregistration.json"])
    for name, digest in plan["source_sha256"].items():
        blob = subprocess.check_output(["git", "-C", str(REPO), "show", f"{REVISION}:{name}"])
        files[name] = verified(name, blob, digest)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "registration"
        stage.mkdir(mode=0o700)
        for name, blob in files.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob)
        for name in ("launch-four.py", "launch-two.py", "scripts/tau2-run.sh"):
            (stage / name).chmod(0o755)
        (stage / "README.md").symlink_to("scripts/tau2-prereg.md")
        (stage / "run.sh").symlink_to("scripts/tau2-run.sh")
        stage.rename(output)
    print(f"Verified and restored {len(files)} files and 2 symlinks to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-home", required=True, help="exact home prefix in the historical registration")
    parser.add_argument("--original-data", required=True, help="exact data-volume prefix in the historical registration")
    parser.add_argument("--output", required=True, type=Path, help="new private package directory")
    args = parser.parse_args()
    restore(args.original_home, args.original_data, args.output)
