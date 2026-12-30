"""Verify original archives and prepare a disposable, private offline replay.

Do not commit the extracted archive or distribute it. No network operations.
"""
import argparse
import hashlib
import shutil
from pathlib import Path, PurePosixPath
import stat
import zipfile

DIGESTS = (
    "c9f55b84ef47239c9fe5810cf83d196df3e389cfbf0c708edff204ae0cdb86c9",
    "5ccde6af0e189d9e73ce21f9b5c13c65115b39d9b2550350df6156df393c13e3",
)

def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def verify_manifest(z, manifest_name):
    prefix = PurePosixPath(manifest_name).parent
    count = 0
    for line in z.read(manifest_name).decode("utf-8").splitlines():
        expected, relative = line.split(maxsplit=1)
        name = str(prefix / relative.lstrip("*"))
        if hashlib.sha256(z.read(name)).hexdigest() != expected:
            raise ValueError(f"Manifest mismatch: {name}")
        count += 1
    return count

def safe_extract(z, destination):
    for info in z.infolist():
        path = PurePosixPath(info.filename)
        if path.is_absolute() or ".." in path.parts or stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError(f"Unsafe archive path: {info.filename}")
    z.extractall(destination)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s174", type=Path)
    parser.add_argument("s175", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    destination = args.destination.resolve()
    repo = Path(__file__).resolve().parents[1]
    if destination == repo or repo in destination.parents:
        raise ValueError("Choose a fresh replay directory outside the Git repository")
    if destination.exists():
        raise FileExistsError(destination)
    for source, digest in zip((args.s174, args.s175), DIGESTS):
        if sha256_file(source) != digest:
            raise ValueError(f"Archive digest mismatch: {source.name}")
    with zipfile.ZipFile(args.s174) as s174, zipfile.ZipFile(args.s175) as s175:
        a = verify_manifest(s174, "SHA256SUMS.txt")
        b = verify_manifest(s175, "S175_private/SHA256SUMS.txt")
        destination.mkdir(parents=True, exist_ok=False)
        try:
            safe_extract(s174, destination)
            safe_extract(s175, destination)
            for name in ("ablation175_fast.py", "s175_diagnostics.py"):
                shutil.copy2(destination / "S175_private" / name, destination / "folds159" / name)
        except Exception:
            shutil.rmtree(destination)
            raise
    print(f"Verified {a} S174 and {b} S175 manifest entries.")
    print(f"Private replay staged in {destination / 'folds159'}; do not publish the extracted data.")

if __name__ == "__main__":
    main()
