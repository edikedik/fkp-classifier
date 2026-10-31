"""Build the annotation HMM bundle uploaded to Zenodo and fetched by :func:`fkp.assets.hmm_dir`.

The bundle is a deterministic ``.tar.gz`` (sorted members, zeroed mtimes/owners) holding the
binary ``.h3m`` files listed in :data:`fkp.constants.HMM_FILES` plus a ``MANIFEST.json`` with
per-file checksums and provenance. Pressed ``.h3p`` profiles are not needed and are excluded.

After a rebuild, update ``HMM_BUNDLE_SHA256`` (and ``HMM_BUNDLE_URL`` after upload) in
``fkp/constants.py``.
"""

from __future__ import annotations

import gzip
import io
import json
import sys
import tarfile
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fkp.assets import sha256sum
from fkp.constants import HMM_FILES, HMMS_BASE, PLANT_HMM_URL, data_root

BUNDLE_VERSION = 1
PFAM_RELEASE = "35.0"
PFAM_URL = f"https://ftp.ebi.ac.uk/pub/databases/Pfam/releases/Pfam{PFAM_RELEASE}/Pfam-A.hmm.gz"
KINCORE_URL = "https://github.com/DunbrackLab/Kincore-standalone2"

SOURCES = {
    "Domain.h3m": f"Pfam {PFAM_RELEASE} ({PFAM_URL}), entries with TP=Domain",
    "Family.h3m": f"Pfam {PFAM_RELEASE} ({PFAM_URL}), entries with TP=Family",
    "Motif.h3m": f"Pfam {PFAM_RELEASE} ({PFAM_URL}), entries with TP=Motif",
    "PKFamilyPlants.h3m": f"Plant protein kinase family HMMs ({PLANT_HMM_URL})",
    "PKFamilyKincore.h3m": f"KinCore protein kinase family HMMs ({KINCORE_URL})",
}


def _add(tar: tarfile.TarFile, name: str, data: io.BufferedIOBase, size: int) -> None:
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime = size, 0o644, 0
    tar.addfile(info, data)


def build(src_dir: Path, output: Path) -> str:
    """Pack the HMMs from *src_dir* into *output* and return the bundle's SHA-256."""
    names = sorted(HMM_FILES.values())
    manifest = {
        "bundle": "fkp-hmms",
        "version": BUNDLE_VERSION,
        "files": {
            name: {
                "sha256": sha256sum(src_dir / name),
                "size": (src_dir / name).stat().st_size,
                "source": SOURCES[name],
            }
            for name in names
        },
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode()

    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        output.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        _add(tar, "MANIFEST.json", io.BytesIO(manifest_bytes), len(manifest_bytes))
        for name in names:
            with (src_dir / name).open("rb") as f:
                _add(tar, name, f, (src_dir / name).stat().st_size)

    digest = sha256sum(output)
    logger.info(f"Wrote {output} ({output.stat().st_size / 1e6:.1f} MB), sha256={digest}")
    return digest


if __name__ == "__main__":
    build(HMMS_BASE, data_root() / "zenodo" / f"fkp-hmms-v{BUNDLE_VERSION}.tar.gz")
