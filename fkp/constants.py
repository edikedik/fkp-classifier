"""Package-wide paths, names, and download locations of external resources."""

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.parent
_DATA_ROOT_FILE = _PROJECT_ROOT / ".data_root"


def data_root() -> Path:
    """Resolve the data root directory from the ``.data_root`` file in the project root.

    The file should contain a single line with the absolute path to the data directory.

    Returns
    -------
    root
        Existing data directory.

    Raises
    ------
    FileNotFoundError
        If the ``.data_root`` file is missing.
    ValueError
        If the path in ``.data_root`` doesn't point to an existing directory.
    """
    if not _DATA_ROOT_FILE.exists():
        raise FileNotFoundError(
            f"Data root config not found: {_DATA_ROOT_FILE}. "
            f"Create a `.data_root` file in the project root with the path "
            f"to your data directory."
        )
    root = Path(_DATA_ROOT_FILE.read_text().strip())
    if not root.is_dir():
        raise ValueError(
            f"Data root directory does not exist: {root}. " f"Check the path in {_DATA_ROOT_FILE}."
        )
    return root


PLANT_HMM_URL = (
    "https://raw.githubusercontent.com/edikedik/tkp-finder/master"
    "/Appendix_4/Plant_Pkinase_fam.hmm"
)
PSKD_NAME = "PSKD"
HIT_SEP = "~"
DATA_PATH = Path(__file__).parent.parent / "data"
RESOURCES_PATH = Path(__file__).parent / "resources"
HMMS_BASE = RESOURCES_PATH / "hmm"
MSA_PATH = RESOURCES_PATH / "sbmsa_latest.fasta"
PLANT_HMMS_PATH = RESOURCES_PATH / "plant_hmms"
DEFAULT_CONFIG_PATH = RESOURCES_PATH / "config.yaml"
GO_TERMS_PATH = RESOURCES_PATH / "go_terms.json"
CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fkp"

# Annotation HMMs are not shipped with the package; they are fetched on first use.
# Lookup order: $FKP_HMM_DIR -> HMMS_BASE (source checkout) -> CACHE_DIR / "hmm".
HMM_DIR_ENV = "FKP_HMM_DIR"
HMM_FILES = {
    "pfam_domain": "Domain.h3m",
    "pfam_family": "Family.h3m",
    "pfam_motif": "Motif.h3m",
    "plants_pkfam": "PKFamilyPlants.h3m",
    "kincore_pkfam": "PKFamilyKincore.h3m",
}
# TODO: fill in the record ID once the Zenodo draft is created
HMM_BUNDLE_URL = "https://zenodo.org/records/TODO/files/fkp-hmms-v1.tar.gz?download=1"
HMM_BUNDLE_SHA256 = "883f7788ba4667e61e51ba0123449193cb5b3705ac766df2e650da189e77111e"


if __name__ == "__main__":
    raise RuntimeError
