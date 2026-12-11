"""Locate and fetch large runtime assets that are not shipped with the package."""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from loguru import logger
from tqdm import tqdm

from fkp.constants import (
    CACHE_DIR,
    HMM_BUNDLE_SHA256,
    HMM_BUNDLE_URL,
    HMM_DIR_ENV,
    HMM_FILES,
    HMMS_BASE,
)

_CHUNK_SIZE = 1 << 20


def has_hmms(path: Path) -> bool:
    """Check that ``path`` contains every annotation HMM file."""
    return all((path / name).is_file() for name in HMM_FILES.values())


def sha256sum(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, nopbar: bool = False) -> Path:
    """Stream ``url`` into ``dest``.

    Parameters
    ----------
    url
        Address to fetch.
    dest
        Output file path.
    nopbar
        Disable the download progress bar.

    Returns
    -------
    dest
        Path of the downloaded file.

    Raises
    ------
    RuntimeError
        If the URL cannot be fetched.
    """
    try:
        with urllib.request.urlopen(url) as response, dest.open("wb") as f:
            total = int(response.headers.get("Content-Length", 0)) or None
            with tqdm(
                total=total, unit="B", unit_scale=True, desc=dest.name, disable=nopbar
            ) as pbar:
                for chunk in iter(lambda: response.read(_CHUNK_SIZE), b""):
                    f.write(chunk)
                    pbar.update(len(chunk))
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Failed to download {url}: {e}. Download the archive manually, extract it and "
            f"point ${HMM_DIR_ENV} to the resulting directory."
        ) from e
    return dest


def fetch_hmms(
    dest: Path = CACHE_DIR / "hmm",
    url: str = HMM_BUNDLE_URL,
    sha256: str = HMM_BUNDLE_SHA256,
    overwrite: bool = False,
    nopbar: bool = False,
) -> Path:
    """Download, verify, and extract the annotation HMM bundle into ``dest``.

    Parameters
    ----------
    dest
        Target directory; replaced atomically once the bundle is verified.
    url
        Bundle (``.tar.gz``) URL.
    sha256
        Expected SHA-256 of the bundle.
    overwrite
        Re-download even if ``dest`` already holds all HMM files.
    nopbar
        Disable the download progress bar.

    Returns
    -------
    dest
        Directory containing the HMM files.

    Raises
    ------
    ValueError
        If the checksum does not match or the bundle lacks expected files.
    """
    if has_hmms(dest) and not overwrite:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Fetching annotation HMMs from {url} into {dest}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        archive = download(url, Path(tmp) / "hmms.tar.gz", nopbar)
        if (actual := sha256sum(archive)) != sha256:
            raise ValueError(f"Checksum mismatch for {url}: expected {sha256}, got {actual}")
        extracted = Path(tmp) / "hmm"
        with tarfile.open(archive) as tar:
            tar.extractall(extracted, filter="data")
        if not has_hmms(extracted):
            raise ValueError(f"Bundle {url} lacks some of the expected files: {HMM_FILES}")
        if dest.exists():
            shutil.rmtree(dest)
        extracted.rename(dest)
    logger.info(f"Annotation HMMs ready in {dest}")
    return dest


def hmm_dir() -> Path:
    """Directory with the annotation HMMs, fetching them on first use.

    Lookup order: ``$FKP_HMM_DIR``, then ``fkp/resources/hmm`` (source checkout), then the
    user cache (downloaded if missing).

    Returns
    -------
    path
        Directory containing the HMM files.

    Raises
    ------
    FileNotFoundError
        If ``$FKP_HMM_DIR`` is set but lacks some HMM files.
    """
    if env := os.environ.get(HMM_DIR_ENV):
        path = Path(env)
        if not has_hmms(path):
            raise FileNotFoundError(
                f"${HMM_DIR_ENV}={path} lacks some of the expected files: "
                f"{list(HMM_FILES.values())}"
            )
        return path
    if has_hmms(HMMS_BASE):
        return HMMS_BASE
    return fetch_hmms()
