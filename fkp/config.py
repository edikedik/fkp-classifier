"""Load the YAML pipeline configuration as attribute-accessible dictionaries."""

from pathlib import Path

import yaml
from easydict import EasyDict

from fkp.constants import DEFAULT_CONFIG_PATH


class ConfigLoader:
    """Read a YAML config file and expose its sections as ``EasyDict`` views.

    Parameters
    ----------
    cfg_path
        Path to the YAML config file.

    Attributes
    ----------
    cfg_path
        Path the config was loaded from.
    """

    def __init__(self, cfg_path: Path = DEFAULT_CONFIG_PATH) -> None:
        self.cfg_path = cfg_path
        self._cfg = EasyDict(yaml.safe_load(cfg_path.read_text()))

    @property
    def cfg(self) -> EasyDict:
        """Full parsed config."""
        return self._cfg

    def lxt_features(self) -> EasyDict:
        """Return the ``lXFeatures`` section."""
        return self._cfg.lXFeatures

    def pipeline(self) -> EasyDict:
        """Return the ``Pipeline`` section."""
        return self._cfg.Pipeline

    def discovery(self) -> EasyDict:
        """Return the ``discovery`` subsection of ``Pipeline`` (empty if absent)."""
        return self.pipeline().get("discovery", EasyDict())


if __name__ == "__main__":
    raise RuntimeError
