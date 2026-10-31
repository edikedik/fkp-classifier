from pathlib import Path

import yaml
from easydict import EasyDict

from fkp.constants import DEFAULT_CONFIG_PATH


class ConfigLoader:
    def __init__(self, cfg_path: Path = DEFAULT_CONFIG_PATH):
        self.cfg_path = cfg_path
        self._cfg = EasyDict(yaml.safe_load(cfg_path.read_text()))

    @property
    def cfg(self) -> EasyDict:
        return self._cfg

    def lxt_features(self) -> EasyDict:
        return self._cfg.lXFeatures

    def pipeline(self) -> EasyDict:
        return self._cfg.Pipeline

    def discovery(self) -> EasyDict:
        return self.pipeline().get("discovery", EasyDict())


if __name__ == "__main__":
    raise RuntimeError
