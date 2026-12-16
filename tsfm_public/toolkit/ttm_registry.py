# Copyright contributors to the TSFM project
#
"""Registry of published TTM models, backed by resources/model_paths_config/ttm.yaml."""

import os
from functools import lru_cache
from importlib import resources
from typing import Dict

import yaml


GRANITE_FAMILY = "ibm-granite-models"
_CONFIG_PACKAGE = "tsfm_public.resources.model_paths_config"
_CONFIG_FILE = "ttm.yaml"


@lru_cache(maxsize=1)
def _load_config() -> dict:
    """Load ttm.yaml once per process."""
    config_dir = resources.files(_CONFIG_PACKAGE)
    with open(os.path.join(config_dir, _CONFIG_FILE), "r") as file:
        return yaml.safe_load(file)


class TTMRegistry:
    """Lookups of released TTM models, based on ttm.yaml.

    Release and revision maps only cover the Granite family, since some
    revisions appear in both the Granite and Research families.
    """

    @staticmethod
    def release_paths() -> Dict[str, str]:
        """Supported releases and their model card paths.

        Returns dict where releases are keys and values are paths.
        """
        release_map = {}
        family = _load_config()[GRANITE_FAMILY]
        for entry in family.values():
            release = entry["release"]
            path = entry["model_card"]
            if release in release_map and release_map[release] != path:
                raise RuntimeError("Duplicate paths for same release!")
            release_map[release] = path

        return release_map

    @staticmethod
    def revision_paths() -> Dict[str, str]:
        """Supported revision keys and their model card paths.

        Returns dict where revision keys are keys and values are paths.
        """
        family = _load_config()[GRANITE_FAMILY]
        return {key: entry["model_card"] for key, entry in family.items()}

    @classmethod
    def quantile_support(cls) -> Dict[str, bool]:
        """Whether quantile predictions are supported for each TTM release.

        Returns dict where keys are releases and values are bool.
        """
        # quantile predictions only supported for r3
        return {release: release == "r3" for release in cls.release_paths()}

    @classmethod
    def release_from(cls, path_or_revision: str) -> str:
        """Extract the TTM release as the part behind the last dash."""
        release = path_or_revision.split(sep="-")[-1]
        if release not in cls.release_paths():
            raise ValueError("Release not recognized.")

        return release

    @staticmethod
    def revision(key: str, family: str = GRANITE_FAMILY) -> str:
        """Retrieve the revision field for a family and key."""
        return _load_config()[family][key]["revision"]
