# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile

from oceanbench.core.environment_variables import OceanbenchEnvironmentVariable

STAGE_ALL_KEY = "all"
DEFAULT_STAGE_MAX_WORKERS = min(4, os.cpu_count() or 1)
DEFAULT_REMOTE_HTTP_RETRIES = 5


@dataclass(frozen=True)
class RuntimeConfiguration:
    staged_components: tuple[str, ...] = ()
    stage_directory: str | None = None
    stage_max_workers: int = DEFAULT_STAGE_MAX_WORKERS
    remote_retries: int = DEFAULT_REMOTE_HTTP_RETRIES
    class4_fast_interpolation: bool = False

    def __post_init__(self):
        if self.stage_directory == "":
            object.__setattr__(self, "stage_directory", None)
        normalized_components = tuple(dict.fromkeys(component.strip().lower() for component in self.staged_components))
        if not normalized_components and self.stage_directory is not None:
            normalized_components = (STAGE_ALL_KEY,)
        if self.stage_max_workers < 1:
            raise ValueError("stage_max_workers must be greater than or equal to 1.")
        if self.remote_retries < 1:
            raise ValueError("remote_retries must be greater than or equal to 1.")
        object.__setattr__(self, "staged_components", normalized_components)

    def has_local_stage(self) -> bool:
        return bool(self.staged_components)

    def should_stage(self, stage_key: str) -> bool:
        normalized_stage_key = stage_key.strip().lower()
        return normalized_stage_key in self.staged_components or STAGE_ALL_KEY in self.staged_components

    def resolved_stage_directory(self) -> Path:
        if self.stage_directory is not None:
            return Path(self.stage_directory)
        return Path(tempfile.gettempdir()) / "oceanbench-stage"


TRUE_TEXTS = frozenset({"1", "true", "yes", "on"})
FALSE_TEXTS = frozenset({"0", "false", "no", "off"})


def parse_boolean(name: str, text: str | None, default: bool) -> bool:
    """A boolean setting: 1/true/yes/on or 0/false/no/off, any case. Unset or blank gives the default.

    Internal, used by edito/process.
    """
    if text is None or not text.strip():
        return default
    normalized = text.strip().lower()
    if normalized in TRUE_TEXTS:
        return True
    if normalized in FALSE_TEXTS:
        return False
    raise ValueError(f"{name} must be one of {sorted(TRUE_TEXTS | FALSE_TEXTS)}, not {text!r}.")


def parse_integer(name: str, text: str | None, default: int | None, minimum: int | None = None) -> int | None:
    """An integer setting, at least ``minimum`` when given; unset or blank gives the default."""
    if text is None or not text.strip():
        return default
    try:
        value = int(text.strip())
    except ValueError:
        raise ValueError(f"{name} must be an integer, not {text!r}.") from None
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, not {value}.")
    return value


def _environment_boolean(environment_variable: OceanbenchEnvironmentVariable, default: bool) -> bool:
    return parse_boolean(environment_variable.value, os.environ.get(environment_variable.value), default)


def _environment_integer(
    environment_variable: OceanbenchEnvironmentVariable, default: int | None, minimum: int | None = None
) -> int | None:
    return parse_integer(environment_variable.value, os.environ.get(environment_variable.value), default, minimum)


def _environment_text(environment_variable: OceanbenchEnvironmentVariable) -> str:
    return os.environ.get(environment_variable.value, "").strip()


def mixed_layer_depth_reuse_enabled() -> bool:
    return _environment_boolean(OceanbenchEnvironmentVariable.OCEANBENCH_MIXED_LAYER_DEPTH_REUSE, True)


def mixed_layer_depth_store_url() -> str:
    return _environment_text(OceanbenchEnvironmentVariable.OCEANBENCH_MIXED_LAYER_DEPTH_STORE).rstrip("/")


def mixed_layer_depth_store_verify_count() -> int:
    return _environment_integer(OceanbenchEnvironmentVariable.OCEANBENCH_MIXED_LAYER_DEPTH_STORE_VERIFY, 0, minimum=0)


def _parse_runtime_configuration_from_environment() -> RuntimeConfiguration:
    staged_components = tuple(
        component.strip()
        for component in os.environ.get(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE.value, "").split(",")
        if component.strip()
    )
    stage_directory = os.environ.get(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR.value)
    stage_max_workers = _environment_integer(
        OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_MAX_WORKERS, DEFAULT_STAGE_MAX_WORKERS
    )
    remote_retries = _environment_integer(
        OceanbenchEnvironmentVariable.OCEANBENCH_REMOTE_RETRIES, DEFAULT_REMOTE_HTTP_RETRIES
    )
    return RuntimeConfiguration(
        staged_components=staged_components,
        stage_directory=stage_directory,
        stage_max_workers=stage_max_workers,
        remote_retries=remote_retries,
        class4_fast_interpolation=_environment_boolean(
            OceanbenchEnvironmentVariable.OCEANBENCH_CLASS4_FAST_INTERPOLATION, False
        ),
    )


def runtime_configuration_from_environment() -> RuntimeConfiguration:
    return _parse_runtime_configuration_from_environment()


_runtime_configuration: RuntimeConfiguration | None = None


def current_runtime_configuration() -> RuntimeConfiguration:
    return _runtime_configuration or runtime_configuration_from_environment()


def set_runtime_configuration(runtime_configuration: RuntimeConfiguration) -> None:
    global _runtime_configuration
    _runtime_configuration = runtime_configuration
