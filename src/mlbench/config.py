"""Read and validate an explicit benchmark configuration."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class ConfigError(ValueError):
    """The selected configuration could not be loaded."""


class _ConfigLoader(yaml.SafeLoader):
    """Reject ambiguous mappings while retaining PyYAML's safe constructors."""

    def construct_mapping(
        self, node: yaml.MappingNode, deep: bool = False
    ) -> dict[Any, Any]:
        seen: set[str] = set()
        for key, _ in node.value:
            if (
                not isinstance(key, yaml.ScalarNode)
                or key.tag != "tag:yaml.org,2002:str"
            ):
                raise ConfigError("YAML configuration keys must be strings.")
            if key.value in seen:
                raise ConfigError(
                    f"Duplicate YAML key at line {key.start_mark.line + 1}."
                )
            seen.add(key.value)
        return super().construct_mapping(node, deep=deep)


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class LoggingConfig(_Settings):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    format: Literal["text", "json"]


class DirectoryConfig(_Settings):
    data_dir: Path
    artifact_dir: Path

    @field_validator("data_dir", "artifact_dir", mode="before")
    @classmethod
    def parse_directory(cls, value: object) -> Path:
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise ValueError("expected a non-empty directory path string")
        return Path(value)


class BenchmarkConfig(_Settings):
    random_seed: int = Field(ge=0, le=2**32 - 1)
    logging: LoggingConfig
    paths: DirectoryConfig


def load_config(path: Path) -> BenchmarkConfig:
    """Resolve directory settings against the selected YAML file's real parent."""
    try:
        source = path.resolve(strict=True)
        content = source.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ConfigError("Configuration file not found.") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise ConfigError("Cannot read configuration as a UTF-8 file.") from exc
    try:
        document = yaml.load(content, Loader=_ConfigLoader)
    except ConfigError:
        raise
    except (ValueError, IndexError, OverflowError, TypeError, RecursionError) as exc:
        raise ConfigError("Invalid YAML value.") from exc
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ConfigError(f"Invalid YAML{location}.") from exc

    try:
        config = BenchmarkConfig.model_validate(document)
    except ValidationError as exc:
        problems = []
        for error in exc.errors(include_input=False, include_url=False):
            location = ".".join(map(str, error["loc"])) or "document"
            problems.append(f"{location}: {error['msg']}")
        raise ConfigError("Invalid configuration: " + "; ".join(problems)) from exc

    try:
        directories = config.paths.model_copy(
            update={
                "data_dir": (source.parent / config.paths.data_dir).resolve(),
                "artifact_dir": (source.parent / config.paths.artifact_dir).resolve(),
            }
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise ConfigError("Cannot resolve configured directories.") from exc
    return config.model_copy(update={"paths": directories})
