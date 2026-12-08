"""Read and write reusable simulation and recording settings."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from shoalsim.model.configuration import Configuration
from shoalsim.persistence.recording import DEFAULT_INTERVAL
from shoalsim.persistence.write_atomic import write_atomically

MAX_INTERVAL = 1_000_000


@dataclass(frozen=True)
class RecordingSettings:
    """Preset options for capturing a run."""

    enabled: bool = True
    interval: int = DEFAULT_INTERVAL

    def __post_init__(self) -> None:
        """Reject recording options that the application cannot apply."""
        if type(self.enabled) is not bool:
            raise ValueError("Record run must be true or false.")

        if type(self.interval) is not int or not 1 <= self.interval <= MAX_INTERVAL:
            raise ValueError(
                f"Recording interval must be between 1 and {MAX_INTERVAL} steps."
            )


@dataclass(frozen=True)
class Preset:
    """Model configuration and the options for recording future runs."""

    config: Configuration
    recording: RecordingSettings = RecordingSettings()

    @classmethod
    def load(cls, path: Path) -> Preset:
        """
        Load a preset, using default recording settings for older files.

        :param path: JSON preset file.
        :return: Validated preset.
        :raises ValueError: The preset contains invalid settings.
        """
        content = path.read_text(encoding="utf-8")
        config = Configuration.from_json(content)
        settings = json.loads(content).get("recording", {})
        if (
            not isinstance(settings, dict)
            or settings.keys() - asdict(RecordingSettings()).keys()
        ):
            raise ValueError("Invalid recording settings.")

        return cls(config, RecordingSettings(**settings))

    def save(self, path: Path) -> None:
        """Save the preset as JSON, replacing the destination atomically.

        :param path: Destination JSON file.
        :raises OSError: The preset could not be saved.
        """
        write_atomically(path, (self.to_json().encode("utf-8"),))

    def to_json(self) -> str:
        """
        Encode the preset while retaining the model configuration format.

        :return: JSON text.
        """
        data = json.loads(self.config.to_json())
        data["recording"] = asdict(self.recording)
        return json.dumps(data, indent=2) + "\n"
