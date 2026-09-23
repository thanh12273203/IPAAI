import json
from dataclasses import asdict
from pathlib import Path
from typing import Type, TypeVar, Union


Config = TypeVar('Config', bound='JsonConfig')


class JsonConfig:
    def save(self, path: Union[str, Path]) -> None:
        """
        Persist dataclass settings as JSON.

        Parameters
        ----------
        path : str or Path
            Destination in an existing directory.
        """
        Path(path).write_text(json.dumps(asdict(self), indent=2) + '\n', encoding='utf-8')

    @classmethod
    def load(cls: Type[Config], path: Union[str, Path]) -> Config:
        """
        Restore settings through the configuration class's validation.

        Parameters
        ----------
        path : str or Path
            Previously saved JSON file.

        Returns
        -------
        Config
            Validated instance of the configuration class used to load it.
        """
        return cls(**json.loads(Path(path).read_text(encoding='utf-8')))
