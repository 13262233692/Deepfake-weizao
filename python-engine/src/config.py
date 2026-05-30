import yaml
import os
from typing import Dict, Any


class Config:
    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        return {}

    @property
    def server(self) -> Dict[str, Any]:
        return self.config.get('server', {})

    @property
    def detection(self) -> Dict[str, Any]:
        return self.config.get('detection', {})

    @property
    def logging(self) -> Dict[str, Any]:
        return self.config.get('logging', {})

    def get(self, key: str, default: Any = None) -> Any:
        return self.config.get(key, default)
