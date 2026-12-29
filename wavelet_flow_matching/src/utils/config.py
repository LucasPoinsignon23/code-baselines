
import yaml
import os
from typing import Dict, Any, Optional


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    merged = base_config.copy()

    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value

    return merged


def save_config(config: Dict[str, Any], save_path: str) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)


class ConfigManager:
    """Loads default.yaml."""

    def __init__(self, config_dir: str = ".."):
        self.config_dir = config_dir
        self.config = None

    def load(self, dataset_name: Optional[str] = None, config_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        default_config_path = os.path.join(self.config_dir, "default.yaml")
        self.config = load_config(default_config_path)

        if dataset_name:
            self.config.setdefault('dataset', {})['name'] = dataset_name

        if config_overrides:
            self.config = merge_configs(self.config, config_overrides)

        return self.config

    def get(self, key_path: str, default: Any = None) -> Any:
        if self.config is None:
            raise ValueError("Configuration not loaded. Call load() first.")

        keys = key_path.split('.')
        value = self.config

        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default

        return value

    def update(self, key_path: str, value: Any) -> None:
        if self.config is None:
            raise ValueError("Configuration not loaded. Call load() first.")

        keys = key_path.split('.')
        config_ref = self.config

        for key in keys[:-1]:
            if key not in config_ref:
                config_ref[key] = {}
            config_ref = config_ref[key]

        config_ref[keys[-1]] = value
