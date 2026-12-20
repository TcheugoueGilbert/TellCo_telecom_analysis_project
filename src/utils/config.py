"""
Configuration management for the TellCo analysis project.
"""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv

load_dotenv()


@dataclass
class DatabaseConfig:
    """Database configuration settings."""

    host: str = os.getenv("DB_HOST", "localhost")
    port: int = int(os.getenv("DB_PORT", "5432"))
    database: str = os.getenv("DB_NAME", "tellco_db")
    user: str = os.getenv("DB_USER", "postgres")
    password: str = os.getenv("DB_PASSWORD", "postgres")
    connection_string_override: Optional[str] = os.getenv("DB_CONNECTION_STRING")

    @property
    def connection_string(self) -> str:
        """Return SQLAlchemy connection string."""
        if self.connection_string_override:
            return self.connection_string_override
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"


@dataclass
class ModelConfig:
    """Model configuration settings."""

    n_clusters_engagement: int = 3
    n_clusters_experience: int = 3
    n_clusters_satisfaction: int = 2
    random_state: int = 42
    test_size: float = 0.2
    model_type: str = "random_forest"  # or "linear_regression"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "n_clusters_engagement": self.n_clusters_engagement,
            "n_clusters_experience": self.n_clusters_experience,
            "n_clusters_satisfaction": self.n_clusters_satisfaction,
            "random_state": self.random_state,
            "test_size": self.test_size,
            "model_type": self.model_type,
        }


@dataclass
class AppConfig:
    """Application configuration."""

    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data_path: str = os.getenv("DATA_PATH", "data/raw/")
    processed_path: str = os.getenv("PROCESSED_PATH", "data/processed/")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def from_yaml(cls, path: str) -> "AppConfig":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            config_dict = yaml.safe_load(f)

        config = cls()
        config.database = DatabaseConfig(**config_dict.get("database", {}))
        config.model = ModelConfig(**config_dict.get("model", {}))
        config.data_path = config_dict.get("data_path", config.data_path)
        config.processed_path = config_dict.get("processed_path", config.processed_path)
        config.log_level = config_dict.get("log_level", config.log_level)

        return config


# Global configuration instance
config = AppConfig()
