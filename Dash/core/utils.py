
"""
Utility functions for file operations, path management, and serialization.
"""
import os
import json
import joblib
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd


# ==================== Path Management ====================

def get_project_root() -> Path:
    """Get the project root directory"""
    return Path(__file__).parent.parent


def get_uploads_dir() -> Path:
    """Get or create the uploads directory"""
    uploads_dir = get_project_root() / "uploads"
    uploads_dir.mkdir(exist_ok=True)
    return uploads_dir


def get_saved_models_dir() -> Path:
    """Get or create the saved models directory"""
    models_dir = get_project_root() / "core" / "saved_models"
    models_dir.mkdir(exist_ok=True)
    return models_dir


def get_dataset_path() -> Path:
    """Get path to the uploaded dataset"""
    return get_uploads_dir() / "uploaded_dataset.csv"


def get_model_path() -> Path:
    """Get path to the saved model"""
    return get_saved_models_dir() / "trained_model.pkl"


def get_pipeline_path() -> Path:
    """Get path to the saved pipeline"""
    return get_saved_models_dir() / "pipeline.pkl"


# ==================== File Operations ====================

def save_dataset(df: pd.DataFrame, filename: str = "uploaded_dataset.csv") -> Path:
    """
    Save a DataFrame to the uploads directory

    Args:
        df: DataFrame to save
        filename: Name of the file to save

    Returns:
        Path to the saved file
    """
    uploads_dir = get_uploads_dir()

    # Always save using a fixed filename
    file_path = uploads_dir / "uploaded_dataset.csv"

    df.to_csv(file_path, index=False)

    return file_path


def load_dataset(filepath: str = None) -> pd.DataFrame:
    """
    Load a DataFrame from a CSV file

    Args:
        filepath: Path to the CSV file. If None, uses default dataset path

    Returns:
        Loaded DataFrame
    """
    if filepath is None:
        filepath = get_dataset_path()
    return pd.read_csv(filepath)


def save_model(model: Any, filename: str = "trained_model.pkl") -> Path:
    """
    Save a trained model using joblib

    Args:
        model: Trained model object
        filename: Name of the file to save

    Returns:
        Path to the saved model
    """
    models_dir = get_saved_models_dir()
    file_path = models_dir / filename
    joblib.dump(model, file_path)
    return file_path


def load_model(filepath: str = None) -> Any:
    """
    Load a trained model using joblib

    Args:
        filepath: Path to the model file. If None, uses default model path

    Returns:
        Loaded model object
    """
    if filepath is None:
        filepath = get_model_path()
    return joblib.load(filepath)


def save_pipeline(pipeline: Dict[str, Any], filename: str = "pipeline.pkl") -> Path:
    """
    Save a complete pipeline (model, scalers, encoders, metadata) using joblib

    Args:
        pipeline: Dictionary containing pipeline components
        filename: Name of the file to save

    Returns:
        Path to the saved pipeline
    """
    models_dir = get_saved_models_dir()
    file_path = models_dir / filename
    joblib.dump(pipeline, file_path)
    return file_path


def load_pipeline(filepath: str = None) -> Dict[str, Any]:
    """
    Load a complete pipeline using joblib

    Args:
        filepath: Path to the pipeline file. If None, uses default pipeline path

    Returns:
        Dictionary containing pipeline components
    """
    if filepath is None:
        filepath = get_pipeline_path()
    return joblib.load(filepath)


# ==================== Serialization Helpers ====================

def json_serialize(obj: Any) -> str:
    """
    Serialize an object to JSON string

    Args:
        obj: Object to serialize

    Returns:
        JSON string representation
    """
    return json.dumps(obj, default=str)


def json_deserialize(json_str: str) -> Any:
    """
    Deserialize a JSON string to an object

    Args:
        json_str: JSON string to deserialize

    Returns:
        Deserialized object
    """
    return json.loads(json_str)


def ensure_dir_exists(dir_path: Path) -> None:
    """
    Ensure a directory exists, create if it doesn't

    Args:
        dir_path: Path to the directory
    """
    dir_path.mkdir(parents=True, exist_ok=True)


def clean_uploads_dir() -> None:
    """Remove all files from the uploads directory"""
    uploads_dir = get_uploads_dir()
    for file in uploads_dir.glob("*"):
        if file.is_file():
            file.unlink()


def clean_saved_models_dir() -> None:
    """Remove all files from the saved models directory"""
    models_dir = get_saved_models_dir()
    for file in models_dir.glob("*"):
        if file.is_file():
            file.unlink()


# ==================== Data Validation ====================

def validate_dataframe(df: pd.DataFrame) -> bool:
    """
    Validate that a DataFrame is suitable for ML operations

    Args:
        df: DataFrame to validate

    Returns:
        True if valid, False otherwise
    """
    if df.empty:
        return False
    if len(df.columns) < 2:
        return False
    return True


def get_file_size(file_path: Path) -> str:
    """
    Get human-readable file size

    Args:
        file_path: Path to the file

    Returns:
        Human-readable file size string
    """
    size_bytes = file_path.stat().st_size
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"
