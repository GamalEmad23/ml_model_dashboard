
"""
Core ML pipeline containing all machine learning logic.
This module serves as the single source of truth for all ML operations.
"""
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    confusion_matrix
)

# Try importing SMOTE, fallback if not available
try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

from .utils import save_pipeline, load_pipeline, get_dataset_path, get_model_path, get_pipeline_path
from .schemas import FeatureInfo, NumericFeatureInfo, CategoricalFeatureInfo


# ==================== Dataset Loading and Parsing ====================

def load_dataset(filepath: str = None) -> pd.DataFrame:
    """
    Load a dataset from CSV file

    Args:
        filepath: Path to CSV file. If None, uses default dataset path

    Returns:
        Loaded DataFrame
    """
    if filepath is None:
        filepath = get_dataset_path()
    return pd.read_csv(filepath)


def parse_dataset(df: pd.DataFrame) -> dict:
    """
    Parse dataset and extract metadata

    Args:
        df: Input DataFrame

    Returns:
        Dictionary containing dataset metadata
    """
    return {
        'rows': len(df),
        'columns': len(df.columns),
        'numeric_columns': df.select_dtypes(include='number').columns.tolist(),
        'categorical_columns': df.select_dtypes(exclude='number').columns.tolist(),
        'all_columns': df.columns.tolist(),
        'null_count': int(df.isnull().sum().sum())
    }


# ==================== Feature Detection ====================

def detect_feature_types(df: pd.DataFrame, target: str = None) -> tuple:
    """
    Detect numeric and categorical features

    Args:
        df: Input DataFrame
        target: Target column name (to exclude from features)

    Returns:
        Tuple of (numeric_cols, categorical_cols, feature_info)
    """
    X = df.drop(columns=[target]) if target else df.copy()
    feature_info = {}
    numeric_cols, categorical_cols = [], []

    for col in X.columns:
        is_numeric_dtype = pd.api.types.is_numeric_dtype(X[col])
        unique_vals = X[col].dropna().unique().tolist()

        # Use dropdown only for object/string columns with ≤20 unique values
        if not is_numeric_dtype and len(unique_vals) <= 20:
            feature_info[col] = {
                "type": "categorical",
                "values": [str(v) for v in unique_vals]
            }
            categorical_cols.append(col)
        else:
            feature_info[col] = {
                "type": "numeric",
                "min": float(X[col].min()),
                "max": float(X[col].max()),
                "mean": float(X[col].mean())
            }
            numeric_cols.append(col)

    return numeric_cols, categorical_cols, feature_info


# ==================== Preprocessing ====================

def handle_missing_values(df: pd.DataFrame, numeric_cols: list, 
                         categorical_cols: list, method: str = "fill") -> pd.DataFrame:
    """
    Handle missing values in the dataset

    Args:
        df: Input DataFrame
        numeric_cols: List of numeric column names
        categorical_cols: List of categorical column names
        method: Method to handle missing values ('fill' or 'drop')

    Returns:
        DataFrame with missing values handled
    """
    df = df.copy()

    if method == "fill":
        for col in numeric_cols:
            df[col] = df[col].fillna(df[col].median())
        for col in categorical_cols:
            mode_val = df[col].mode()
            df[col] = df[col].fillna(mode_val[0] if len(mode_val) > 0 else "Unknown")
    else:  # drop
        df = df.dropna()

    return df


def encode_categorical_features(df: pd.DataFrame, categorical_cols: list) -> tuple:
    """
    Encode categorical features using LabelEncoder

    Args:
        df: Input DataFrame
        categorical_cols: List of categorical column names

    Returns:
        Tuple of (encoded DataFrame, encoders dict)
    """
    df = df.copy()
    encoders = {}

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = {
            'classes': le.classes_.tolist(),
            'encoder': le
        }

    return df, encoders


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame, 
                  numeric_cols: list) -> tuple:
    """
    Scale numeric features using StandardScaler

    Args:
        X_train: Training features
        X_test: Test features
        numeric_cols: List of numeric column names

    Returns:
        Tuple of (scaled X_train, scaled X_test, scaler params)
    """
    if not numeric_cols:
        return X_train, X_test, None

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

    scaler_params = {
        'mean': scaler.mean_.tolist(),
        'scale': scaler.scale_.tolist(),
        'scaler': scaler
    }

    return X_train_scaled, X_test_scaled, scaler_params


def handle_class_imbalance(X_train: pd.DataFrame, y_train: np.ndarray, 
                         method: str = "none") -> tuple:
    """
    Handle class imbalance using SMOTE or class weights

    Args:
        X_train: Training features
        y_train: Training labels
        method: Method to handle imbalance ('smote', 'balanced', or 'none')

    Returns:
        Tuple of (X_train, y_train, use_balanced_class_weight)
    """
    use_balanced = (method == "balanced")

    if method == "smote" and HAS_SMOTE:
        try:
            sm = SMOTE(random_state=42)
            X_train, y_train = sm.fit_resample(X_train, y_train)
        except Exception:
            pass

    return X_train, y_train, use_balanced


# ==================== Model Creation ====================

def create_model(model_type: str, params: dict, use_balanced: bool = False):
    """
    Create a classifier instance

    Args:
        model_type: Type of model ('rf', 'svm', 'lr', or 'knn')
        params: Dictionary of model hyperparameters
        use_balanced: Whether to use balanced class weights

    Returns:
        Classifier instance
    """
    if model_type == "rf":
        depth = int(params.get('rf_max_depth', 10))
        depth = depth if depth < 30 else None

        return RandomForestClassifier(
            n_estimators=int(params.get('rf_n_estimators', 100)),
            max_depth=depth,
            min_samples_split=int(params.get('rf_min_samples_split', 2)),
            criterion=params.get('rf_criterion', 'gini'),
            class_weight="balanced" if use_balanced else None,
            random_state=42,
            n_jobs=-1
        )

    elif model_type == "svm":
        return SVC(
            C=float(params.get('svm_c', 1.0)),
            kernel=params.get('svm_kernel', 'rbf'),
            gamma=params.get('svm_gamma', 'scale'),
            probability=params.get('svm_probability', True),
            class_weight="balanced" if use_balanced else None,
            random_state=42
        )

    elif model_type == "knn":
        return KNeighborsClassifier(
            n_neighbors=int(params.get('knn_n_neighbors', 5)),
            metric=params.get('knn_metric', 'euclidean')
        )

    else:  # lr
        solver = params.get('lr_solver', 'lbfgs')
        penalty = params.get('lr_penalty', 'l2')
        if penalty == 'none':
            penalty = None

        # liblinear doesn't support penalty=None
        if solver == 'liblinear' and penalty is None:
            penalty = 'l2'

        return LogisticRegression(
            C=float(params.get('lr_c', 1.0)),
            solver=solver,
            penalty=penalty,
            max_iter=int(params.get('lr_max_iter', 200)),
            class_weight="balanced" if use_balanced else None,
            random_state=42
        )


# ==================== Training Pipeline ====================

def train_model_pipeline(df: pd.DataFrame, target: str, model_type: str,
                        handle_missing: str = "fill",
                        scale_features: str = "yes",
                        test_size: float = 0.2,
                        handle_imbalance: str = "none",
                        model_params: dict = None) -> dict:
    """
    Complete training pipeline

    Args:
        df: Input DataFrame
        target: Target column name
        model_type: Type of model to train
        handle_missing: How to handle missing values ('fill' or 'drop')
        scale_features: Whether to scale features ('yes' or 'no')
        test_size: Proportion of data to use for testing
        handle_imbalance: How to handle class imbalance ('smote', 'balanced', or 'none')
        model_params: Dictionary of model hyperparameters

    Returns:
        Dictionary containing training results and pipeline components
    """
    if model_params is None:
        model_params = {}

    # Drop rows with missing target values
    df = df.dropna(subset=[target]).copy()

    # Separate features and target
    X = df.drop(columns=[target]).copy()
    y = df[target]

    # Encode target
    le_target = LabelEncoder()
    y_enc = le_target.fit_transform(y.astype(str))

    # Validate target has at least 2 classes
    unique_classes = np.unique(y_enc)
    if len(unique_classes) < 2:
        raise ValueError("Target must contain at least 2 classes")

    # Detect feature types
    numeric_cols, categorical_cols, feature_info = detect_feature_types(df, target)

    # Handle missing values
    X = handle_missing_values(X, numeric_cols, categorical_cols, handle_missing)

    # Re-align y with X after missing value handling
    if handle_missing == "drop":
        mask = X.notna().all(axis=1)
        X = X[mask]
        y_enc = y_enc[mask.values]

    # Encode categorical features
    X, encoders = encode_categorical_features(X, categorical_cols)

    # Split data
    stratify = y_enc if min(np.bincount(y_enc)) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=42, stratify=stratify
    )

    # Scale features
    scaler_params = None
    if scale_features == "yes" and numeric_cols:
        X_train, X_test, scaler_params = globals()['scale_features'](
        X_train,
        X_test,
        numeric_cols
    ) 

    # Handle class imbalance
    X_train, y_train, use_balanced = handle_class_imbalance(
        X_train, y_train, handle_imbalance
    )

    # Create and train model
    model = create_model(model_type, model_params, use_balanced)
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    classes = le_target.classes_.tolist()

    # Feature importance (only for Random Forest)
    feature_importance = None
    if model_type == "rf":
        feature_importance = dict(zip(
            X.columns,
            model.feature_importances_.tolist()
        ))

    # Create pipeline dictionary
    pipeline = {
        'model': model,
        'target_encoder': le_target,
        'feature_encoders': encoders,
        'scaler_params': scaler_params,
        'feature_info': feature_info,
        'target_column': target,
        'numeric_cols': numeric_cols,
        'categorical_cols': categorical_cols,
        'feature_columns': X.columns.tolist(),
        'model_type': model_type,
        'model_params': model_params,
        'preprocessing_params': {
            'handle_missing': handle_missing,
            'scale_features': scale_features,
            'test_size': test_size,
            'handle_imbalance': handle_imbalance
        }
    }

    # Save pipeline
    save_pipeline(pipeline)

    # Return results
    return {
        'success': True,
        'message': 'Model trained successfully',
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'confusion_matrix': cm.tolist(),
        'classes': classes,
        'feature_importance': feature_importance,
        'model_params': model_params,
        'pipeline': pipeline
    }


# ==================== Prediction Pipeline ====================

def predict(features: dict) -> dict:
    """
    Make predictions using the saved pipeline

    Args:
        features: Dictionary of feature values

    Returns:
        Dictionary containing prediction results
    """
    # Load pipeline
    pipeline = load_pipeline()

    # Extract pipeline components
    model = pipeline['model']
    le_target = pipeline['target_encoder']
    encoders = pipeline['feature_encoders']
    scaler_params = pipeline['scaler_params']
    feature_info = pipeline['feature_info']
    numeric_cols = pipeline['numeric_cols']
    categorical_cols = pipeline['categorical_cols']
    feature_columns = pipeline['feature_columns']

    # Prepare input data
    input_row = {}
    for col in feature_columns:
        val = features.get(col)

        if col in categorical_cols:
            # Encode categorical value
            le = encoders[col]['encoder']
            val_str = str(val) if val is not None else le.classes_[0]
            if val_str in le.classes_:
                input_row[col] = int(le.transform([val_str])[0])
            else:
                input_row[col] = 0
        else:
            # Numeric value
            input_row[col] = float(val) if val is not None else 0.0

    # Create DataFrame
    X_pred = pd.DataFrame([input_row], columns=feature_columns)

    # Apply scaling if needed
    if scaler_params is not None and numeric_cols:
        scaler = scaler_params['scaler']
        X_pred[numeric_cols] = scaler.transform(X_pred[numeric_cols])

    # Make prediction
    pred_enc = model.predict(X_pred)[0]
    pred_label = le_target.classes_[pred_enc]

    # Get probabilities
    probabilities = {}
    try:
        proba = model.predict_proba(X_pred)[0]
        for i, cls in enumerate(le_target.classes_):
            probabilities[str(cls)] = float(proba[i])
    except Exception:
        # If model doesn't support probabilities
        probabilities[str(pred_label)] = 1.0

    return {
        'success': True,
        'message': 'Prediction completed successfully',
        'predicted_class': str(pred_label),
        'probabilities': probabilities
    }


def get_feature_schema() -> dict:
    """
    Get the feature schema for dynamic form generation

    Returns:
        Dictionary containing feature schema
    """
    pipeline = load_pipeline()

    return {
        'features': pipeline['feature_info'],
        'target_column': pipeline['target_column'],
        'feature_columns': pipeline['feature_columns'],
        'classes': pipeline['target_encoder'].classes_.tolist()
    }
    
