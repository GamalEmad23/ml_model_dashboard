
"""
Pydantic schemas for API requests and responses.
Defines clean API contracts for Flutter integration and other consumers.
"""
from typing import List, Dict, Optional, Any, Union
from pydantic import BaseModel, Field, validator


# ==================== Dataset Upload Schemas ====================

class DatasetUploadResponse(BaseModel):
    """Response after successful dataset upload"""
    filename: str
    rows: int
    columns: int
    numeric_columns: List[str]
    categorical_columns: List[str]
    all_columns: List[str]
    null_count: int
    success: bool = True
    message: str = "Dataset uploaded successfully"


class DatasetInfo(BaseModel):
    """Dataset metadata"""
    filename: str
    rows: int
    columns: int
    numeric_columns: List[str]
    categorical_columns: List[str]
    all_columns: List[str]


# ==================== Feature Schemas ====================

class NumericFeatureInfo(BaseModel):
    """Information about a numeric feature"""
    type: str = "numeric"
    min: float
    max: float
    mean: float


class CategoricalFeatureInfo(BaseModel):
    """Information about a categorical feature"""
    type: str = "categorical"
    values: List[str]


class FeatureInfo(BaseModel):
    """Feature metadata for dynamic form generation"""
    feature_name: str
    feature_type: str
    numeric_info: Optional[NumericFeatureInfo] = None
    categorical_info: Optional[CategoricalFeatureInfo] = None


class FeaturesResponse(BaseModel):
    """Response containing feature schema for frontend"""
    features: Dict[str, Union[NumericFeatureInfo, CategoricalFeatureInfo]]
    target_column: str
    feature_columns: List[str]
    classes: List[str]


# ==================== Training Schemas ====================

class TrainRequest(BaseModel):
    """Request to train a model"""
    target: str = Field(..., description="Target column name")
    model: str = Field(..., description="Model type: rf, svm, lr, or knn")
    handle_missing: str = Field("fill", description="How to handle missing values: fill or drop")
    scale_features: str = Field("yes", description="Apply StandardScaler: yes or no")
    test_size: float = Field(0.2, ge=0.1, le=0.4, description="Test set size (0.1-0.4)")
    handle_imbalance: str = Field("none", description="Handle class imbalance: smote, balanced, or none")

    # Random Forest parameters
    rf_n_estimators: Optional[int] = Field(100, ge=10, le=500, description="Number of trees in RF")
    rf_max_depth: Optional[int] = Field(10, ge=1, le=30, description="Max depth of RF trees")
    rf_min_samples_split: Optional[int] = Field(2, ge=2, le=20, description="Min samples to split RF node")
    rf_criterion: Optional[str] = Field("gini", description="RF split criterion: gini or entropy")

    # SVM parameters
    svm_c: Optional[float] = Field(1.0, ge=0.01, le=10, description="SVM regularization parameter")
    svm_kernel: Optional[str] = Field("rbf", description="SVM kernel: rbf or linear")
    svm_gamma: Optional[str] = Field("scale", description="SVM gamma: scale or auto")
    svm_probability: Optional[bool] = Field(True, description="Enable probability estimates for SVM")

    # Logistic Regression parameters
    lr_c: Optional[float] = Field(1.0, ge=0.001, le=10, description="LR regularization parameter")
    lr_solver: Optional[str] = Field("lbfgs", description="LR solver: lbfgs or liblinear")
    lr_penalty: Optional[str] = Field("l2", description="LR penalty: l2 or none")
    lr_max_iter: Optional[int] = Field(200, ge=100, le=2000, description="LR max iterations")

    # KNN parameters
    knn_n_neighbors: Optional[int] = Field(5, ge=1, le=20, description="Number of neighbors for KNN")
    knn_metric: Optional[str] = Field("euclidean", description="KNN distance metric")

    @validator('model')
    def validate_model(cls, v):
        if v not in ['rf', 'svm', 'lr', 'knn']:
            raise ValueError('model must be one of: rf, svm, lr, knn')
        return v

    @validator('handle_missing')
    def validate_handle_missing(cls, v):
        if v not in ['fill', 'drop']:
            raise ValueError('handle_missing must be either fill or drop')
        return v

    @validator('scale_features')
    def validate_scale_features(cls, v):
        if v not in ['yes', 'no']:
            raise ValueError('scale_features must be either yes or no')
        return v

    @validator('handle_imbalance')
    def validate_handle_imbalance(cls, v):
        if v not in ['smote', 'balanced', 'none']:
            raise ValueError('handle_imbalance must be one of: smote, balanced, none')
        return v


class TrainResponse(BaseModel):
    """Response after model training"""
    success: bool
    message: str
    accuracy: float
    precision: float
    recall: float
    confusion_matrix: List[List[int]]
    classes: List[str]
    feature_importance: Optional[Dict[str, float]] = None
    model_params: Dict[str, Any]


# ==================== Prediction Schemas ====================

class PredictRequest(BaseModel):
    """Request for prediction"""
    features: Dict[str, Union[float, int, str]] = Field(..., description="Feature values for prediction")


class PredictResponse(BaseModel):
    """Response from prediction endpoint"""
    success: bool
    message: str
    predicted_class: str
    probabilities: Dict[str, float]
