
"""
FastAPI backend for ML Dashboard.
Provides REST API endpoints for model training, prediction, and dataset management.
"""
from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
import os
import pandas as pd
import io
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.model_pipeline import (
    train_model_pipeline,
    predict,
    get_feature_schema,
    load_dataset,
    parse_dataset,
    detect_feature_types
)
from core.utils import save_dataset
from core.schemas import (
    DatasetUploadResponse,
    TrainRequest,
    TrainResponse,
    FeaturesResponse,
    PredictRequest,
    PredictResponse
)

# Initialize FastAPI app
app = FastAPI(
    title="ML Dashboard API",
    description="REST API for ML model training and prediction",
    version="2.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== Health Check ====================

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "ML Dashboard API"}


# ==================== Dataset Upload ====================

@app.post("/upload-dataset", response_model=DatasetUploadResponse)
async def upload_dataset(file: UploadFile = File(...)):
    """
    Upload a CSV dataset file

    - **file**: CSV file to upload

    Returns dataset metadata including column information
    """
    try:
        # Read file content
        contents = await file.read()

        # Parse CSV
        df = pd.read_csv(io.BytesIO(contents))

        # Validate dataset
        if df.empty:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty"
            )

        if len(df.columns) < 2:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Dataset must have at least 2 columns"
            )

        # Save dataset
        save_dataset(df)

        # Parse dataset metadata
        metadata = parse_dataset(df)

        return DatasetUploadResponse(
            filename=file.filename,
            rows=metadata['rows'],
            columns=metadata['columns'],
            numeric_columns=metadata['numeric_columns'],
            categorical_columns=metadata['categorical_columns'],
            all_columns=metadata['all_columns'],
            null_count=metadata['null_count'],
            success=True,
            message="Dataset uploaded successfully"
        )

    except pd.errors.EmptyDataError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File is not a valid CSV or is empty"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing file: {str(e)}"
        )


# ==================== Model Training ====================

@app.post("/train-model", response_model=TrainResponse)
async def train_model(request: TrainRequest):
    """
    Train a machine learning model

    - **target**: Target column name
    - **model**: Model type (rf, svm, lr, or knn)
    - **handle_missing**: How to handle missing values (fill or drop)
    - **scale_features**: Apply StandardScaler (yes or no)
    - **test_size**: Test set size (0.1-0.4)
    - **handle_imbalance**: Handle class imbalance (smote, balanced, or none)
    - **model_params**: Model-specific hyperparameters

    Returns training metrics and model information
    """
    try:
        # Load dataset
        df = load_dataset()

        # Validate target column exists
        if request.target not in df.columns:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Target column '{request.target}' not found in dataset"
            )

        # Prepare model parameters
        model_params = {
            'rf_n_estimators': request.rf_n_estimators,
            'rf_max_depth': request.rf_max_depth,
            'rf_min_samples_split': request.rf_min_samples_split,
            'rf_criterion': request.rf_criterion,
            'svm_c': request.svm_c,
            'svm_kernel': request.svm_kernel,
            'svm_gamma': request.svm_gamma,
            'svm_probability': request.svm_probability,
            'lr_c': request.lr_c,
            'lr_solver': request.lr_solver,
            'lr_penalty': request.lr_penalty,
            'lr_max_iter': request.lr_max_iter,
            'knn_n_neighbors': request.knn_n_neighbors,
            'knn_metric': request.knn_metric
        }

        # Train model
        results = train_model_pipeline(
            df=df,
            target=request.target,
            model_type=request.model,
            handle_missing=request.handle_missing,
            scale_features=request.scale_features,
            test_size=request.test_size,
            handle_imbalance=request.handle_imbalance,
            model_params=model_params
        )

        return TrainResponse(
            success=results['success'],
            message=results['message'],
            accuracy=results['accuracy'],
            precision=results['precision'],
            recall=results['recall'],
            confusion_matrix=results['confusion_matrix'],
            classes=results['classes'],
            feature_importance=results['feature_importance'],
            model_params=results['model_params']
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No dataset found. Please upload a dataset first"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error training model: {str(e)}"
        )


# ==================== Feature Schema ====================

@app.get("/features", response_model=FeaturesResponse)
async def get_features():
    """
    Get feature schema for dynamic form generation

    Returns feature types, target column, and class information
    """
    try:
        schema = get_feature_schema()

        return FeaturesResponse(
            features=schema['features'],
            target_column=schema['target_column'],
            feature_columns=schema['feature_columns'],
            classes=schema['classes']
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No trained model found. Please train a model first"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error getting feature schema: {str(e)}"
        )


# ==================== Prediction ====================

@app.post("/predict", response_model=PredictResponse)
async def make_prediction(request: PredictRequest):
    """
    Make a prediction using the trained model

    - **features**: Dictionary of feature values

    Returns predicted class and probabilities
    """
    try:
        results = predict(request.features)

        return PredictResponse(
            success=results['success'],
            message=results['message'],
            predicted_class=results['predicted_class'],
            probabilities=results['probabilities']
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No trained model found. Please train a model first"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error making prediction: {str(e)}"
        )


# ==================== Run Server ====================

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)

