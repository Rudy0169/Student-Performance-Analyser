from fastapi import FastAPI, APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import uuid
from datetime import datetime, timezone
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.impute import SimpleImputer
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import io
import base64
import joblib
import json
from io import StringIO


ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")


# Define Models
class Dataset(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    columns: List[str]
    shape: Dict[str, int]  # {rows: int, columns: int}
    target_column: Optional[str] = None
    feature_columns: List[str] = []
    uploaded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    preprocessing_info: Dict[str, Any] = {}

class ModelResult(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    dataset_id: str
    model_name: str
    r2_score: float
    mae: float
    rmse: float
    feature_importance: Dict[str, float] = {}
    hyperparameters: Dict[str, Any] = {}
    training_time: float
    trained_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    is_best_model: bool = False

class PredictionRequest(BaseModel):
    dataset_id: str
    features: Dict[str, Any]

class PredictionResult(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    dataset_id: str
    predicted_grade: float
    confidence_interval: Optional[Dict[str, float]] = None
    feature_values: Dict[str, Any]
    model_used: str
    predicted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# Helper Functions
def prepare_for_mongo(data):
    """Convert datetime objects to ISO strings for MongoDB storage"""
    if isinstance(data, dict):
        result = {}
        for key, value in data.items():
            if isinstance(value, datetime):
                result[key] = value.isoformat()
            elif isinstance(value, dict):
                result[key] = prepare_for_mongo(value)
            elif isinstance(value, list):
                result[key] = [prepare_for_mongo(item) if isinstance(item, dict) else item for item in value]
            else:
                result[key] = value
        return result
    return data

def parse_from_mongo(item):
    """Parse datetime strings back from MongoDB"""
    if isinstance(item, dict):
        result = {}
        for key, value in item.items():
            if key == '_id':
                # Skip MongoDB ObjectId
                continue
            elif key.endswith('_at') and isinstance(value, str):
                try:
                    result[key] = datetime.fromisoformat(value)
                except:
                    result[key] = value
            elif isinstance(value, dict):
                result[key] = parse_from_mongo(value)
            elif isinstance(value, list):
                result[key] = [parse_from_mongo(i) if isinstance(i, dict) else i for i in value]
            else:
                result[key] = value
        return result
    return item

def detect_student_performance_features(df):
    """Automatically detect and categorize student performance features"""
    feature_info = {
        'target_candidates': [],
        'numeric_features': [],
        'categorical_features': [],
        'academic_features': [],
        'behavioral_features': [],
        'demographic_features': []
    }
    
    # Common target column names
    target_keywords = ['grade', 'final_grade', 'score', 'performance', 'result', 'gpa', 'mark']
    
    for col in df.columns:
        col_lower = col.lower()
        
        # Check if it's a potential target variable
        if any(keyword in col_lower for keyword in target_keywords):
            feature_info['target_candidates'].append(col)
        
        # Categorize by data type
        if df[col].dtype in ['int64', 'float64']:
            feature_info['numeric_features'].append(col)
        else:
            feature_info['categorical_features'].append(col)
        
        # Categorize by domain
        if any(keyword in col_lower for keyword in ['grade', 'score', 'test', 'exam', 'assignment', 'quiz', 'gpa']):
            feature_info['academic_features'].append(col)
        elif any(keyword in col_lower for keyword in ['attendance', 'participation', 'study', 'homework', 'library']):
            feature_info['behavioral_features'].append(col)
        elif any(keyword in col_lower for keyword in ['age', 'gender', 'parent', 'family', 'income', 'education']):
            feature_info['demographic_features'].append(col)
    
    return feature_info

def preprocess_data(df, target_column):
    """Comprehensive preprocessing pipeline for student performance data"""
    preprocessing_info = {}
    
    # Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Handle missing values
    numeric_columns = X.select_dtypes(include=[np.number]).columns
    categorical_columns = X.select_dtypes(include=['object']).columns
    
    # Impute missing values
    if len(numeric_columns) > 0:
        numeric_imputer = SimpleImputer(strategy='median')
        X[numeric_columns] = numeric_imputer.fit_transform(X[numeric_columns])
        preprocessing_info['numeric_imputation'] = 'median'
    
    if len(categorical_columns) > 0:
        categorical_imputer = SimpleImputer(strategy='most_frequent')
        X[categorical_columns] = categorical_imputer.fit_transform(X[categorical_columns])
        preprocessing_info['categorical_imputation'] = 'most_frequent'
    
    # Encode categorical variables
    encoders = {}
    if len(categorical_columns) > 0:
        for col in categorical_columns:
            if X[col].nunique() <= 5:  # One-hot encode for low cardinality
                encoder = OneHotEncoder(sparse_output=False, drop='first')
                encoded_cols = encoder.fit_transform(X[[col]])
                feature_names = [f"{col}_{cat}" for cat in encoder.categories_[0][1:]]
                encoded_df = pd.DataFrame(encoded_cols, columns=feature_names, index=X.index)
                X = pd.concat([X.drop(columns=[col]), encoded_df], axis=1)
                encoders[col] = {'type': 'onehot', 'encoder': encoder}
                preprocessing_info[f'{col}_encoding'] = 'one_hot'
            else:  # Label encode for high cardinality
                encoder = LabelEncoder()
                X[col] = encoder.fit_transform(X[col].astype(str))
                encoders[col] = {'type': 'label', 'encoder': encoder}
                preprocessing_info[f'{col}_encoding'] = 'label'
    
    # Scale numerical features
    scaler = StandardScaler()
    if len(numeric_columns) > 0:
        X[numeric_columns] = scaler.fit_transform(X[numeric_columns])
        preprocessing_info['scaling'] = 'standard'
    
    return X, y, {'encoders': encoders, 'scaler': scaler, 'info': preprocessing_info}

def train_models(X, y):
    """Train multiple ML models and return results"""
    results = []
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define models with hyperparameters
    models = {
        'Linear Regression': {
            'model': LinearRegression(),
            'params': {}
        },
        'Random Forest': {
            'model': RandomForestRegressor(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7, None],
                'min_samples_split': [2, 5, 10]
            }
        },
        'XGBoost': {
            'model': xgb.XGBRegressor(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.2]
            }
        }
    }
    
    for name, model_config in models.items():
        start_time = datetime.now()
        
        if model_config['params']:
            # Hyperparameter tuning with reduced param space for speed
            if name == 'Random Forest':
                param_grid = {
                    'n_estimators': [100],
                    'max_depth': [5, None],
                    'min_samples_split': [2, 5]
                }
            elif name == 'XGBoost':
                param_grid = {
                    'n_estimators': [100],
                    'max_depth': [5],
                    'learning_rate': [0.1]
                }
            
            grid_search = GridSearchCV(
                model_config['model'], 
                param_grid, 
                cv=3, 
                scoring='r2',
                n_jobs=-1
            )
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
        else:
            best_model = model_config['model']
            best_model.fit(X_train, y_train)
            best_params = {}
        
        # Make predictions
        y_pred = best_model.predict(X_test)
        
        # Calculate metrics
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        # Feature importance
        feature_importance = {}
        if hasattr(best_model, 'feature_importances_'):
            importance_scores = best_model.feature_importances_
            for i, col in enumerate(X.columns):
                feature_importance[col] = float(importance_scores[i])
        elif hasattr(best_model, 'coef_'):
            coef_scores = np.abs(best_model.coef_)
            for i, col in enumerate(X.columns):
                feature_importance[col] = float(coef_scores[i])
        
        training_time = (datetime.now() - start_time).total_seconds()
        
        results.append({
            'model_name': name,
            'model_object': best_model,
            'r2_score': r2,
            'mae': mae,
            'rmse': rmse,
            'feature_importance': feature_importance,
            'hyperparameters': best_params,
            'training_time': training_time
        })
    
    return results

def create_visualization_base64(plot_func, *args, **kwargs):
    """Create a base64 encoded plot"""
    plt.figure(figsize=(10, 6))
    plot_func(*args, **kwargs)
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    plot_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    return plot_base64


# API Routes
@api_router.post("/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)):
    """Upload and process a CSV dataset"""
    try:
        # Read CSV file
        content = await file.read()
        df = pd.read_csv(StringIO(content.decode('utf-8')))
        
        # Basic validation
        if df.empty:
            raise HTTPException(status_code=400, detail="Empty dataset")
        
        # Detect features
        feature_info = detect_student_performance_features(df)
        
        # Create dataset record
        dataset = Dataset(
            name=file.filename,
            columns=df.columns.tolist(),
            shape={"rows": len(df), "columns": len(df.columns)},
            target_column=feature_info['target_candidates'][0] if feature_info['target_candidates'] else None,
            feature_columns=feature_info['numeric_features'] + feature_info['categorical_features'],
            preprocessing_info=feature_info
        )
        
        # Store dataset in MongoDB
        dataset_dict = prepare_for_mongo(dataset.dict())
        await db.datasets.insert_one(dataset_dict)
        
        # Store the actual data (in production, you might want to use GridFS for large files)
        data_dict = df.to_dict('records')
        await db.dataset_data.insert_one({
            "dataset_id": dataset.id,
            "data": data_dict
        })
        
        return JSONResponse({
            "success": True,
            "dataset": prepare_for_mongo(dataset.dict()),
            "feature_analysis": feature_info,
            "sample_data": df.head().to_dict('records')
        })
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing dataset: {str(e)}")

@api_router.get("/datasets")
async def get_datasets():
    """Get all uploaded datasets"""
    datasets = await db.datasets.find().to_list(100)
    return [parse_from_mongo(dataset) for dataset in datasets]

@api_router.post("/train-models/{dataset_id}")
async def train_models_endpoint(dataset_id: str, target_column: str):
    """Train ML models on the dataset"""
    try:
        # Get dataset
        dataset = await db.datasets.find_one({"id": dataset_id})
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        # Get data
        data_doc = await db.dataset_data.find_one({"dataset_id": dataset_id})
        if not data_doc:
            raise HTTPException(status_code=404, detail="Dataset data not found")
        
        df = pd.DataFrame(data_doc['data'])
        
        # Validate target column
        if target_column not in df.columns:
            raise HTTPException(status_code=400, detail="Target column not found in dataset")
        
        # Preprocess data
        X, y, preprocessing_objects = preprocess_data(df, target_column)
        
        # Train models
        model_results = train_models(X, y)
        
        # Find best model
        best_model_result = max(model_results, key=lambda x: x['r2_score'])
        
        # Store results in MongoDB
        stored_results = []
        for result in model_results:
            model_result = ModelResult(
                dataset_id=dataset_id,
                model_name=result['model_name'],
                r2_score=result['r2_score'],
                mae=result['mae'],
                rmse=result['rmse'],
                feature_importance=result['feature_importance'],
                hyperparameters=result['hyperparameters'],
                training_time=result['training_time'],
                is_best_model=(result['model_name'] == best_model_result['model_name'])
            )
            
            model_dict = prepare_for_mongo(model_result.dict())
            await db.model_results.insert_one(model_dict)
            stored_results.append(prepare_for_mongo(model_result.dict()))
            
            # Save model object
            model_path = f"/app/models/{dataset_id}_{result['model_name'].replace(' ', '_')}.joblib"
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            joblib.dump(result['model_object'], model_path)
        
        # Save preprocessing objects
        preprocessing_path = f"/app/models/{dataset_id}_preprocessing.joblib"
        joblib.dump(preprocessing_objects, preprocessing_path)
        
        # Update dataset with target column
        await db.datasets.update_one(
            {"id": dataset_id},
            {"$set": {"target_column": target_column}}
        )
        
        return JSONResponse({
            "success": True,
            "models_trained": len(stored_results),
            "best_model": best_model_result['model_name'],
            "best_r2_score": best_model_result['r2_score'],
            "results": stored_results
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error training models: {str(e)}")

@api_router.get("/model-results/{dataset_id}")
async def get_model_results(dataset_id: str):
    """Get model training results for a dataset"""
    results = await db.model_results.find({"dataset_id": dataset_id}).to_list(100)
    return [parse_from_mongo(result) for result in results]

@api_router.post("/predict/{dataset_id}")
async def predict_grade(dataset_id: str, prediction_request: PredictionRequest):
    """Make a grade prediction using the best model"""
    try:
        # Get best model result
        best_model_doc = await db.model_results.find_one({
            "dataset_id": dataset_id,
            "is_best_model": True
        })
        
        if not best_model_doc:
            raise HTTPException(status_code=404, detail="No trained model found for this dataset")
        
        # Load model and preprocessing objects
        model_path = f"/app/models/{dataset_id}_{best_model_doc['model_name'].replace(' ', '_')}.joblib"
        preprocessing_path = f"/app/models/{dataset_id}_preprocessing.joblib"
        
        if not os.path.exists(model_path) or not os.path.exists(preprocessing_path):
            raise HTTPException(status_code=404, detail="Model files not found. Please retrain the model.")
        
        model = joblib.load(model_path)
        preprocessing_objects = joblib.load(preprocessing_path)
        
        # Get original dataset structure
        dataset = await db.datasets.find_one({"id": dataset_id})
        data_doc = await db.dataset_data.find_one({"dataset_id": dataset_id})
        original_df = pd.DataFrame(data_doc['data'])
        
        # Create a dataframe with the input features
        input_df = pd.DataFrame([prediction_request.features])
        
        # Fill missing columns with median/mode from original data
        for col in original_df.columns:
            if col != dataset['target_column'] and col not in input_df.columns:
                if original_df[col].dtype in ['int64', 'float64']:
                    input_df[col] = original_df[col].median()
                else:
                    input_df[col] = original_df[col].mode()[0] if not original_df[col].mode().empty else 'Unknown'
        
        # Apply same preprocessing
        # First, ensure input_df has all the same columns as original_df (except target)
        original_features = [col for col in original_df.columns if col != dataset['target_column']]
        for col in original_features:
            if col not in input_df.columns:
                if original_df[col].dtype in ['int64', 'float64']:
                    input_df[col] = original_df[col].median()
                else:
                    input_df[col] = original_df[col].mode()[0] if not original_df[col].mode().empty else 'Unknown'
        
        # Reorder columns to match original
        input_df = input_df[original_features]
        
        # Create a temporary dataframe for preprocessing
        temp_df = pd.concat([original_df, input_df.assign(**{dataset['target_column']: 0})], ignore_index=True)
        X, _, _ = preprocess_data(temp_df, dataset['target_column'])
        
        # Get the last row (our input)
        X_input = X.iloc[[-1]]
        
        # Make prediction
        prediction = model.predict(X_input)[0]
        
        # Store prediction result
        prediction_result = PredictionResult(
            dataset_id=dataset_id,
            predicted_grade=float(prediction),
            feature_values=prediction_request.features,
            model_used=best_model_doc['model_name']
        )
        
        prediction_dict = prepare_for_mongo(prediction_result.dict())
        await db.predictions.insert_one(prediction_dict)
        
        return JSONResponse({
            "success": True,
            "predicted_grade": float(prediction),
            "model_used": best_model_doc['model_name'],
            "model_accuracy": best_model_doc['r2_score'],
            "prediction_id": prediction_result.id
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error making prediction: {str(e)}")

@api_router.get("/feature-importance/{dataset_id}")
async def get_feature_importance(dataset_id: str):
    """Get feature importance visualization data"""
    try:
        best_model_doc = await db.model_results.find_one({
            "dataset_id": dataset_id,
            "is_best_model": True
        })
        
        if not best_model_doc:
            raise HTTPException(status_code=404, detail="No trained model found")
        
        feature_importance = best_model_doc.get('feature_importance', {})
        
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        
        return JSONResponse({
            "success": True,
            "feature_importance": dict(sorted_features),
            "model_name": best_model_doc['model_name']
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting feature importance: {str(e)}")

@api_router.get("/predictions/{dataset_id}")
async def get_predictions(dataset_id: str):
    """Get all predictions for a dataset"""
    predictions = await db.predictions.find({"dataset_id": dataset_id}).to_list(100)
    return [parse_from_mongo(prediction) for prediction in predictions]

@api_router.get("/download/model/{dataset_id}")
async def download_best_model(dataset_id: str):
    """Download the best trained model for a dataset"""
    try:
        # Get best model result
        best_model_doc = await db.model_results.find_one({
            "dataset_id": dataset_id,
            "is_best_model": True
        })
        
        if not best_model_doc:
            raise HTTPException(status_code=404, detail="No trained model found for this dataset")
        
        model_path = f"/app/models/{dataset_id}_{best_model_doc['model_name'].replace(' ', '_')}.joblib"
        
        if not os.path.exists(model_path):
            raise HTTPException(status_code=404, detail="Model file not found")
        
        filename = f"best_model_{best_model_doc['model_name'].replace(' ', '_')}.joblib"
        
        return FileResponse(
            path=model_path,
            filename=filename,
            media_type='application/octet-stream'
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error downloading model: {str(e)}")

@api_router.get("/download/predictions/{dataset_id}")
async def download_predictions_csv(dataset_id: str):
    """Download predictions as CSV file"""
    try:
        predictions = await db.predictions.find({"dataset_id": dataset_id}).to_list(1000)
        
        if not predictions:
            raise HTTPException(status_code=404, detail="No predictions found for this dataset")
        
        # Convert to DataFrame
        predictions_data = []
        for pred in predictions:
            pred_data = {
                'prediction_id': pred['id'],
                'predicted_grade': pred['predicted_grade'],
                'model_used': pred['model_used'],
                'predicted_at': pred['predicted_at']
            }
            # Add feature values
            for key, value in pred['feature_values'].items():
                pred_data[f'feature_{key}'] = value
            predictions_data.append(pred_data)
        
        df = pd.DataFrame(predictions_data)
        
        # Create CSV content
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        csv_content = csv_buffer.getvalue()
        
        return StreamingResponse(
            io.BytesIO(csv_content.encode()),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=predictions.csv"}
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error downloading predictions: {str(e)}")

@api_router.get("/download/model-report/{dataset_id}")
async def download_model_report(dataset_id: str):
    """Download comprehensive model evaluation report"""
    try:
        # Get dataset info
        dataset = await db.datasets.find_one({"id": dataset_id})
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        # Get model results
        model_results = await db.model_results.find({"dataset_id": dataset_id}).to_list(100)
        if not model_results:
            raise HTTPException(status_code=404, detail="No model results found")
        
        # Get feature importance
        best_model = next((m for m in model_results if m.get('is_best_model')), None)
        
        # Create comprehensive report
        report_content = f"""STUDENT PERFORMANCE PREDICTION - MODEL EVALUATION REPORT
Generated on: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}

DATASET INFORMATION:
- Dataset Name: {dataset['name']}
- Total Rows: {dataset['shape']['rows']}
- Total Columns: {dataset['shape']['columns']}
- Target Column: {dataset.get('target_column', 'N/A')}

MODEL PERFORMANCE COMPARISON:
{'='*60}
{'Model Name':<20} {'R2 Score':<12} {'MAE':<12} {'RMSE':<12} {'Training Time (s)':<15}
{'='*60}
"""
        
        for result in sorted(model_results, key=lambda x: x['r2_score'], reverse=True):
            best_marker = " ⭐ BEST" if result.get('is_best_model') else ""
            report_content += f"{result['model_name']:<20} {result['r2_score']:<12.4f} {result['mae']:<12.4f} {result['rmse']:<12.4f} {result['training_time']:<15.2f}{best_marker}\n"
        
        if best_model and best_model.get('feature_importance'):
            report_content += f"\nFEATURE IMPORTANCE (Best Model: {best_model['model_name']}):\n"
            report_content += "="*50 + "\n"
            
            sorted_features = sorted(best_model['feature_importance'].items(), key=lambda x: x[1], reverse=True)
            for feature, importance in sorted_features[:10]:  # Top 10 features
                report_content += f"{feature:<30} {importance:<10.4f}\n"
        
        report_content += f"\nMODEL HYPERPARAMETERS:\n"
        report_content += "="*50 + "\n"
        for result in model_results:
            if result.get('hyperparameters'):
                report_content += f"\n{result['model_name']}:\n"
                for param, value in result['hyperparameters'].items():
                    report_content += f"  {param}: {value}\n"
        
        report_content += f"\nPERFORMANCE ANALYSIS:\n"
        report_content += "="*50 + "\n"
        if best_model:
            r2_score = best_model['r2_score']
            if r2_score >= 0.85:
                performance_level = "EXCELLENT"
            elif r2_score >= 0.70:
                performance_level = "GOOD"
            else:
                performance_level = "NEEDS IMPROVEMENT"
            
            report_content += f"Best Model Performance: {performance_level} (R2 = {r2_score:.4f})\n"
            report_content += f"Mean Absolute Error: {best_model['mae']:.4f}\n"
            report_content += f"Root Mean Square Error: {best_model['rmse']:.4f}\n"
        
        return StreamingResponse(
            io.BytesIO(report_content.encode()),
            media_type="text/plain",
            headers={"Content-Disposition": "attachment; filename=model_evaluation_report.txt"}
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating report: {str(e)}")

@api_router.get("/download/dataset/{dataset_id}")
async def download_original_dataset(dataset_id: str):
    """Download the original uploaded dataset"""
    try:
        # Get dataset info
        dataset = await db.datasets.find_one({"id": dataset_id})
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        # Get original data
        data_doc = await db.dataset_data.find_one({"dataset_id": dataset_id})
        if not data_doc:
            raise HTTPException(status_code=404, detail="Dataset data not found")
        
        # Convert to DataFrame and CSV
        df = pd.DataFrame(data_doc['data'])
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        csv_content = csv_buffer.getvalue()
        
        filename = f"{dataset['name'].replace('.csv', '')}_original.csv"
        
        return StreamingResponse(
            io.BytesIO(csv_content.encode()),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error downloading dataset: {str(e)}")

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create models directory
os.makedirs("/app/models", exist_ok=True)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()