"""
Laptop Price Predictor - Prediction Module

This module loads the trained model pipeline and provides a function
to predict laptop prices based on user input features.
"""

import pickle
import numpy as np
import pandas as pd
import re
import os

def load_pipeline(model_path='model.pkl'):
    """
    Load the saved model pipeline.
    
    Args:
        model_path: Path to the saved model.pkl file
    
    Returns:
        Dictionary containing model, encoders, and feature columns
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file '{model_path}' not found. "
            "Please run train.py first to train and save the model."
        )
    
    with open(model_path, 'rb') as f:
        pipeline = pickle.load(f)
    
    return pipeline

def extract_resolution_pixels(resolution_str):
    """
    Extract width and height in pixels from resolution string.
    
    Examples:
        "1920x1080" -> (1920, 1080)
        "1366x768" -> (1366, 768)
    """
    if pd.isna(resolution_str) or resolution_str == '':
        return None, None
    
    # Extract numbers from resolution string
    numbers = re.findall(r'\d+', str(resolution_str))
    if len(numbers) >= 2:
        return int(numbers[0]), int(numbers[1])
    return None, None

def calculate_ppi(width, height, screen_size):
    """
    Calculate Pixels Per Inch (PPI) from screen resolution and size.
    
    Formula: PPI = sqrt(width^2 + height^2) / screen_size
    
    Args:
        width: Screen width in pixels
        height: Screen height in pixels
        screen_size: Screen diagonal size in inches
    
    Returns:
        PPI value (float)
    """
    if width is None or height is None or screen_size is None or screen_size == 0:
        return None
    
    # Calculate diagonal pixels
    diagonal_pixels = np.sqrt(width**2 + height**2)
    # Calculate PPI
    ppi = diagonal_pixels / screen_size
    return ppi

def predict_price(features_dict, model_path='model.pkl'):
    """
    Predict laptop price from user input features.
    
    Args:
        features_dict: Dictionary containing laptop specifications:
            - company: str (e.g., "Dell", "HP", "Lenovo")
            - type: str (e.g., "Gaming", "Notebook", "Ultrabook")
            - ram: int (RAM in GB, e.g., 8, 16, 32)
            - weight: float (weight in kg, e.g., 1.5, 2.0)
            - touchscreen: str or int ("yes"/"no" or 1/0)
            - ips: str or int ("yes"/"no" or 1/0)
            - screen_size: float (screen size in inches, e.g., 15.6, 13.3)
            - resolution: str (e.g., "1920x1080", "1366x768")
            - cpu: str (e.g., "Intel Core i5", "AMD Ryzen 7")
            - hdd: int (HDD storage in GB, e.g., 0, 500, 1000)
            - ssd: int (SSD storage in GB, e.g., 0, 256, 512)
            - gpu: str (e.g., "Intel", "Nvidia", "AMD")
            - os: str (e.g., "Windows", "Mac", "Linux")
        model_path: Path to the saved model.pkl file
    
    Returns:
        Predicted price in rupees (float)
    """
    # Load the pipeline
    pipeline = load_pipeline(model_path)
    model = pipeline['model']
    encoders = pipeline['encoders']
    feature_cols = pipeline['feature_cols']
    
    # Extract resolution pixels
    width, height = extract_resolution_pixels(features_dict.get('resolution', ''))
    
    # Calculate PPI
    screen_size = features_dict.get('screen_size')
    ppi = calculate_ppi(width, height, screen_size)
    
    # If PPI calculation failed, use a default value (you might want to use median from training)
    if ppi is None:
        ppi = 141.0  # Common default PPI for laptops
    
    # Prepare numeric features
    numeric_features = {
        'ram': float(features_dict.get('ram', 8)),
        'weight': float(features_dict.get('weight', 2.0)),
        'touchscreen': 1 if str(features_dict.get('touchscreen', 'no')).lower() in ['yes', '1', 'true'] else 0,
        'ips': 1 if str(features_dict.get('ips', 'no')).lower() in ['yes', '1', 'true'] else 0,
        'screen_size': float(features_dict.get('screen_size', 15.6)),
        'ppi': ppi,
        'hdd': int(features_dict.get('hdd', 0)),
        'ssd': int(features_dict.get('ssd', 0))
    }
    
    # Encode categorical features
    encoded_features = {}
    for col in ['company', 'type', 'cpu', 'gpu', 'os']:
        encoder_key = col
        if encoder_key in encoders:
            value = str(features_dict.get(col, 'Unknown'))
            encoder = encoders[encoder_key]
            
            # Handle unknown categories (not seen during training)
            if value in encoder.classes_:
                encoded_features[col + '_encoded'] = encoder.transform([value])[0]
            else:
                # Use the most common class (index 0) as default for unknown
                print(f"Warning: '{value}' not seen during training for {col}, using default encoding")
                encoded_features[col + '_encoded'] = 0
    
    # Combine all features
    all_features = {**numeric_features, **encoded_features}
    
    # Create feature array in the correct order
    feature_array = []
    for col in feature_cols:
        if col in all_features:
            feature_array.append(all_features[col])
        else:
            # If feature is missing, use 0 as default
            print(f"Warning: Feature '{col}' not found, using 0")
            feature_array.append(0)
    
    # Convert to numpy array and reshape for prediction
    X = np.array(feature_array).reshape(1, -1)
    
    # Make prediction (model predicts log price)
    log_price = model.predict(X)[0]
    
    # Convert back from log space to actual price
    price = np.expm1(log_price)  # expm1 = exp(x) - 1, inverse of log1p
    
    return float(price)

