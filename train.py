"""
Laptop Price Predictor - Training Script

This script:
1. Loads the laptop dataset from CSV
2. Performs data cleaning and feature engineering
3. Computes screen PPI (Pixels Per Inch) from resolution and screen size
4. Encodes categorical features
5. Trains a RandomForest regression model
6. Evaluates the model performance
7. Saves the complete pipeline as model.pkl

Run this script first to train the model before using the Streamlit app.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import re
import os

# Set random seed for reproducibility
np.random.seed(42)

def extract_resolution_pixels(resolution_str):
    """
    Extract width and height in pixels from resolution string.
    
    Examples:
        "1920x1080" -> (1920, 1080)
        "1366x768" -> (1366, 768)
    """
    if pd.isna(resolution_str):
        return None, None
    
    # Extract numbers from resolution string (e.g., "1920x1080" or "1920 x 1080")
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
    if pd.isna(width) or pd.isna(height) or pd.isna(screen_size) or screen_size == 0:
        return None
    
    # Calculate diagonal pixels
    diagonal_pixels = np.sqrt(width**2 + height**2)
    # Calculate PPI
    ppi = diagonal_pixels / screen_size
    return ppi

def load_and_clean_data(csv_path='laptop_data.csv'):
    """
    Load the laptop dataset and perform basic cleaning.
    
    Args:
        csv_path: Path to the CSV file
    
    Returns:
        Cleaned pandas DataFrame
    """
    print(f"Loading data from {csv_path}...")
    
    # Check if file exists
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset file '{csv_path}' not found. Please ensure the file exists.")
    
    # Load the dataset
    df = pd.read_csv(csv_path)
    
    print(f"Loaded {len(df)} rows and {len(df.columns)} columns")
    print(f"Columns: {list(df.columns)}")
    
    # Display basic info
    print("\nDataset Info:")
    print(df.info())
    print("\nFirst few rows:")
    print(df.head())
    
    # Remove rows with missing price (target variable)
    initial_rows = len(df)
    df = df.dropna(subset=['price'])
    print(f"\nRemoved {initial_rows - len(df)} rows with missing price")
    
    # Remove rows with negative or zero prices
    df = df[df['price'] > 0]
    print(f"Removed rows with invalid prices. Remaining: {len(df)} rows")
    
    return df

def parse_ram(ram_str):
    """
    Parse RAM string to extract numeric value in GB.
    
    Examples:
        "8GB" -> 8
        "16GB" -> 16
        "32 GB" -> 32
    """
    if pd.isna(ram_str):
        return None
    # Extract first number from string
    numbers = re.findall(r'\d+', str(ram_str))
    if numbers:
        return int(numbers[0])
    return None

def parse_storage(rom_str, rom_type_str):
    """
    Parse ROM and ROM_type to extract HDD and SSD values in GB.
    
    Args:
        rom_str: Storage string like "512GB", "1TB"
        rom_type_str: Type like "SSD", "HDD"
    
    Returns:
        (hdd_gb, ssd_gb) tuple
    """
    hdd = 0
    ssd = 0
    
    if pd.isna(rom_str) or pd.isna(rom_type_str):
        return hdd, ssd
    
    rom_str = str(rom_str).upper()
    rom_type_str = str(rom_type_str).upper()
    
    # Extract storage size
    if 'TB' in rom_str:
        # Convert TB to GB
        numbers = re.findall(r'\d+', rom_str)
        if numbers:
            size_gb = int(numbers[0]) * 1024
        else:
            return hdd, ssd
    else:
        # Already in GB
        numbers = re.findall(r'\d+', rom_str)
        if numbers:
            size_gb = int(numbers[0])
        else:
            return hdd, ssd
    
    # Assign to HDD or SSD based on type
    if 'SSD' in rom_type_str:
        ssd = size_gb
    elif 'HDD' in rom_type_str:
        hdd = size_gb
    else:
        # Default to SSD if type is unclear
        ssd = size_gb
    
    return hdd, ssd

def extract_gpu_brand(gpu_str):
    """
    Extract GPU brand from GPU description string.
    
    Examples:
        "4GB AMD Radeon RX 6500M" -> "AMD"
        "Intel UHD Graphics" -> "Intel"
        "NVIDIA GeForce RTX 4050" -> "Nvidia"
        "Apple M1 Integrated Graphics" -> "Apple"
    """
    if pd.isna(gpu_str):
        return "Intel"  # Default
    
    gpu_str = str(gpu_str).upper()
    
    # Check for GPU brands (order matters - check NVIDIA before Intel)
    if 'NVIDIA' in gpu_str or 'GEFORCE' in gpu_str:
        return "Nvidia"
    elif 'AMD' in gpu_str or 'RADEON' in gpu_str:
        return "AMD"
    elif 'APPLE' in gpu_str:
        return "Apple"
    elif 'INTEL' in gpu_str:
        return "Intel"
    else:
        return "Intel"  # Default

def extract_cpu_brand(cpu_str):
    """
    Extract CPU brand from processor description string.
    
    Examples:
        "5th Gen AMD Ryzen 5 5600H" -> "AMD Ryzen 5"
        "12th Gen Intel Core i3 1215U" -> "Intel Core i3"
        "Apple M1" -> "Apple M1"
    """
    if pd.isna(cpu_str):
        return "Intel Core i5"  # Default
    
    cpu_str = str(cpu_str)
    
    # Extract brand and model
    if 'APPLE' in cpu_str.upper() or 'M1' in cpu_str.upper() or 'M2' in cpu_str.upper():
        if 'M1' in cpu_str.upper():
            return "Apple M1"
        elif 'M2' in cpu_str.upper():
            return "Apple M2"
        else:
            return "Apple M1"
    elif 'AMD' in cpu_str.upper() or 'RYZEN' in cpu_str.upper():
        # Extract Ryzen model if available
        if 'RYZEN 9' in cpu_str.upper():
            return "AMD Ryzen 9"
        elif 'RYZEN 7' in cpu_str.upper():
            return "AMD Ryzen 7"
        elif 'RYZEN 5' in cpu_str.upper():
            return "AMD Ryzen 5"
        elif 'RYZEN 3' in cpu_str.upper():
            return "AMD Ryzen 3"
        else:
            return "AMD Ryzen 5"
    elif 'INTEL' in cpu_str.upper():
        # Extract Intel model if available
        if 'CORE I9' in cpu_str.upper() or 'I9' in cpu_str.upper():
            return "Intel Core i9"
        elif 'CORE I7' in cpu_str.upper() or 'I7' in cpu_str.upper():
            return "Intel Core i7"
        elif 'CORE I5' in cpu_str.upper() or 'I5' in cpu_str.upper():
            return "Intel Core i5"
        elif 'CORE I3' in cpu_str.upper() or 'I3' in cpu_str.upper():
            return "Intel Core i3"
        elif 'PENTIUM' in cpu_str.upper():
            return "Intel Pentium"
        elif 'CELERON' in cpu_str.upper():
            return "Intel Celeron"
        else:
            return "Intel Core i5"
    else:
        return "Intel Core i5"  # Default

def engineer_features(df):
    """
    Perform feature engineering including PPI calculation.
    Maps actual dataset columns to expected feature names.
    
    Args:
        df: Input DataFrame with columns: brand, CPU, Ram, ROM, ROM_type, 
            display_size, resolution_width, resolution_height, OS, GPU
    
    Returns:
        DataFrame with engineered features
    """
    print("\nPerforming feature engineering...")
    
    # Create a copy to avoid modifying original
    df_eng = df.copy()
    
    # Map column names to expected names
    print("Mapping column names...")
    if 'brand' in df_eng.columns:
        df_eng['company'] = df_eng['brand']
    if 'OS' in df_eng.columns:
        df_eng['os'] = df_eng['OS']
    if 'display_size' in df_eng.columns:
        df_eng['screen_size'] = df_eng['display_size']
    
    # Extract CPU brand/model from processor description
    print("Extracting CPU brand/model...")
    if 'processor' in df_eng.columns:
        df_eng['cpu'] = df_eng['processor'].apply(extract_cpu_brand)
    elif 'CPU' in df_eng.columns:
        # Fallback: use CPU column if processor doesn't exist
        df_eng['cpu'] = df_eng['CPU'].apply(extract_cpu_brand)
    elif 'cpu' not in df_eng.columns:
        df_eng['cpu'] = "Intel Core i5"  # Default
    
    # Extract GPU brand from GPU description
    print("Extracting GPU brand...")
    if 'GPU' in df_eng.columns:
        df_eng['gpu'] = df_eng['GPU'].apply(extract_gpu_brand)
    elif 'gpu' not in df_eng.columns:
        df_eng['gpu'] = "Intel"  # Default
    
    # Parse RAM from "8GB" format to numeric
    print("Parsing RAM...")
    if 'Ram' in df_eng.columns:
        df_eng['ram'] = df_eng['Ram'].apply(parse_ram)
    elif 'ram' not in df_eng.columns:
        df_eng['ram'] = 8  # Default value
    
    # Parse ROM and ROM_type to create hdd and ssd columns
    print("Parsing storage (HDD/SSD)...")
    if 'ROM' in df_eng.columns and 'ROM_type' in df_eng.columns:
        storage_data = df_eng.apply(
            lambda row: parse_storage(row['ROM'], row['ROM_type']),
            axis=1
        )
        df_eng['hdd'] = storage_data.apply(lambda x: x[0])
        df_eng['ssd'] = storage_data.apply(lambda x: x[1])
    else:
        # Default values if columns don't exist
        if 'hdd' not in df_eng.columns:
            df_eng['hdd'] = 0
        if 'ssd' not in df_eng.columns:
            df_eng['ssd'] = 512  # Default SSD
    
    # Use resolution_width and resolution_height directly (already split)
    print("Processing resolution...")
    if 'resolution_width' in df_eng.columns and 'resolution_height' in df_eng.columns:
        df_eng['screen_width'] = df_eng['resolution_width']
        df_eng['screen_height'] = df_eng['resolution_height']
    elif 'resolution' in df_eng.columns:
        # Fallback: extract from resolution string if it exists
        resolution_data = df_eng['resolution'].apply(extract_resolution_pixels)
        df_eng['screen_width'] = resolution_data.apply(lambda x: x[0] if x[0] is not None else None)
        df_eng['screen_height'] = resolution_data.apply(lambda x: x[1] if x[1] is not None else None)
    else:
        # Default resolution if missing
        df_eng['screen_width'] = 1920
        df_eng['screen_height'] = 1080
    
    # Calculate PPI
    print("Calculating PPI...")
    df_eng['ppi'] = df_eng.apply(
        lambda row: calculate_ppi(row['screen_width'], row['screen_height'], row['screen_size']),
        axis=1
    )
    
    # Fill missing PPI with median
    median_ppi = df_eng['ppi'].median()
    df_eng['ppi'] = df_eng['ppi'].fillna(median_ppi)
    print(f"Filled missing PPI values with median: {median_ppi:.2f}")
    
    # Handle missing columns with defaults
    if 'type' not in df_eng.columns:
        # Derive type from name or use default
        df_eng['type'] = 'Notebook'  # Default type
        if 'name' in df_eng.columns:
            # Try to infer from name
            df_eng.loc[df_eng['name'].str.contains('Gaming', case=False, na=False), 'type'] = 'Gaming'
            df_eng.loc[df_eng['name'].str.contains('Ultrabook', case=False, na=False), 'type'] = 'Ultrabook'
    
    if 'weight' not in df_eng.columns:
        # Default weight (average laptop weight)
        df_eng['weight'] = 2.0
    
    if 'touchscreen' not in df_eng.columns:
        # Default to no touchscreen
        df_eng['touchscreen'] = 0
    
    if 'ips' not in df_eng.columns:
        # Default to no IPS (we can't determine from available data)
        df_eng['ips'] = 0
    
    # Fill missing numeric columns with median
    numeric_cols = ['ram', 'weight', 'screen_size', 'hdd', 'ssd']
    for col in numeric_cols:
        if col in df_eng.columns:
            median_val = df_eng[col].median()
            df_eng[col] = df_eng[col].fillna(median_val)
            print(f"Filled missing {col} with median: {median_val}")
    
    # Ensure boolean columns are integers
    bool_cols = ['touchscreen', 'ips']
    for col in bool_cols:
        if col in df_eng.columns:
            df_eng[col] = df_eng[col].fillna(0).astype(int)
    
    print("\nFeature engineering complete!")
    return df_eng

def encode_categorical_features(df):
    """
    Encode categorical features using LabelEncoder.
    
    Args:
        df: DataFrame with categorical columns
    
    Returns:
        DataFrame with encoded features and encoders dictionary
    """
    print("\nEncoding categorical features...")
    
    df_encoded = df.copy()
    encoders = {}
    
    # Categorical columns to encode
    categorical_cols = ['company', 'type', 'cpu', 'gpu', 'os']
    
    for col in categorical_cols:
        if col in df_encoded.columns:
            # Fill missing values with 'Unknown'
            df_encoded[col] = df_encoded[col].fillna('Unknown')
            
            # Create and fit encoder
            encoder = LabelEncoder()
            df_encoded[col + '_encoded'] = encoder.fit_transform(df_encoded[col])
            
            # Store encoder for later use
            encoders[col] = encoder
            print(f"Encoded {col}: {len(encoder.classes_)} unique values")
    
    return df_encoded, encoders

def prepare_features_and_target(df, encoders):
    """
    Prepare feature matrix X and target vector y.
    
    Args:
        df: DataFrame with all features
        encoders: Dictionary of label encoders
    
    Returns:
        X (features), y (target)
    """
    print("\nPreparing features and target...")
    
    # Select feature columns
    feature_cols = [
        'ram', 'weight', 'touchscreen', 'ips', 'screen_size', 'ppi',
        'hdd', 'ssd'
    ]
    
    # Add encoded categorical columns
    for col in ['company', 'type', 'cpu', 'gpu', 'os']:
        if col in encoders:
            feature_cols.append(col + '_encoded')
    
    # Ensure all columns exist
    available_cols = [col for col in feature_cols if col in df.columns]
    missing_cols = [col for col in feature_cols if col not in df.columns]
    
    if missing_cols:
        print(f"Warning: Missing columns: {missing_cols}")
    
    # Create feature matrix
    X = df[available_cols].copy()
    
    # Create target (use log transformation for better performance)
    y = np.log1p(df['price'])  # log1p = log(1 + price) to handle any edge cases
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Features used: {available_cols}")
    
    return X, y, available_cols

def train_model(X_train, y_train, X_val, y_val):
    """
    Train a RandomForest regression model.
    
    Args:
        X_train: Training features
        y_train: Training target (log price)
        X_val: Validation features
        y_val: Validation target (log price)
    
    Returns:
        Trained model
    """
    print("\nTraining RandomForest model...")
    
    # Initialize RandomForest with good default parameters
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1  # Use all CPU cores
    )
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    
    # Calculate metrics (convert back from log space)
    train_mae = mean_absolute_error(np.expm1(y_train), np.expm1(y_train_pred))
    val_mae = mean_absolute_error(np.expm1(y_val), np.expm1(y_val_pred))
    train_rmse = np.sqrt(mean_squared_error(np.expm1(y_train), np.expm1(y_train_pred)))
    val_rmse = np.sqrt(mean_squared_error(np.expm1(y_val), np.expm1(y_val_pred)))
    train_r2 = r2_score(np.expm1(y_train), np.expm1(y_train_pred))
    val_r2 = r2_score(np.expm1(y_val), np.expm1(y_val_pred))
    
    print("\nModel Performance:")
    print(f"Training MAE: ₹{train_mae:,.2f}")
    print(f"Validation MAE: ₹{val_mae:,.2f}")
    print(f"Training RMSE: ₹{train_rmse:,.2f}")
    print(f"Validation RMSE: ₹{val_rmse:,.2f}")
    print(f"Training R²: {train_r2:.4f}")
    print(f"Validation R²: {val_r2:.4f}")
    
    return model

def save_pipeline(model, encoders, feature_cols, output_path='model.pkl'):
    """
    Save the complete pipeline (model + encoders + feature columns).
    
    Args:
        model: Trained model
        encoders: Dictionary of label encoders
        feature_cols: List of feature column names
        output_path: Path to save the pipeline
    """
    print(f"\nSaving pipeline to {output_path}...")
    
    pipeline = {
        'model': model,
        'encoders': encoders,
        'feature_cols': feature_cols
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(pipeline, f)
    
    print(f"Pipeline saved successfully!")

def main():
    """
    Main training pipeline.
    """
    print("=" * 60)
    print("Laptop Price Predictor - Training Pipeline")
    print("=" * 60)
    
    try:
        # Step 1: Load and clean data
        df = load_and_clean_data('laptop_data.csv')
        
        # Step 2: Feature engineering
        df_eng = engineer_features(df)
        
        # Step 3: Encode categorical features
        df_encoded, encoders = encode_categorical_features(df_eng)
        
        # Step 4: Prepare features and target
        X, y, feature_cols = prepare_features_and_target(df_encoded, encoders)
        
        # Step 5: Split data
        print("\nSplitting data into train/validation sets...")
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        print(f"Training set: {len(X_train)} samples")
        print(f"Validation set: {len(X_val)} samples")
        
        # Step 6: Train model
        model = train_model(X_train, y_train, X_val, y_val)
        
        # Step 7: Save pipeline
        save_pipeline(model, encoders, feature_cols, 'model.pkl')
        
        print("\n" + "=" * 60)
        print("Training completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nError during training: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == '__main__':
    main()

