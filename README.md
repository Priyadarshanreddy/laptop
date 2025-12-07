# 💻 Laptop Price Predictor

An end-to-end machine learning project that predicts laptop prices based on specifications using Python, Streamlit, scikit-learn, and Docker.

## 📋 Project Structure

```
laptop/
├── train.py              # Training script (loads data, trains model, saves pipeline)
├── predictor.py          # Prediction module (loads model, predicts prices)
├── app.py                # Streamlit web application UI
├── requirements.txt      # Python dependencies
├── Dockerfile            # Docker container configuration
├── .dockerignore         # Files to exclude from Docker build
├── model.pkl             # Trained model pipeline (generated after training)
└── laptop_data.csv       # Dataset file (you need to provide this)
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11
- Docker (optional, for containerized deployment)

### Step 1: Prepare Dataset

Place your `laptop_data.csv` file in the project root. The CSV should contain columns like:
- `company` (brand name)
- `type` (laptop type: Gaming, Notebook, Ultrabook, etc.)
- `ram` (RAM in GB)
- `weight` (weight in kg)
- `touchscreen` (yes/no)
- `ips` (IPS display yes/no)
- `screen_size` (screen size in inches)
- `resolution` (e.g., "1920x1080")
- `cpu` (CPU model)
- `hdd` (HDD storage in GB)
- `ssd` (SSD storage in GB)
- `gpu` (GPU brand)
- `os` (operating system)
- `price` (price in rupees - target variable)

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Train the Model

```bash
python train.py
```

This will:
- Load and clean the data
- Perform feature engineering (including PPI calculation)
- Train a RandomForest regression model
- Save the pipeline as `model.pkl`

### Step 4: Run the Streamlit App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 🐳 Docker Deployment

### Build the Docker Image

```bash
docker build -t laptop-price-app .
```

### Run the Container

```bash
docker run -p 8501:8501 laptop-price-app
```

The app will be accessible at `http://localhost:8501`

**Note:** Make sure you have trained the model (`model.pkl` exists) before building the Docker image, or the app will show an error.

## 📝 Usage

1. Open the Streamlit app
2. Fill in the laptop specifications:
   - Brand/Company
   - Laptop Type
   - RAM
   - Weight
   - Touchscreen (Yes/No)
   - IPS Display (Yes/No)
   - Screen Size
   - Resolution
   - CPU
   - HDD Storage
   - SSD Storage
   - GPU Brand
   - Operating System
3. Click "Predict Price"
4. View the estimated price in Indian Rupees (₹)

## 🔧 Features

- **Feature Engineering**: Automatically calculates PPI (Pixels Per Inch) from resolution and screen size
- **Categorical Encoding**: Handles categorical features (brand, type, CPU, GPU, OS)
- **Log Transformation**: Uses log transformation for better price prediction accuracy
- **User-Friendly UI**: Clean Streamlit interface with organized input fields
- **Docker Support**: Easy containerization for deployment

## 📊 Model Details

- **Algorithm**: RandomForest Regressor
- **Target**: Log-transformed price (for better performance)
- **Features**: RAM, weight, touchscreen, IPS, screen size, PPI, HDD, SSD, and encoded categorical features

## 🛠️ Technical Stack

- Python 3.11
- pandas - Data manipulation
- numpy - Numerical operations
- scikit-learn - Machine learning
- Streamlit - Web application framework
- Docker - Containerization

## 📄 License

This project is open source and available for educational purposes.

