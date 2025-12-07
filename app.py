"""
Laptop Price Predictor - Streamlit Web Application

This Streamlit app provides a user-friendly interface for predicting
laptop prices based on specifications.
"""

import streamlit as st
import pandas as pd
from predictor import predict_price
import os

# Configure page
st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="wide"
)

# Title and description
st.title("💻 Laptop Price Predictor")
st.markdown("""
Enter your laptop specifications below to get an estimated price prediction.
All prices are in Indian Rupees (₹).
""")

# Check if model exists
if not os.path.exists('model.pkl'):
    st.error("⚠️ Model not found! Please run `train.py` first to train and save the model.")
    st.stop()

# Create two columns for better layout
col1, col2 = st.columns(2)

with col1:
    st.header("Basic Specifications")
    
    # Company/Brand selection
    company = st.selectbox(
        "Brand/Company",
        ["Dell", "HP", "Lenovo", "Asus", "Acer", "Apple", "MSI", "Toshiba", "Samsung", "Razer", "Microsoft", "Google", "Xiaomi", "Other"]
    )
    
    # Laptop type
    laptop_type = st.selectbox(
        "Laptop Type",
        ["Gaming", "Notebook", "Ultrabook", "Workstation", "2 in 1 Convertible", "Netbook"]
    )
    
    # RAM selection
    ram = st.selectbox(
        "RAM (GB)",
        [4, 8, 16, 32, 64]
    )
    
    # Weight input
    weight = st.number_input(
        "Weight (kg)",
        min_value=0.5,
        max_value=5.0,
        value=2.0,
        step=0.1
    )
    
    # Touchscreen
    touchscreen = st.selectbox(
        "Touchscreen",
        ["No", "Yes"]
    )
    
    # IPS display
    ips = st.selectbox(
        "IPS Display",
        ["No", "Yes"]
    )

with col2:
    st.header("Display & Storage")
    
    # Screen size
    screen_size = st.number_input(
        "Screen Size (inches)",
        min_value=10.0,
        max_value=20.0,
        value=15.6,
        step=0.1
    )
    
    # Resolution selection (common resolutions)
    resolution_options = [
        "1920x1080",  # Full HD
        "1366x768",   # HD
        "2560x1440",  # QHD
        "3840x2160",  # 4K UHD
        "3200x1800",  # QHD+
        "2880x1800",  # Retina-like
        "2560x1600",  # WQXGA
        "1920x1200",  # WUXGA
        "1280x800",   # WXGA
    ]
    
    resolution = st.selectbox(
        "Screen Resolution",
        resolution_options
    )
    
    # CPU selection
    cpu = st.selectbox(
        "CPU Brand/Model",
        [
            "Intel Core i3",
            "Intel Core i5",
            "Intel Core i7",
            "Intel Core i9",
            "Intel Pentium",
            "Intel Celeron",
            "AMD Ryzen 3",
            "AMD Ryzen 5",
            "AMD Ryzen 7",
            "AMD Ryzen 9",
            "Apple M1",
            "Apple M2",
            "Other"
        ]
    )
    
    # HDD storage
    hdd = st.selectbox(
        "HDD Storage (GB)",
        [0, 500, 1000, 2000]
    )
    
    # SSD storage
    ssd = st.selectbox(
        "SSD Storage (GB)",
        [0, 128, 256, 512, 1024, 2048]
    )
    
    # GPU selection
    gpu = st.selectbox(
        "GPU Brand",
        [
            "Intel",
            "Nvidia",
            "AMD",
            "Apple",
            "Other"
        ]
    )
    
    # Operating System
    os_type = st.selectbox(
        "Operating System",
        ["Windows", "Mac", "Linux", "Chrome OS", "DOS", "No OS"]
    )

# Add some spacing
st.markdown("---")

# Prediction button
if st.button("🔮 Predict Price", type="primary", use_container_width=True):
    try:
        # Prepare features dictionary
        features = {
            'company': company,
            'type': laptop_type,
            'ram': ram,
            'weight': weight,
            'touchscreen': touchscreen,
            'ips': ips,
            'screen_size': screen_size,
            'resolution': resolution,
            'cpu': cpu,
            'hdd': hdd,
            'ssd': ssd,
            'gpu': gpu,
            'os': os_type
        }
        
        # Show loading spinner
        with st.spinner("Calculating price prediction..."):
            # Get prediction
            predicted_price = predict_price(features)
        
        # Display result prominently
        st.markdown("---")
        st.success("✅ Prediction Complete!")
        
        # Show price in a large, prominent box
        st.markdown(f"""
        <div style="text-align: center; padding: 20px; background-color: #f0f2f6; border-radius: 10px; margin: 20px 0;">
            <h2 style="color: #1f77b4; margin-bottom: 10px;">Estimated Price</h2>
            <h1 style="color: #2ecc71; font-size: 48px; margin: 0;">₹{predicted_price:,.2f}</h1>
        </div>
        """, unsafe_allow_html=True)
        
        # Show feature summary
        with st.expander("📋 View Specifications Summary"):
            st.json(features)
        
    except Exception as e:
        st.error(f"❌ Error during prediction: {str(e)}")
        st.exception(e)

# Add footer with instructions
st.markdown("---")
st.markdown("""
### 📝 Instructions:
1. Fill in all the laptop specifications above
2. Click the "Predict Price" button
3. The estimated price will be displayed in Indian Rupees (₹)

**Note:** The model was trained on historical laptop data. Actual prices may vary based on market conditions, brand, and other factors.
""")

