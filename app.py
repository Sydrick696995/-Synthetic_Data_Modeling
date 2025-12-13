"""
Main Streamlit application for Synthetic Data Analysis.
Home page with data generation, configuration, and model training.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

from utils.data_generator import generate_synthetic_data, generate_medical_data
from utils.eda import (
    perform_eda, plot_distributions, plot_correlations,
    plot_class_distribution, plot_feature_by_class, generate_summary_statistics,
    plot_2d_features, plot_3d_features
)
from utils.preprocessing import preprocess_data, handle_imbalance, get_class_weights
from utils.modeling import train_models, evaluate_model, cross_validate_model, plot_confusion_matrix, compare_models
from utils.algorithms import get_all_algorithms

# Page configuration
st.set_page_config(
    page_title="Synthetic Data Analysis",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    /* Main container styling */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Card-like containers */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        margin-bottom: 20px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 60px;
        white-space: pre-wrap;
        background-color: #0e1117;
        border-radius: 10px 10px 0px 0px;
        gap: 8px;
        padding-top: 15px;
        padding-bottom: 15px;
        padding-left: 20px;
        padding-right: 20px;
        border: 1px solid #31333F;
        font-size: 1.1rem;
        margin: 0 4px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #262730;
        border-bottom: 4px solid #FF4B4B;
        font-weight: bold;
    }
    
    /* Metric cards */
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: bold;
    }
    
    div[data-testid="stMetricLabel"] {
        font-size: 1rem;
        color: #9CA3AF;
    }
    
    /* Dataframe styling */
    .dataframe {
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid #31333F;
    }
    
    /* Button styling */
    .stButton > button {
        border-radius: 10px;
        height: 3.2rem;
        font-weight: 600;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        margin: 10px 0;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 15px rgba(255, 75, 75, 0.25);
    }
    
    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #1a1d29 0%, #0e1117 100%);
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #262730;
        border-radius: 8px;
        padding: 1.2rem;
        font-size: 1.1rem;
        margin: 5px 0;
    }
    
    /* Divider styling */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #31333F, transparent);
        margin: 2.5rem 0;
    }
    
    /* Success/Error message styling */
    .stAlert {
        border-radius: 10px;
        border-left: 5px solid;
        padding: 1.2rem;
    }
    
    /* Custom header styling */
    .custom-header {
        background: linear-gradient(90deg, #FF4B4B, #FF6B6B);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    
    /* Gradient text for titles */
    .gradient-text {
        background: linear-gradient(90deg, #FF4B4B, #FF9A3C);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        margin-bottom: 1.5rem;
    }
    
    /* Feature card styling */
    .feature-card {
        background: linear-gradient(135deg, #262730, #31333F);
        padding: 2rem;
        border-radius: 15px;
        border-left: 5px solid #FF4B4B;
        height: 100%;
        transition: transform 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
    }
    
    /* Welcome section */
    .welcome-section {
        background: linear-gradient(135deg, #1F2937, #111827);
        padding: 3rem;
        border-radius: 20px;
        border: 2px solid #374151;
        margin: 2rem 0;
    }
    
    /* Spacing utilities */
    .spacing-top {
        margin-top: 2rem !important;
    }
    
    .spacing-bottom {
        margin-bottom: 2rem !important;
    }
    
    /* Section headers */
    .section-header {
        padding-bottom: 1rem;
        margin-bottom: 1.5rem;
        border-bottom: 2px solid #374151;
    }
    
    /* Better spacing for tabs content */
    .stTab {
        padding: 20px 0;
    }
    
    /* Option cards styling */
    .option-card {
        background: #374151;
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        flex: 1;
        border: 1px solid #4B5563;
        transition: all 0.3s ease;
    }
    
    .option-card:hover {
        border-color: #FF4B4B;
        transform: translateY(-3px);
    }
</style>
""", unsafe_allow_html=True)

# Create models directory if it doesn't exist
os.makedirs("models", exist_ok=True)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'trained_models' not in st.session_state:
    st.session_state.trained_models = {}
if 'evaluation_results' not in st.session_state:
    st.session_state.evaluation_results = {}

# Sidebar configuration with gradient header
with st.sidebar:
    # Sidebar header with gradient
    st.markdown("""
    <div style='background: linear-gradient(90deg, #262730, #31333F); 
                padding: 1.5rem; 
                border-radius: 12px; 
                margin-bottom: 2.5rem;
                border-left: 5px solid #FF4B4B;'>
        <h2 style='margin: 0; color: white; font-size: 1.5rem;'>⚙️ Configuration Panel</h2>
        <p style='margin: 0.5rem 0 0 0; color: #9CA3AF; font-size: 0.9rem;'>
            Configure your data source and settings
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Data Source Selection
    st.markdown("#### 📊 Data Source")
    data_source = st.radio(
        "Choose data source:",
        ["Generate Synthetic Data", "Upload Dataset"],
        key="data_source",
        label_visibility="collapsed"
    )
    
    st.markdown("---")

    if data_source == "Upload Dataset":
        st.markdown("##### 📁 Upload Your Dataset")
        uploaded_file = st.file_uploader(
            "Drag and drop or click to upload CSV",
            type=['csv'],
            help="Upload your dataset in CSV format"
        )

        if uploaded_file is not None:
            try:
                st.session_state.data = pd.read_csv(uploaded_file)
                
                # Success message in a nice container
                success_container = st.container()
                with success_container:
                    st.markdown(f"""
                    <div style='background: linear-gradient(90deg, #10B981, #34D399); 
                                color: white; 
                                padding: 1.2rem; 
                                border-radius: 10px; 
                                margin: 1.5rem 0;'>
                        <div style='display: flex; align-items: center; gap: 15px;'>
                            <span style='font-size: 2rem;'>✓</span>
                            <div>
                                <strong style='font-size: 1.1rem;'>Dataset Loaded Successfully!</strong><br>
                                <small>{len(st.session_state.data)} rows × {len(st.session_state.data.columns)} columns</small>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                # Target Column Selection
                st.markdown("##### 🎯 Target Column")
                categorical_cols = st.session_state.data.select_dtypes(
                    include=['object', 'category']).columns.tolist()

                # Check if 'Class' column exists
                default_target = 'Class' if 'Class' in st.session_state.data.columns else (
                    categorical_cols[0] if categorical_cols else None
                )

                if categorical_cols:
                    target_column_upload = st.selectbox(
                        "Select target column for classification:",
                        categorical_cols,
                        index=categorical_cols.index(
                            default_target) if default_target in categorical_cols else 0,
                        key="upload_target_column"
                    )

                    # Show class distribution in a card
                    class_counts = st.session_state.data[target_column_upload].value_counts()
                    st.markdown("##### 📈 Class Distribution")
                    for class_name, count in class_counts.items():
                        percentage = (count / len(st.session_state.data)) * 100
                        st.progress(
                            percentage/100,
                            text=f"{class_name}: {count} samples ({percentage:.1f}%)"
                        )
                else:
                    st.warning(
                        "⚠️ No categorical columns found. Please ensure your CSV has a target class column.")

                # Test Size Configuration
                st.markdown("##### 🎲 Train-Test Split")
                test_size_upload = st.slider(
                    "Test Size (%)",
                    min_value=10,
                    max_value=50,
                    value=20,
                    step=5,
                    key="upload_test_size"
                ) / 100

                # Display split information in metrics
                total_samples = len(st.session_state.data)
                test_samples = int(total_samples * test_size_upload)
                train_samples = total_samples - test_samples

                st.markdown("##### 📊 Split Summary")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total", f"{total_samples:,}")
                with col2:
                    st.metric("Train", f"{train_samples:,}")
                with col3:
                    st.metric("Test", f"{test_samples:,}")

            except Exception as e:
                st.error(f"Error loading file: {str(e)}")

    else:  # Generate Synthetic Data
        st.markdown("##### 🛠️ Feature Configuration")
        
        # Feature and class input in expanders
        with st.expander("📋 Define Features & Classes", expanded=True):
            features_input = st.text_area(
                "**Features** (comma-separated)",
                value="Age, Blood_Pressure, Glucose_Level, BMI",
                help="Enter feature names separated by commas"
            )

            classes_input = st.text_area(
                "**Classes** (comma-separated)",
                value="Low_Risk, Medium_Risk, High_Risk",
                help="Enter class names separated by commas"
            )

            features = [f.strip() for f in features_input.split(',') if f.strip()]
            classes = [c.strip() for c in classes_input.split(',') if c.strip()]
            
            if features:
                st.success(f"✅ {len(features)} features defined")
            if classes:
                st.success(f"✅ {len(classes)} classes defined")

        # Class-specific settings
        st.markdown("##### ⚙️ Class-Specific Settings")
        class_params = {}

        for class_name in classes:
            with st.expander(f"📊 {class_name} Configuration", expanded=False):
                use_custom = st.checkbox(
                    f"Set specific values for {class_name}",
                    key=f"custom_{class_name}"
                )

                if use_custom:
                    class_params[class_name] = {}
                    st.markdown(f"**Configure parameters for {class_name}**")

                    cols = st.columns(2)
                    for idx, feature in enumerate(features):
                        col = cols[idx % 2]

                        with col:
                            st.markdown(f"**{feature}**")
                            mean = st.number_input(
                                "Mean",
                                value=50.0,
                                key=f"{class_name}_{feature}_mean"
                            )
                            std = st.number_input(
                                "Std Dev",
                                value=10.0,
                                min_value=0.1,
                                key=f"{class_name}_{feature}_std"
                            )

                            class_params[class_name][feature] = {
                                'mean': mean,
                                'std': std
                            }

        # Sampling configuration
        st.markdown("##### 📈 Sampling Configuration")
        sampling_container = st.container()
        with sampling_container:
            n_samples = st.number_input(
                "Number of Samples",
                min_value=100,
                max_value=50000,
                value=1000,
                step=100
            )

            test_size = st.slider(
                "Test Size (%)",
                min_value=10,
                max_value=50,
                value=20,
                step=5
            ) / 100

        # Advanced settings in expander
        with st.expander("🔧 Advanced Settings", expanded=False):
            # Cross-validation settings
            use_cv = st.checkbox("Enable K-Fold Cross-Validation", value=True)

            if use_cv:
                n_folds = st.slider(
                    "Number of Folds (K)",
                    min_value=2,
                    max_value=10,
                    value=5,
                    help="Higher K means more thorough validation but slower training"
                )
            else:
                n_folds = None

            # Random state
            random_seed = st.number_input(
                "Random Seed",
                min_value=0,
                max_value=9999,
                value=42,
                help="Set seed for reproducible results"
            )

            # Data preprocessing
            st.markdown("###### Data Preprocessing")
            scaler_type = st.selectbox(
                "Feature Scaling Method",
                ["Standard Scaler", "Min-Max Scaler",
                 "Robust Scaler", "Max-Abs Scaler"]
            )

            stratified_split = st.checkbox(
                "Stratified Train-Test Split",
                value=True,
                help="Maintains class distribution"
            )

            imbalance_method = st.selectbox(
                "Class Imbalance Handling",
                ["None", "SMOTE Oversampling",
                 "Auto Class Weights", "Random Undersampling"],
                help="Handle imbalanced datasets"
            )

        # Performance settings
        st.markdown("##### ⚡ Performance Settings")
        with st.container():
            training_mode = st.select_slider(
                "Training Mode",
                options=["Fast", "Balanced", "Thorough"],
                value="Balanced",
                help="Adjusts iterations and complexity"
            )

            # Map training mode to parameters
            mode_params = {
                "Fast": {"max_iter": 500, "n_estimators": 50},
                "Balanced": {"max_iter": 1000, "n_estimators": 100},
                "Thorough": {"max_iter": 2000, "n_estimators": 200}
            }

            # Model Hyperparameters in columns
            col1, col2 = st.columns(2)
            with col1:
                max_iter = st.number_input(
                    "Max Iterations",
                    min_value=100,
                    max_value=10000,
                    value=mode_params[training_mode]["max_iter"],
                    step=100,
                    help="For iterative models like SVC, MLP"
                )
            with col2:
                n_estimators = st.number_input(
                    "Number of Estimators",
                    min_value=10,
                    max_value=1000,
                    value=mode_params[training_mode]["n_estimators"],
                    step=10,
                    help="For ensemble models like Random Forest"
                )

        # Generate button with icon
        st.markdown("---")
        if st.button("🚀 Generate Data", type="primary", use_container_width=True):
            with st.spinner("Generating synthetic data..."):
                try:
                    st.session_state.data = generate_synthetic_data(
                        features=features,
                        classes=classes,
                        class_params=class_params,
                        n_samples=n_samples,
                        random_state=random_seed
                    )
                    st.success(
                        f"✅ Generated {n_samples} samples successfully!")
                    
                    # Show quick preview
                    with st.expander("📋 Quick Preview", expanded=True):
                        st.dataframe(st.session_state.data.head(), use_container_width=True)
                        
                except Exception as e:
                    st.error(f"❌ Error generating data: {str(e)}")

# Main content area
if st.session_state.data is not None:
    df = st.session_state.data

    # Create tabs with icons and better spacing
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊  Data Overview",
        "🔍  Exploratory Analysis", 
        "🤖  Model Training",
        "📈  Model Evaluation"
    ])

    # Tab 1: Data Overview
    with tab1:
        st.markdown('<div class="spacing-bottom"></div>', unsafe_allow_html=True)
        st.markdown('<h2 class="gradient-text">📊 Dataset Overview</h2>', unsafe_allow_html=True)
        
        # Stats cards in a grid
        st.markdown("##### 📈 Dataset Statistics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Samples", f"{len(df):,}")
        with col2:
            st.metric("Features", f"{len(df.columns) - 1}")
        with col3:
            if 'Class' in df.columns:
                st.metric("Classes", df['Class'].nunique())
            else:
                target_col = df.select_dtypes(include=['object']).columns[0] if len(
                    df.select_dtypes(include=['object']).columns) > 0 else None
                if target_col:
                    st.metric("Classes", df[target_col].nunique())
        with col4:
            missing = df.isnull().sum().sum()
            st.metric("Missing Values", f"{missing:,}", 
                     delta=f"{(missing/(len(df)*len(df.columns))*100):.1f}%" if missing > 0 else None,
                     delta_color="inverse")

        # Data preview section
        st.markdown("##### 👀 Data Preview")
        preview_container = st.container()
        with preview_container:
            st.dataframe(
                df.head(10), 
                use_container_width=True,
                height=350
            )
        
        # Statistical summary
        st.markdown("##### 📋 Statistical Summary")
        with st.expander("View Detailed Statistics", expanded=True):
            st.dataframe(
                generate_summary_statistics(df), 
                use_container_width=True,
                height=400
            )

        # Download section
        st.markdown("---")
        st.markdown("##### 💾 Export Dataset")
        csv = df.to_csv(index=False).encode('utf-8')
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.download_button(
                label="📥 Download Dataset (CSV)",
                data=csv,
                file_name=f"synthetic_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )

    # Tab 2: Exploratory Analysis
    with tab2:
        st.markdown('<div class="spacing-bottom"></div>', unsafe_allow_html=True)
        st.markdown('<h2 class="gradient-text">🔍 Exploratory Data Analysis</h2>', unsafe_allow_html=True)
        
        # Class distribution section
        if 'Class' in df.columns:
            st.markdown("##### 📊 Class Distribution")
            col1, col2 = st.columns([3, 1])
            with col1:
                fig = plot_class_distribution(df, 'Class')
                if fig:
                    st.plotly_chart(fig, use_container_width=True, theme=None)
            with col2:
                class_counts = df['Class'].value_counts()
                for class_name, count in class_counts.items():
                    percentage = (count / len(df)) * 100
                    st.metric(class_name, f"{count:,}", f"{percentage:.1f}%")

        # Feature distributions
        st.markdown("##### 📈 Feature Distributions")
        numerical_features = df.select_dtypes(
            include=[np.number]).columns.tolist()

        if numerical_features:
            with st.expander("View All Distributions", expanded=True):
                fig = plot_distributions(df, numerical_features)
                st.pyplot(fig)

        # Correlation matrix
        st.markdown("##### 🔗 Correlation Matrix")
        corr_container = st.container()
        with corr_container:
            fig = plot_correlations(df)
            st.pyplot(fig)

        # Feature by class visualization
        if 'Class' in df.columns and numerical_features:
            st.markdown("##### 📊 Feature Analysis by Class")
            
            col1, col2 = st.columns([1, 3])
            with col1:
                selected_feature = st.selectbox(
                    "Select Feature:",
                    numerical_features,
                    key="feature_select"
                )
            with col2:
                fig = plot_feature_by_class(df, selected_feature, 'Class')
                if fig:
                    st.plotly_chart(fig, use_container_width=True, theme=None)

        # Feature Visualization (2D and 3D)
        if 'Class' in df.columns and len(numerical_features) >= 2:
            st.markdown("##### 🎨 Feature Visualization")
            
            # Visualization type selector
            viz_type = st.radio(
                "Visualization Type:",
                ["2D Scatter Plot", "3D Scatter Plot"],
                horizontal=True,
                key="viz_type"
            )
            
            if viz_type == "2D Scatter Plot":
                col1, col2 = st.columns(2)
                with col1:
                    x_feature = st.selectbox(
                        "X-axis Feature",
                        numerical_features,
                        key="x_feature_2d"
                    )
                with col2:
                    y_options = [f for f in numerical_features if f != x_feature]
                    y_feature = st.selectbox(
                        "Y-axis Feature",
                        y_options if y_options else numerical_features,
                        key="y_feature_2d"
                    )
                
                if x_feature and y_feature:
                    fig_2d = plot_2d_features(df, x_feature, y_feature, 'Class')
                    if fig_2d:
                        st.plotly_chart(fig_2d, use_container_width=True, theme=None)
            
            elif viz_type == "3D Scatter Plot" and len(numerical_features) >= 3:
                col1, col2, col3 = st.columns(3)
                with col1:
                    x_feature = st.selectbox(
                        "X-axis Feature",
                        numerical_features,
                        key="x_feature_3d"
                    )
                with col2:
                    y_options = [f for f in numerical_features if f != x_feature]
                    y_feature = st.selectbox(
                        "Y-axis Feature",
                        y_options if y_options else numerical_features,
                        key="y_feature_3d"
                    )
                with col3:
                    z_options = [f for f in numerical_features if f not in [x_feature, y_feature]]
                    z_feature = st.selectbox(
                        "Z-axis Feature",
                        z_options if z_options else numerical_features,
                        key="z_feature_3d"
                    )
                
                if x_feature and y_feature and z_feature:
                    fig_3d = plot_3d_features(df, x_feature, y_feature, z_feature, 'Class')
                    if fig_3d:
                        st.plotly_chart(fig_3d, use_container_width=True, theme=None)

    # Tab 3: Model Training
    with tab3:
        st.markdown('<div class="spacing-bottom"></div>', unsafe_allow_html=True)
        st.markdown('<h2 class="gradient-text">🤖 Model Training</h2>', unsafe_allow_html=True)
        
        # Determine target column
        if 'Class' in df.columns:
            target_column = 'Class'
        elif data_source == "Upload Dataset" and 'upload_target_column' in st.session_state:
            target_column = st.session_state.upload_target_column
        else:
            categorical_cols = df.select_dtypes(
                include=['object', 'category']).columns.tolist()
            if categorical_cols:
                target_column = st.selectbox(
                    "Select target column:", categorical_cols, key="training_target_column")
            else:
                st.error("No categorical column found for classification target.")
                st.stop()

        # Info card
        st.markdown("##### 📋 Dataset Information")
        info_cols = st.columns(3)
        with info_cols[0]:
            st.metric("Target Column", target_column)
        with info_cols[1]:
            st.metric("Number of Classes", df[target_column].nunique())
        with info_cols[2]:
            st.metric("Total Features", len(df.columns) - 1)

        # Data split metrics
        st.markdown("##### 🎯 Data Split Configuration")
        actual_test_size = st.session_state.get(
            'upload_test_size', test_size if data_source == "Generate Synthetic Data" else 0.2)
        total_count = len(df)
        test_count = int(total_count * actual_test_size)
        train_count = total_count - test_count

        metric_cols = st.columns(4)
        with metric_cols[0]:
            st.metric("Total Samples", f"{total_count:,}")
        with metric_cols[1]:
            st.metric("Training Set", f"{train_count:,}", 
                     f"{(train_count/total_count*100):.1f}%")
        with metric_cols[2]:
            st.metric("Testing Set", f"{test_count:,}", 
                     f"{(test_count/total_count*100):.1f}%")
        with metric_cols[3]:
            if data_source == "Generate Synthetic Data":
                st.metric("Data Source", "Generated")
            else:
                st.metric("Data Source", "Uploaded")

        # Algorithm selection
        st.markdown("##### 🤖 Algorithm Selection")
        
        all_algorithms = list(get_all_algorithms().keys())
        
        selected_algorithms = st.multiselect(
            "Choose algorithms to train:",
            all_algorithms,
            default=["Random Forest Classifier", "Gaussian Naive Bayes"],
            help="Select multiple algorithms for comparison"
        )
        
        if selected_algorithms:
            st.info(f"✅ {len(selected_algorithms)} algorithm(s) selected")
            
            # Display selected algorithms in chips
            cols = st.columns(4)
            for idx, algo in enumerate(selected_algorithms):
                with cols[idx % 4]:
                    st.markdown(f"""
                    <div style='background: #262730; 
                                padding: 0.6rem 1rem; 
                                border-radius: 25px; 
                                text-align: center;
                                border: 1px solid #31333F;
                                margin: 0.3rem 0;
                                font-size: 0.9rem;'>
                        <small>{algo}</small>
                    </div>
                    """, unsafe_allow_html=True)

        # Train button
        st.markdown("---")
        train_col1, train_col2, train_col3 = st.columns([1, 2, 1])
        with train_col2:
            if st.button("🚀 Train Models", type="primary", use_container_width=True):
                if not selected_algorithms:
                    st.warning("⚠️ Please select at least one algorithm.")
                else:
                    with st.spinner("Training models..."):
                        try:
                            # Preprocess data
                            scaler_map = {
                                "Standard Scaler": "standard",
                                "Min-Max Scaler": "minmax",
                                "Robust Scaler": "robust",
                                "Max-Abs Scaler": "maxabs"
                            }

                            X_train, X_test, y_train, y_test, scaler = preprocess_data(
                                df,
                                target_column=target_column,
                                scaler_type=scaler_map[scaler_type],
                                test_size=actual_test_size,
                                random_state=random_seed,
                                stratify=stratified_split
                            )

                            # Store split information in session state
                            st.session_state.train_test_info = {
                                'total_samples': len(df),
                                'training_samples': len(X_train),
                                'testing_samples': len(X_test),
                                'generated_samples': len(df) if data_source == "Generate Synthetic Data" else 0
                            }

                            # Handle imbalance
                            imbalance_map = {
                                "None": "none",
                                "SMOTE Oversampling": "smote",
                                "Random Undersampling": "undersample"
                            }

                            if imbalance_method != "Auto Class Weights":
                                X_train, y_train = handle_imbalance(
                                    X_train, y_train,
                                    method=imbalance_map[imbalance_method],
                                    random_state=random_seed
                                )

                            # Get class weights if needed
                            class_weight = None
                            if imbalance_method == "Auto Class Weights":
                                class_weight = get_class_weights(y_train)

                            # Train models
                            models = train_models(
                                X_train, y_train,
                                algorithms=selected_algorithms,
                                class_weight=class_weight,
                                n_estimators=n_estimators,
                                max_iter=max_iter
                            )

                            # Evaluate models
                            results = {}

                            progress_bar = st.progress(0)
                            status_text = st.empty()

                            for idx, (model_name, model) in enumerate(models.items()):
                                status_text.text(f"Evaluating {model_name}...")

                                # Standard evaluation
                                eval_result = evaluate_model(
                                    model, X_test, y_test, model_name)

                                # Cross-validation if enabled
                                if use_cv:
                                    cv_result = cross_validate_model(
                                        model, X_train, y_train, cv=n_folds)
                                    eval_result['cv_results'] = cv_result

                                results[model_name] = eval_result

                                # Save model
                                model_path = f"models/{model_name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
                                scaler_path = f"models/scaler_{model_name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"

                                joblib.dump(model, model_path)
                                joblib.dump(scaler, scaler_path)

                                eval_result['model_path'] = model_path
                                eval_result['scaler_path'] = scaler_path

                                progress_bar.progress((idx + 1) / len(models))

                            st.session_state.trained_models = models
                            st.session_state.evaluation_results = results

                            status_text.empty()
                            progress_bar.empty()

                            # Success message
                            st.success(f"✅ Successfully trained {len(models)} model(s)!")
                            
                            # Training summary
                            st.balloons()
                            
                            # Display training summary in columns
                            st.markdown("##### 📊 Training Summary")
                            summary_cols = st.columns(4)
                            info = st.session_state.train_test_info

                            with summary_cols[0]:
                                st.metric("Total Samples", f"{info['total_samples']:,}")
                            with summary_cols[1]:
                                st.metric("Training Samples", f"{info['training_samples']:,}")
                            with summary_cols[2]:
                                st.metric("Testing Samples", f"{info['testing_samples']:,}")
                            with summary_cols[3]:
                                if info['generated_samples'] > 0:
                                    st.metric("Data Type", "Synthetic")
                                else:
                                    st.metric("Data Type", "Real")

                        except Exception as e:
                            st.error(f"❌ Error during training: {str(e)}")
                            import traceback
                            with st.expander("See error details"):
                                st.code(traceback.format_exc())

    # Tab 4: Model Evaluation
    with tab4:
        st.markdown('<div class="spacing-bottom"></div>', unsafe_allow_html=True)
        st.markdown('<h2 class="gradient-text">📈 Model Evaluation</h2>', unsafe_allow_html=True)
        
        if st.session_state.evaluation_results:
            results = st.session_state.evaluation_results

            # Model comparison table
            st.markdown("##### 📊 Model Comparison")
            comparison_df = compare_models(results)
            st.dataframe(
                comparison_df.style.background_gradient(subset=['Accuracy', 'Precision', 'Recall', 'F1-Score'], 
                                                      cmap='RdYlGn'),
                use_container_width=True,
                height=400
            )

            # Detailed results for each model
            st.markdown("##### 🔍 Detailed Analysis")
            
            col1, col2 = st.columns([1, 2])
            with col1:
                selected_model = st.selectbox(
                    "Select Model:",
                    list(results.keys()),
                    key="model_select"
                )
            
            if selected_model:
                result = results[selected_model]
                
                with col2:
                    # Performance metrics in cards
                    st.markdown("##### 📈 Performance Metrics")
                    metric_cols = st.columns(4)
                    
                    with metric_cols[0]:
                        st.metric("Accuracy", f"{result['accuracy']:.4f}")
                    with metric_cols[1]:
                        st.metric("Precision", f"{result['precision']:.4f}")
                    with metric_cols[2]:
                        st.metric("Recall", f"{result['recall']:.4f}")
                    with metric_cols[3]:
                        st.metric("F1-Score", f"{result['f1_score']:.4f}")

                # Cross-validation results
                if 'cv_results' in result:
                    st.markdown("##### 🔄 Cross-Validation Results")
                    cv_results = result['cv_results']
                    
                    cv_cols = st.columns(4)
                    
                    with cv_cols[0]:
                        st.metric(
                            "CV Accuracy",
                            f"{cv_results['test_accuracy']['mean']:.4f}",
                            f"±{cv_results['test_accuracy']['std']:.4f}"
                        )
                    with cv_cols[1]:
                        st.metric(
                            "CV Precision",
                            f"{cv_results['test_precision']['mean']:.4f}",
                            f"±{cv_results['test_precision']['std']:.4f}"
                        )
                    with cv_cols[2]:
                        st.metric(
                            "CV Recall",
                            f"{cv_results['test_recall']['mean']:.4f}",
                            f"±{cv_results['test_recall']['std']:.4f}"
                        )
                    with cv_cols[3]:
                        st.metric(
                            "CV F1-Score",
                            f"{cv_results['test_f1']['mean']:.4f}",
                            f"±{cv_results['test_f1']['std']:.4f}"
                        )

                # Confusion matrix
                st.markdown("##### 🎯 Confusion Matrix")
                col1, col2 = st.columns([2, 1])
                with col1:
                    # Get class names
                    if 'Class' in df.columns:
                        class_names = sorted(df['Class'].unique())
                    else:
                        class_names = None

                    fig = plot_confusion_matrix(
                        result['confusion_matrix'], class_names)
                    st.pyplot(fig)
                
                with col2:
                    st.markdown("##### 📊 Classification Report")
                    report_df = pd.DataFrame(
                        result['classification_report']).transpose()
                    st.dataframe(report_df, use_container_width=True)

                # Model files section
                st.markdown("##### 💾 Saved Files")
                
                file_cols = st.columns(2)
                with file_cols[0]:
                    st.markdown("**Model File**")
                    st.code(result.get('model_path', 'Not saved'))
                    if result.get('model_path'):
                        with open(result['model_path'], 'rb') as f:
                            st.download_button(
                                label="📥 Download Model",
                                data=f,
                                file_name=os.path.basename(result['model_path']),
                                mime="application/octet-stream",
                                use_container_width=True
                            )
                
                with file_cols[1]:
                    st.markdown("**Scaler File**")
                    st.code(result.get('scaler_path', 'Not saved'))
                    if result.get('scaler_path'):
                        with open(result['scaler_path'], 'rb') as f:
                            st.download_button(
                                label="📥 Download Scaler",
                                data=f,
                                file_name=os.path.basename(result['scaler_path']),
                                mime="application/octet-stream",
                                use_container_width=True
                            )

        else:
            # No models trained yet
            st.markdown("""
            <div style='text-align: center; padding: 4rem; background: #262730; border-radius: 15px; margin: 2rem 0;'>
                <h3 style='color: #9CA3AF; font-size: 1.5rem;'>🚀 No Models Trained Yet</h3>
                <p style='color: #6B7280; font-size: 1.1rem; margin: 1rem 0 2rem 0;'>
                    Go to the <strong style='color: #FF4B4B;'>Model Training</strong> tab to train your first model!
                </p>
                <div style='font-size: 5rem; margin: 2rem;'>🤖</div>
            </div>
            """, unsafe_allow_html=True)

else:
    # Welcome screen with enhanced design - Fixed as requested
    st.markdown("""
    <div class="welcome-section">
        <div style='text-align: center; margin-bottom: 3rem;'>
            <h1 style='font-size: 3.5rem; margin-bottom: 1rem; background: linear-gradient(90deg, #FF4B4B, #FF6B6B); 
                       -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 800;'>
                🔬 Medical Data Analysis Platform
            </h1>
            <p style='font-size: 1.3rem; color: #9CA3AF; max-width: 800px; margin: 0 auto; line-height: 1.6;'>
                An advanced platform for synthetic data generation, exploratory analysis, and machine learning model development
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature cards with better spacing
    st.markdown('<div class="spacing-bottom"></div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <div style='font-size: 3rem; margin-bottom: 1.5rem; text-align: center;'>📊</div>
            <h3 style='color: white; text-align: center; margin-bottom: 1rem;'>Data Generation</h3>
            <p style='color: #9CA3AF; line-height: 1.6;'>
                Create custom synthetic datasets with configurable features, classes, and distributions tailored for medical research.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card" style='border-left-color: #3B82F6;'>
            <div style='font-size: 3rem; margin-bottom: 1.5rem; text-align: center;'>🔍</div>
            <h3 style='color: white; text-align: center; margin-bottom: 1rem;'>Exploratory Analysis</h3>
            <p style='color: #9CA3AF; line-height: 1.6;'>
                Comprehensive statistical analysis, interactive visualization, and correlation studies with advanced plotting capabilities.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card" style='border-left-color: #10B981;'>
            <div style='font-size: 3rem; margin-bottom: 1.5rem; text-align: center;'>🤖</div>
            <h3 style='color: white; text-align: center; margin-bottom: 1rem;'>ML Modeling</h3>
            <p style='color: #9CA3AF; line-height: 1.6;'>
                Train, evaluate, and compare multiple machine learning algorithms with cross-validation and hyperparameter tuning.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Get Started section - FIXED: Using proper Streamlit components instead of raw HTML
    st.markdown("""
    <div style='background: linear-gradient(135deg, #262730 0%, #1F2937 100%); 
                padding: 3rem; 
                border-radius: 20px; 
                margin-top: 3rem;
                border: 2px solid #374151;'>
        <h2 style='color: white; text-align: center; margin-bottom: 1.5rem; font-size: 2rem;'>🚀 Get Started</h2>
        <p style='color: #9CA3AF; text-align: center; margin-bottom: 2.5rem; font-size: 1.1rem; line-height: 1.6;'>
            Choose your preferred data source and start exploring the power of medical data analysis.
            Upload your own dataset or generate synthetic data for research and experimentation.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Option cards using Streamlit columns and containers
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        with st.container():
            st.markdown("""
            <div class="option-card">
                <div style='font-size: 2.5rem; margin-bottom: 1rem;'>📁</div>
                <h4 style='color: white; margin-bottom: 0.8rem; font-size: 1.3rem;'>Upload Dataset</h4>
                <p style='color: #9CA3AF; font-size: 1rem; margin: 0; line-height: 1.5;'>
                    Use your own CSV data for analysis. Perfect for existing medical datasets and research projects.
                </p>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        with st.container():
            st.markdown("""
            <div class="option-card">
                <div style='font-size: 2.5rem; margin-bottom: 1rem;'>⚡</div>
                <h4 style='color: white; margin-bottom: 0.8rem; font-size: 1.3rem;'>Generate Data</h4>
                <p style='color: #9CA3AF; font-size: 1rem; margin: 0; line-height: 1.5;'>
                    Create synthetic medical data with customizable parameters. Ideal for testing and simulation.
                </p>
            </div>
            """, unsafe_allow_html=True)
    
    # Instruction section
    st.markdown("""
    <div style='text-align: center; padding-top: 2.5rem; margin-top: 2.5rem; border-top: 1px solid #4B5563;'>
        <p style='color: #D1D5DB; font-size: 1.2rem; margin-bottom: 1rem; font-weight: 500;'>
            👈 <strong>Select an option from the sidebar to begin your analysis</strong>
        </p>
        <p style='color: #9CA3AF; font-size: 1rem; line-height: 1.5;'>
            Configure your data source, set parameters, and start exploring immediately
        </p>
    </div>
    """, unsafe_allow_html=True)