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

# Create models directory if it doesn't exist
os.makedirs("models", exist_ok=True)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'trained_models' not in st.session_state:
    st.session_state.trained_models = {}
if 'evaluation_results' not in st.session_state:
    st.session_state.evaluation_results = {}

# Main title
st.title("🔬 Medical Synthetic Data Analysis")
st.markdown(
    "### Machine Learning Platform for Data Generation, Analysis, and Classification")

# Sidebar configuration
with st.sidebar:
    st.header("Configuration")

    # Data Source Selection
    st.subheader(" Data Source")
    data_source = st.radio(
        "Choose data source:",
        ["Generate Synthetic Data", "Upload Dataset"],
        key="data_source"
    )

    if data_source == "Upload Dataset":
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])

        if uploaded_file is not None:
            try:
                st.session_state.data = pd.read_csv(uploaded_file)
                st.success(f"Loaded {len(st.session_state.data)} rows")

                # Target Column Selection
                st.subheader("Target Column")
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

                    # Show class distribution
                    class_counts = st.session_state.data[target_column_upload].value_counts(
                    )
                    st.write(
                        f"**Classes found:** {', '.join(map(str, class_counts.index.tolist()))}")
                else:
                    st.warning(
                        "⚠️ No categorical columns found. Please ensure your CSV has a target class column.")

                # Test Size Configuration
                st.subheader("Train-Test Split")
                test_size_upload = st.slider(
                    "Test Size (%)",
                    min_value=10,
                    max_value=50,
                    value=20,
                    step=5,
                    key="upload_test_size"
                ) / 100
                # st.session_state.upload_test_size = test_size_upload

                # Display split information
                total_samples = len(st.session_state.data)
                test_samples = int(total_samples * test_size_upload)
                train_samples = total_samples - test_samples

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Samples", total_samples)
                with col2:
                    st.metric("Training Samples", train_samples)
                with col3:
                    st.metric("Testing Samples", test_samples)

            except Exception as e:
                st.error(f"Error loading file: {str(e)}")

    else:  # Generate Synthetic Data
        st.subheader("Feature Configuration")

        # Feature and class input
        features_input = st.text_area(
            "Features (comma-separated)",
            value="Age, Blood_Pressure, Glucose_Level, BMI",
            help="Enter feature names separated by commas"
        )

        classes_input = st.text_area(
            "Classes (comma-separated)",
            value="Low_Risk, Medium_Risk, High_Risk",
            help="Enter class names separated by commas"
        )

        features = [f.strip() for f in features_input.split(',') if f.strip()]
        classes = [c.strip() for c in classes_input.split(',') if c.strip()]

        # Class-specific settings
        st.subheader("Class-Specific Settings")

        class_params = {}

        for class_name in classes:
            with st.expander(f"{class_name} Settings"):
                use_custom = st.checkbox(
                    f"Set specific values for {class_name}",
                    key=f"custom_{class_name}"
                )

                if use_custom:
                    class_params[class_name] = {}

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

        # Cross-validation settings
        st.subheader("📈 Cross-Validation Configuration")
        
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
        st.subheader("🔧 Data Preprocessing")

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
        st.subheader("Performance vs Speed Trade-off")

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

        # Model Hyperparameters
        st.subheader("Model Hyperparameters")

        max_iter = st.number_input(
            "Max Iterations (Iterative Models)",
            min_value=100,
            max_value=10000,
            value=mode_params[training_mode]["max_iter"],
            step=100,
            help="Maximum number of iterations for models like SVC, MLP, Linear SVC"
        )

        # Sample Size & Train/Test Split Configuration
        st.subheader("📊 Sample Size & Train/Test Split Configuration")
        
        # Sync number of samples with max_iter
        n_samples = max_iter
        # st.info(f"ℹ️ Number of samples automatically set to match Max Iterations: **{n_samples:,}**")
        
        # Test Size slider
        test_size_percent = st.slider(
            "Test Size",
            min_value=10,
            max_value=50,
            value=30,
            step=5,
            help="Percentage of data used for testing"
        )
        
        # Calculate train/test split
        test_size = test_size_percent / 100
        train_percent = 100 - test_size_percent
        test_samples = int(n_samples * test_size)
        train_samples = n_samples - test_samples
        
        # Display the split information
        st.markdown(f"**Test: {test_size_percent}% / Train: {train_percent}%**")
        
        # Display calculated sample counts
        split_col1, split_col2 = st.columns(2)
        with split_col1:
            st.metric("Training Samples", f"{train_samples:,}", 
                     delta=f"{train_percent}%", delta_color="normal")
        with split_col2:
            st.metric("Testing Samples", f"{test_samples:,}", 
                     delta=f"{test_size_percent}%", delta_color="normal")
        
        st.divider()

        n_estimators = st.number_input(
            "Number of Estimators (Ensemble Models)",
            min_value=10,
            max_value=1000,
            value=mode_params[training_mode]["n_estimators"],
            step=10,
            help="Number of trees/estimators for Random Forest, Extra Trees, AdaBoost"
        )

        # Generate button
        if st.button("🚀 Generate Data and Train Models", type="primary", use_container_width=True):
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
                        f"Generated {n_samples} samples successfully!")
                except Exception as e:
                    st.error(f"Error generating data: {str(e)}")

# Main content area
if st.session_state.data is not None:
    df = st.session_state.data

    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "Data Overview",
        "Exploratory Analysis",
        "Model Training",
        "Model Evaluation"
    ])

    # Tab 1: Data Overview
    with tab1:
        st.header("Data Overview")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Samples", len(df))

        with col2:
            st.metric("Features", len(df.columns) - 1)

        with col3:
            if 'Class' in df.columns:
                st.metric("Classes", df['Class'].nunique())
            else:
                target_col = df.select_dtypes(include=['object']).columns[0] if len(
                    df.select_dtypes(include=['object']).columns) > 0 else None
                if target_col:
                    st.metric("Classes", df[target_col].nunique())

        with col4:
            st.metric("Missing Values", df.isnull().sum().sum())

        # Additional metrics row for uploaded datasets
        if data_source == "Upload Dataset" and 'upload_test_size' in st.session_state:
            st.divider()
            st.subheader("Data Split Information")

            total_samples = len(df)
            test_samples = int(
                total_samples * st.session_state.upload_test_size)
            train_samples = total_samples - test_samples

            metric_cols = st.columns(4)

            with metric_cols[0]:
                st.metric("Total Samples", total_samples)

            with metric_cols[1]:
                st.metric("Training Samples", f"{train_samples}",
                          f"{(train_samples/total_samples*100):.1f}%")

            with metric_cols[2]:
                st.metric("Testing Samples", f"{test_samples}",
                          f"{(test_samples/total_samples*100):.1f}%")

            with metric_cols[3]:
                # For uploaded data, this shows original data count
                st.metric("Generated Data Samples",
                          "N/A" if data_source == "Upload Dataset" else total_samples)

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        st.subheader("Statistical Summary")
        st.dataframe(generate_summary_statistics(df), use_container_width=True)

        # Download button
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Dataset (CSV)",
            data=csv,
            file_name=f"synthetic_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

    # Tab 2: Exploratory Analysis
    with tab2:
        st.header("Exploratory Data Analysis")

        # Class distribution
        if 'Class' in df.columns:
            st.subheader("Class Distribution")
            fig = plot_class_distribution(df, 'Class')
            if fig:
                st.plotly_chart(fig, use_container_width=True)

        # Feature distributions
        st.subheader("Feature Distributions")
        numerical_features = df.select_dtypes(
            include=[np.number]).columns.tolist()

        if numerical_features:
            fig = plot_distributions(df, numerical_features)
            st.pyplot(fig)

        # Correlation matrix
        st.subheader("Correlation Matrix")
        fig = plot_correlations(df)
        st.pyplot(fig)

        # Feature by class
        if 'Class' in df.columns and numerical_features:
            st.subheader("Feature Distribution by Class")

            selected_feature = st.selectbox(
                "Select feature to visualize:",
                numerical_features
            )

            fig = plot_feature_by_class(df, selected_feature, 'Class')
            if fig:
                st.plotly_chart(fig, use_container_width=True)

        # Feature Visualization (2D and 3D)
        if 'Class' in df.columns and len(numerical_features) >= 2:
            st.subheader("Feature Visualization")
            
            # Create columns for plot type selection
            plot_col1, plot_col2 = st.columns([1, 3])
            
            with plot_col1:
                st.markdown("**Select plot type**")
                plot_type = st.radio(
                    "Select plot type",
                    options=["2D Plot", "3D Plot"],
                    key="plot_type_radio",
                    label_visibility="collapsed"
                )
            
            with plot_col2:
                if plot_type == "2D Plot":
                    # 2D Plot Controls
                    st.markdown("**Select features**")
                    feat_col1, feat_col2 = st.columns(2)
                    
                    with feat_col1:
                        x_feature_2d = st.selectbox(
                            "Select X-axis feature",
                            numerical_features,
                            key="x_feature_2d"
                        )
                    
                    with feat_col2:
                        # Filter out the selected X feature from Y options
                        y_options_2d = [f for f in numerical_features if f != x_feature_2d]
                        if y_options_2d:
                            y_feature_2d = st.selectbox(
                                "Select Y-axis feature",
                                y_options_2d,
                                key="y_feature_2d"
                            )
                        else:
                            y_feature_2d = numerical_features[0]
                    
                    # Plot 2D visualization
                    if x_feature_2d and y_feature_2d:
                        fig_2d = plot_2d_features(df, x_feature_2d, y_feature_2d, 'Class')
                        if fig_2d:
                            st.plotly_chart(fig_2d, use_container_width=True)
                        else:
                            st.warning("Plotly is required for 2D visualization. Please install plotly.")
                
                elif plot_type == "3D Plot" and len(numerical_features) >= 3:
                    # 3D Plot Controls
                    st.markdown("**Select features**")
                    feat_col1, feat_col2, feat_col3 = st.columns(3)
                    
                    with feat_col1:
                        x_feature_3d = st.selectbox(
                            "Select X-axis feature",
                            numerical_features,
                            key="x_feature_3d"
                        )
                    
                    with feat_col2:
                        # Filter out selected X feature
                        y_options_3d = [f for f in numerical_features if f != x_feature_3d]
                        if y_options_3d:
                            y_feature_3d = st.selectbox(
                                "Select Y-axis feature",
                                y_options_3d,
                                key="y_feature_3d"
                            )
                        else:
                            y_feature_3d = numerical_features[0]
                    
                    with feat_col3:
                        # Filter out both X and Y features
                        z_options_3d = [f for f in numerical_features if f not in [x_feature_3d, y_feature_3d]]
                        if z_options_3d:
                            z_feature_3d = st.selectbox(
                                "Select Z-axis feature",
                                z_options_3d,
                                key="z_feature_3d"
                            )
                        else:
                            z_feature_3d = numerical_features[0]
                    
                    # Plot 3D visualization
                    if x_feature_3d and y_feature_3d and z_feature_3d:
                        fig_3d = plot_3d_features(df, x_feature_3d, y_feature_3d, z_feature_3d, 'Class')
                        if fig_3d:
                            st.plotly_chart(fig_3d, use_container_width=True)
                        else:
                            st.warning("Plotly is required for 3D visualization. Please install plotly.")
                
                elif plot_type == "3D Plot" and len(numerical_features) < 3:
                    st.warning("⚠️ 3D visualization requires at least 3 numerical features. Please add more features to your dataset.")

    # Tab 3: Model Training
    with tab3:
        st.header("Model Training")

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

        # Display dataset information
        st.info(
            f"Target Column: **{target_column}** | Classes: **{df[target_column].nunique()}**")

        # Show data split metrics
        actual_test_size = st.session_state.get(
            'upload_test_size', test_size if data_source == "Generate Synthetic Data" else 0.2)
        total_count = len(df)
        test_count = int(total_count * actual_test_size)
        train_count = total_count - test_count

        metric_row = st.columns(4)
        with metric_row[0]:
            st.metric("Total Samples", total_count)
        with metric_row[1]:
            st.metric("Training Samples", train_count)
        with metric_row[2]:
            st.metric("Testing Samples", test_count)
        with metric_row[3]:
            if data_source == "Generate Synthetic Data":
                st.metric("Generated Data Samples", total_count)
            else:
                st.metric("Uploaded Data", "✓")

        # Algorithm selection
        st.subheader("Select Algorithms")

        all_algorithms = list(get_all_algorithms().keys())

        col1, col2 = st.columns(2)

        with col1:
            selected_algorithms = st.multiselect(
                "Choose algorithms to train:",
                all_algorithms,
                default=["Random Forest Classifier", "Gaussian Naive Bayes"]
            )

        with col2:
            if selected_algorithms:
                st.info(f"{len(selected_algorithms)} algorithm(s) selected")

        # Train button
        if st.button("Train Models", type="primary", use_container_width=True):
            if not selected_algorithms:
                st.warning("Please select at least one algorithm.")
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

                        st.success(
                            f"Successfully trained {len(models)} model(s)!")

                        # Display training summary
                        st.subheader("Training Summary")
                        summary_cols = st.columns(4)

                        info = st.session_state.train_test_info

                        with summary_cols[0]:
                            st.metric("Total Samples", info['total_samples'])
                        with summary_cols[1]:
                            st.metric("Training Samples",
                                      info['training_samples'])
                        with summary_cols[2]:
                            st.metric("Testing Samples",
                                      info['testing_samples'])
                        with summary_cols[3]:
                            if info['generated_samples'] > 0:
                                st.metric("Generated Data Samples",
                                          info['generated_samples'])
                            else:
                                st.metric("Data Source", "Uploaded CSV")

                    except Exception as e:
                        st.error(f"Error during training: {str(e)}")
                        import traceback
                        st.code(traceback.format_exc())

    # Tab 4: Model Evaluation
    with tab4:
        st.header("Model Evaluation")

        if st.session_state.evaluation_results:
            results = st.session_state.evaluation_results

            # Model comparison table
            st.subheader("Model Comparison")
            comparison_df = compare_models(results)
            st.dataframe(comparison_df, use_container_width=True)

            # Detailed results for each model
            st.subheader("Detailed Results")

            selected_model = st.selectbox(
                "Select model for detailed analysis:",
                list(results.keys())
            )

            if selected_model:
                result = results[selected_model]

                # Metrics
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Accuracy", f"{result['accuracy']:.4f}")

                with col2:
                    st.metric("Precision", f"{result['precision']:.4f}")

                with col3:
                    st.metric("Recall", f"{result['recall']:.4f}")

                with col4:
                    st.metric("F1-Score", f"{result['f1_score']:.4f}")

                # Cross-validation results
                if 'cv_results' in result:
                    st.subheader("Cross-Validation Results")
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
                st.subheader("Confusion Matrix")

                # Get class names
                if 'Class' in df.columns:
                    class_names = sorted(df['Class'].unique())
                else:
                    class_names = None

                fig = plot_confusion_matrix(
                    result['confusion_matrix'], class_names)
                st.pyplot(fig)

                # Classification report
                st.subheader("Classification Report")
                report_df = pd.DataFrame(
                    result['classification_report']).transpose()
                st.dataframe(report_df, use_container_width=True)

                # Model files
                st.subheader("Saved Model Files")

                col1, col2 = st.columns(2)

                with col1:
                    st.code(result.get('model_path', 'Not saved'))

                with col2:
                    st.code(result.get('scaler_path', 'Not saved'))

        else:
            st.info(
                "👆 Train models in the 'Model Training' tab to see evaluation results.")

else:
    # Welcome screen
    st.info(
        "👈 Configure and generate data using the sidebar, or upload your own dataset.")

    st.markdown("""
    ## Welcome to Medical Synthetic Data Analysis Platform
    
    This platform allows you to:
    
    1. **Generate Custom Synthetic Data**
       - Define features and classes
       - Configure class-specific distributions
       - Set sample sizes and parameters
    
    2. **Upload Your Own Datasets**
       - Support for CSV files
       - Automatic data type detection
    
    3. **Perform Exploratory Data Analysis**
       - Statistical summaries
       - Distribution visualizations
       - Correlation analysis
    
    4. **Train Multiple ML Models**
       - 10+ classification algorithms
       - Cross-validation support
       - Hyperparameter configuration
    
    5. **Evaluate and Compare Models**
       - Comprehensive metrics
       - Confusion matrices
       - Model comparison tables
    
    ### Get Started
    
    Use the sidebar to configure your data source and start analyzing!
    """)
