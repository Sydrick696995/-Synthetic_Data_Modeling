"""
Streamlit Application for Synthetic Data Modeling
Interactive interface for data generation, EDA, modeling, and evaluation.
"""

import streamlit as st
import pandas as pd
import numpy as np
from src.data_generation import generate_synthetic_data, add_correlation, get_data_properties
from src.data_loader import (
    load_csv,
    validate_csv,
    prepare_data_from_csv,
    get_numeric_columns,
    get_csv_info
)
from src.eda import (
    plot_distributions,
    plot_correlation_heatmap,
    plot_feature_target_relationships,
    generate_summary_statistics
)
from src.modeling import RegressionModel
from src.evaluation import (
    calculate_metrics,
    plot_predictions,
    plot_residuals,
    compare_distributions
)
from src.classification_generator import (
    generate_classification_dataset,
    get_default_class_config,
    apply_imbalance_handling
)
from src.classification_modeling import ClassificationModel, ALGORITHM_INFO
from src.demo_datasets import get_demo_dataset, get_dataset_descriptions
from src.algorithm_demo import run_demo, compare_on_dataset, visualize_decision_boundary
from src.model_utils import (
    save_model,
    save_scaler,
    load_model,
    load_scaler,
    make_prediction,
    generate_random_values
)


def main():
    """Main Streamlit application."""

    st.set_page_config(
        page_title="Synthetic Data Modeling",
        page_icon="📊",
        layout="wide"
    )

    st.title("🔬 Synthetic Data Modeling & Simulation")

    # Main navigation tabs
    main_tab1, main_tab2, main_tab3 = st.tabs([
        "🏠 Home",
        "🎓 Algorithm Education",
        "🤖 Model Implementation"
    ])

    # Tab 1: Home - Data Generation and Analysis
    with main_tab1:
        st.markdown("""
        This application demonstrates modeling and simulation using synthetic or custom data.
        Explore data generation, EDA, model training, and evaluation interactively.
        """)

        # Sidebar controls
        st.sidebar.header("⚙️ Configuration")

        # Data source selection
        st.sidebar.subheader("📂 Data Source")
        data_source = st.sidebar.radio(
            "Choose data source:",
            ["Generate Synthetic Data", "Upload CSV File",
                "Generate Classification Data"],
            help="Select whether to generate synthetic data or upload your own CSV file"
        )

        X = None
        y = None
        data_ready = False
        task_type = 'regression'  # Track task type

        # Handle different data sources
        if data_source == "Generate Classification Data":
            task_type = 'classification'

            st.sidebar.subheader("Feature Configuration")
            features_input = st.sidebar.text_area(
                "Features (comma-separated)",
                "length (mm), width (mm), density (g/cm³), pH"
            )
            features = [f.strip() for f in features_input.split(',')]

            classes_input = st.sidebar.text_area(
                "Classes (comma-separated)",
                "Ampalaya, Banana, Cabbage, Carrot, Cassava"
            )
            classes = [c.strip() for c in classes_input.split(',')]

            st.sidebar.subheader("Class-Specific Settings")
            class_configs = {}

            for class_name in classes:
                with st.sidebar.expander(f"{class_name} Settings"):
                    use_custom = st.checkbox(
                        f"Set specific values", key=f"custom_{class_name}")

                    if use_custom:
                        class_config = {}
                        for feature in features:
                            st.write(f"**{feature}**")
                            col1, col2 = st.columns(2)
                            mean = col1.number_input(
                                "Mean",
                                value=100.0,
                                key=f"{class_name}_{feature}_mean"
                            )
                            std = col2.number_input(
                                "Std Dev",
                                value=10.0,
                                min_value=0.1,
                                key=f"{class_name}_{feature}_std"
                            )
                            class_config[feature] = {'mean': mean, 'std': std}
                        class_configs[class_name] = class_config
                    else:
                        class_configs[class_name] = get_default_class_config(
                            features)

            st.sidebar.subheader("Dataset Configuration")
            n_samples = st.sidebar.number_input(
                "Number of Samples per Class", 10, 50000, 100, 10)
            test_size = st.sidebar.slider("Test Size (%)", 10, 50, 20, 5) / 100

            # Cross-validation
            use_cv = st.sidebar.checkbox("Enable K-Fold Cross-Validation")
            cv_folds = None
            if use_cv:
                cv_folds = st.sidebar.slider("Number of Folds (K)", 2, 10, 5)

            random_state = st.sidebar.number_input(
                "Random Seed", 0, 10000, 42, 1)

            # Data preprocessing
            st.sidebar.subheader("Data Preprocessing")
            scaler_type = st.sidebar.selectbox(
                "Feature Scaling Method",
                ["Standard Scaler", "Min-Max Scaler",
                    "Robust Scaler", "Max-Abs Scaler"]
            )
            stratified = st.sidebar.checkbox(
                "Stratified Train-Test Split", value=True)

            imbalance_method = st.sidebar.selectbox(
                "Class Imbalance Handling",
                ["None", "SMOTE Oversampling", "Random Undersampling"]
            )

            # Performance settings
            training_mode = st.sidebar.select_slider(
                "Training Mode",
                options=["Fast", "Balanced", "Thorough"]
            )

            mode_params = {
                'Fast': {'max_iter': 100, 'n_estimators': 50},
                'Balanced': {'max_iter': 500, 'n_estimators': 100},
                'Thorough': {'max_iter': 1000, 'n_estimators': 200}
            }

            # Generate button
            generate_button = st.sidebar.button(
                "🔄 Generate Data & Configure", type="primary")

            if generate_button or st.session_state.get('classification_generated', False):
                st.session_state.classification_generated = True

                with st.spinner("Generating classification data..."):
                    X, y = generate_classification_dataset(
                        classes=classes,
                        features=features,
                        class_configs=class_configs,
                        n_samples_per_class=n_samples,
                        random_state=random_state
                    )

                    # Apply imbalance handling
                    if imbalance_method == "Random Undersampling":
                        X, y = apply_imbalance_handling(
                            X, y, 'undersample', random_state)
                    elif imbalance_method == "SMOTE Oversampling":
                        X, y = apply_imbalance_handling(
                            X, y, 'oversample', random_state)

                data_ready = True
                st.session_state.data_source = 'classification'
                st.session_state.test_size = test_size
                st.session_state.random_state = random_state
                st.session_state.scaler_type = scaler_type
                st.session_state.stratified = stratified
                st.session_state.cv_folds = cv_folds
                st.session_state.training_mode = training_mode
                st.session_state.classes = classes
                st.session_state.X = X
                st.session_state.y = y
                st.session_state.mode_params = mode_params

        elif data_source == "Upload CSV File":
            st.sidebar.subheader("Upload Dataset")
            uploaded_file = st.sidebar.file_uploader(
                "Choose a CSV file",
                type=['csv'],
                help="Upload a CSV file with numeric features and a target column"
            )

            if uploaded_file is not None:
                # Load CSV
                df = load_csv(uploaded_file)

                if df is not None:
                    # Validate CSV
                    is_valid, message = validate_csv(df)

                    if is_valid:
                        st.sidebar.success(f"✅ {message}")

                        # Show CSV info
                        csv_info = get_csv_info(df)
                        st.sidebar.info(f"""
                        **Dataset Info:**
                        - Rows: {csv_info['rows']}
                        - Columns: {csv_info['columns']}
                        - Numeric Columns: {csv_info['numeric_columns']}
                        - Missing Values: {csv_info['missing_values']}
                        """)

                        # Select target column
                        numeric_cols = get_numeric_columns(df)
                        target_column = st.sidebar.selectbox(
                            "Select Target Column",
                            numeric_cols,
                            help="Choose the column to predict"
                        )

                        # Model parameters
                        st.sidebar.subheader("Model Configuration")
                        test_size = st.sidebar.slider(
                            "Test Size", 0.1, 0.4, 0.2, 0.05)
                        n_simulations = st.sidebar.slider(
                            "Number of Simulations", 100, 5000, 1000, 100)
                        random_state = st.sidebar.number_input(
                            "Random State", 0, 1000, 42, 1)

                        # Process button
                        process_button = st.sidebar.button(
                            "🔄 Process Data & Train Model", type="primary")

                        if process_button or st.session_state.get('csv_processed', False):
                            st.session_state.csv_processed = True
                            X, y = prepare_data_from_csv(df, target_column)
                            data_ready = True
                            st.session_state.data_source = 'csv'
                            st.session_state.test_size = test_size
                            st.session_state.n_simulations = n_simulations
                            st.session_state.random_state = random_state
                    else:
                        st.sidebar.error(f"❌ {message}")

        else:  # Generate Synthetic Data
            # Data generation parameters
            st.sidebar.subheader("Data Generation")
            n_samples = st.sidebar.slider(
                "Number of Samples", 100, 5000, 1000, 100)
            n_features = st.sidebar.slider("Number of Features", 2, 5, 3, 1)
            noise_level = st.sidebar.slider(
                "Noise Level", 0.0, 50.0, 10.0, 1.0)
            add_corr = st.sidebar.checkbox(
                "Add Correlated Feature", value=True)

            # Model parameters
            st.sidebar.subheader("Model Configuration")
            test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
            n_simulations = st.sidebar.slider(
                "Number of Simulations", 100, 5000, 1000, 100)
            random_state = st.sidebar.number_input(
                "Random State", 0, 1000, 42, 1)

            # Generate button
            generate_button = st.sidebar.button(
                "🔄 Generate Data & Train Model", type="primary")

            if generate_button or st.session_state.get('data_generated', False):
                st.session_state.data_generated = True

                # Generate data
                with st.spinner("Generating synthetic data..."):
                    X, y = generate_synthetic_data(
                        n_samples=n_samples,
                        n_features=n_features,
                        noise_level=noise_level,
                        random_state=random_state
                    )

                    if add_corr:
                        X = add_correlation(X, random_state=random_state)

                data_ready = True
                st.session_state.data_source = 'synthetic'
                st.session_state.test_size = test_size
                st.session_state.n_simulations = n_simulations
                st.session_state.random_state = random_state

        # Process data if ready
        if data_ready and X is not None and y is not None:
            if task_type == 'classification':
                # Classification workflow
                tab1, tab2 = st.tabs([
                    "📋 Data Overview",
                    "📊 EDA"
                ])

                # Tab 1: Data Overview
                with tab1:
                    st.header("Classification Data Overview")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Total Samples", len(X))
                    col2.metric("Features", len(X.columns))
                    col3.metric("Classes", len(y.unique()))

                    st.subheader("Class Distribution")
                    class_counts = y.value_counts()
                    st.bar_chart(class_counts)

                    st.subheader("Sample Data")
                    data_preview = pd.concat([X, y], axis=1)
                    st.dataframe(data_preview.head(
                        20), use_container_width=True)

                    st.subheader("Summary Statistics by Class")
                    for class_name in y.unique():
                        with st.expander(f"{class_name} Statistics"):
                            class_data = X[y == class_name]
                            st.dataframe(class_data.describe(),
                                         use_container_width=True)

                # Tab 2: EDA (reuse existing EDA functions)
                with tab2:
                    st.header("Exploratory Data Analysis")

                    st.subheader("Feature Distributions by Class")
                    # Custom plot for classification
                    import matplotlib.pyplot as plt
                    import seaborn as sns

                    n_features = len(X.columns)
                    fig, axes = plt.subplots(
                        (n_features + 2) // 3, 3, figsize=(15, n_features * 2))
                    axes = axes.flatten()

                    for i, col in enumerate(X.columns):
                        for class_name in y.unique():
                            axes[i].hist(X[y == class_name][col],
                                         alpha=0.5, label=class_name, bins=20)
                        axes[i].set_title(f'{col} Distribution')
                        axes[i].set_xlabel(col)
                        axes[i].legend()

                    for i in range(n_features, len(axes)):
                        axes[i].axis('off')

                    plt.tight_layout()
                    st.pyplot(fig)

                    st.subheader("Correlation Heatmap")
                    fig_corr = plot_correlation_heatmap(X)
                    st.pyplot(fig_corr)

            else:
                # Regression workflow (existing code)
                # Create tabs
                tab1, tab2, tab3, tab4, tab5 = st.tabs([
                    "📋 Data Overview",
                    "📊 EDA",
                    "🤖 Modeling",
                    "📈 Evaluation",
                    "🎯 Simulation"
                ])

                # Tab 1: Data Overview
                with tab1:
                    st.header("Data Overview")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Samples", len(X))
                    col2.metric("Features", len(X.columns))
                    if st.session_state.get('data_source') == 'synthetic':
                        col3.metric("Noise Level", f"{noise_level:.1f}")
                    else:
                        col3.metric("Data Source", "Custom CSV")

                    st.subheader("Sample Data")
                    data_preview = pd.concat([X, y], axis=1)
                    st.dataframe(data_preview.head(
                        10), use_container_width=True)

                    st.subheader("Summary Statistics")
                    summary_stats = generate_summary_statistics(X, y)
                    st.dataframe(summary_stats, use_container_width=True)

                    if st.session_state.get('data_source') == 'synthetic':
                        st.subheader("Known Data Properties")
                        properties = get_data_properties(X, y)
                        st.json(properties)

                # Tab 2: EDA
                with tab2:
                    st.header("Exploratory Data Analysis")

                    st.subheader("Feature Distributions")
                    fig_dist = plot_distributions(X, y)
                    st.pyplot(fig_dist)

                    st.subheader("Correlation Heatmap")
                    fig_corr = plot_correlation_heatmap(X)
                    st.pyplot(fig_corr)

                    st.subheader("Feature-Target Relationships")
                    fig_rel = plot_feature_target_relationships(X, y)
                    st.pyplot(fig_rel)

                # Tab 3: Modeling
                with tab3:
                    st.header("Model Training")

                    with st.spinner("Training model..."):
                        model = RegressionModel(
                            test_size=st.session_state.test_size,
                            random_state=st.session_state.random_state
                        )
                        model.fit(X, y)

                    st.success("✅ Model trained successfully!")

                    st.subheader("Model Coefficients")
                    coeffs = model.get_coefficients()
                    coeffs_df = pd.DataFrame(list(coeffs.items()), columns=[
                        'Parameter', 'Value'])
                    st.dataframe(coeffs_df, use_container_width=True)

                    st.subheader("Training/Test Split Information")
                    col1, col2 = st.columns(2)
                    col1.metric("Training Samples", len(model.X_train))
                    col2.metric("Test Samples", len(model.X_test))

                    # Store model in session state
                    st.session_state.model = model

                # Tab 4: Evaluation
                with tab4:
                    st.header("Model Evaluation")

                    if 'model' in st.session_state:
                        model = st.session_state.model

                        # Make predictions
                        y_train_pred = model.predict(model.X_train)
                        y_test_pred = model.predict(model.X_test)

                        # Calculate metrics
                        st.subheader("Performance Metrics")
                        col1, col2 = st.columns(2)

                        with col1:
                            st.write("**Training Set**")
                            train_metrics = calculate_metrics(
                                model.y_train, y_train_pred)
                            for metric, value in train_metrics.items():
                                st.metric(metric, f"{value:.4f}")

                        with col2:
                            st.write("**Test Set**")
                            test_metrics = calculate_metrics(
                                model.y_test, y_test_pred)
                            for metric, value in test_metrics.items():
                                st.metric(metric, f"{value:.4f}")

                        # Prediction plots
                        st.subheader("Actual vs Predicted Values")
                        col1, col2 = st.columns(2)

                        with col1:
                            fig_train = plot_predictions(
                                model.y_train.values,
                                y_train_pred,
                                "Training Set: Actual vs Predicted"
                            )
                            st.pyplot(fig_train)

                        with col2:
                            fig_test = plot_predictions(
                                model.y_test.values,
                                y_test_pred,
                                "Test Set: Actual vs Predicted"
                            )
                            st.pyplot(fig_test)

                        # Residual analysis
                        st.subheader("Residual Analysis")
                        fig_residuals = plot_residuals(
                            model.y_test.values, y_test_pred)
                        st.pyplot(fig_residuals)
                    else:
                        st.warning(
                            "Please train the model first (go to Modeling tab)")

                # Tab 5: Simulation
                with tab5:
                    st.header("Outcome Simulation")

                    if 'model' in st.session_state:
                        model = st.session_state.model

                        st.markdown(f"""
                        Generating **{st.session_state.n_simulations}** simulated outcomes using the trained model.
                        The simulated data follows the same distribution as the training data.
                        """)

                        with st.spinner("Running simulations..."):
                            simulated_outcomes = model.simulate_outcomes(
                                n_simulations=st.session_state.n_simulations)

                        st.subheader("Simulation Results")
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Simulated Mean",
                                    f"{simulated_outcomes.mean():.2f}")
                        col2.metric("Simulated Std",
                                    f"{simulated_outcomes.std():.2f}")
                        col3.metric("Original Target Std", f"{y.std():.2f}")

                        st.subheader("Distribution Comparison")
                        fig_comp = compare_distributions(
                            y.values,
                            simulated_outcomes,
                            "Original Target",
                            "Simulated Outcomes"
                        )
                        st.pyplot(fig_comp)

                        st.subheader("Statistical Comparison")
                        comparison_df = pd.DataFrame({
                            'Metric': ['Mean', 'Std Dev', 'Min', 'Max', '25th Percentile', '75th Percentile'],
                            'Original': [
                                y.mean(), y.std(), y.min(), y.max(),
                                y.quantile(0.25), y.quantile(0.75)
                            ],
                            'Simulated': [
                                simulated_outcomes.mean(),
                                simulated_outcomes.std(),
                                simulated_outcomes.min(),
                                simulated_outcomes.max(),
                                np.percentile(simulated_outcomes, 25),
                                np.percentile(simulated_outcomes, 75)
                            ]
                        })
                        comparison_df['Difference'] = comparison_df['Simulated'] - \
                            comparison_df['Original']
                        st.dataframe(comparison_df, use_container_width=True)
                    else:
                        st.warning(
                            "Please train the model first (go to Modeling tab)")

        else:
            st.info(
                "👈 Choose a data source in the sidebar and configure parameters to begin!")

            st.markdown("""
            ### About This Project
            
            This application demonstrates:
            - **Synthetic Data Generation**: Create datasets with known properties
            - **Custom Data Upload**: Upload your own CSV files for analysis
            - **Classification Data Generation**: Create custom classification datasets
            - **Exploratory Data Analysis**: Visualize and understand data characteristics
            - **Machine Learning Modeling**: Train models on synthetic or custom data
            - **Model Evaluation**: Assess performance using multiple metrics
            - **Outcome Simulation**: Generate predictions and compare with original data
            
            ### How to Use
            
            #### Option 1: Synthetic Data (Regression)
            1. Select "Generate Synthetic Data"
            2. Adjust parameters in the sidebar
            3. Click "Generate Data & Train Model"
            4. Explore different tabs to see results
            
            #### Option 2: Upload CSV
            1. Select "Upload CSV File"
            2. Upload a CSV file with numeric columns
            3. Select the target column to predict
            4. Click "Process Data & Train Model"
            5. Explore analysis and results
            
            #### Option 3: Classification Data
            1. Select "Generate Classification Data"
            2. Configure features and classes
            3. Set class-specific parameters
            4. Click "Generate Data & Configure"
            5. Go to "Model Implementation" tab to train models
            
            ### Quick Navigation
            - **🏠 Home**: Generate and explore data
            - **🎓 Algorithm Education**: Learn about ML algorithms with interactive demos
            - **🤖 Model Implementation**: Train and evaluate classification models
            """)

    # Tab 2: Algorithm Education
    with main_tab2:
        st.header("🎓 Algorithm Education")
        st.markdown("""
        Welcome to the Algorithm Education page! This interactive guide helps you understand 
        various machine learning algorithms used in classification tasks.
        
        **How to Use This Guide:**
        1. Select an algorithm from the dropdown menu below
        2. Explore its characteristics and implementation details
        3. Try the interactive demo with different datasets
        4. Compare performance metrics and visualizations
        """)

        algorithm = st.selectbox(
            "Choose an algorithm",
            list(ALGORITHM_INFO.keys()),
            key='edu_algorithm'
        )

        info = ALGORITHM_INFO[algorithm]

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📖 Description")
            st.write(info['description'])

            st.subheader("✅ Advantages")
            for adv in info['advantages']:
                st.write(f"• {adv}")

        with col2:
            st.subheader("🎯 Common Use Cases")
            for use_case in info['use_cases']:
                st.write(f"• {use_case}")

            st.subheader("🔢 Mathematical Formula")
            st.code(info['formula'])

        st.subheader("⚙️ Key Parameters")
        for param, desc in info['params'].items():
            st.write(f"**{param}**: {desc}")

        st.subheader("💻 Implementation Example")
        code_example = f"""
from sklearn.model_selection import train_test_split
from src.classification_modeling import ClassificationModel

# Initialize model
model = ClassificationModel(
    algorithm='{algorithm}',
    test_size=0.2,
    random_state=42
)

# Train model
model.fit(X, y)

# Evaluate
metrics = model.evaluate()
print(f"Accuracy: {{metrics['test_accuracy']:.4f}}")
        """
        st.code(code_example, language='python')

        # Interactive Demo Section
        st.markdown("---")
        st.subheader("🎮 Interactive Demo")
        st.markdown("""
        Test this algorithm on different datasets to see how it performs!
        Select a dataset type, adjust parameters, and see the results in real-time.
        """)

        demo_col1, demo_col2 = st.columns([2, 1])

        with demo_col1:
            # Dataset selection
            dataset_descriptions = get_dataset_descriptions()
            demo_dataset = st.selectbox(
                "Select Demo Dataset",
                list(dataset_descriptions.keys()),
                help="Choose a dataset to test the algorithm",
                key='edu_demo_dataset'
            )
            st.info(
                f"**Dataset Info:** {dataset_descriptions[demo_dataset]}")

        with demo_col2:
            # Demo parameters
            demo_samples = st.slider(
                "Number of Samples", 100, 1000, 300, 50, key='edu_demo_samples')
            demo_test_size = st.slider(
                "Test Size (%)", 10, 50, 30, 5, key='edu_demo_test') / 100
            demo_seed = st.number_input(
                "Random Seed", 0, 1000, 42, 1, key='edu_demo_seed')

        # Run demo button
        run_demo_button = st.button(
            "🚀 Run Demo", type="primary", key='edu_run_demo')

        if run_demo_button or st.session_state.get('edu_demo_running', False):
            st.session_state.edu_demo_running = True

            with st.spinner(f"Running {algorithm} on {demo_dataset} dataset..."):
                # Generate demo dataset
                X_demo, y_demo = get_demo_dataset(
                    demo_dataset,
                    n_samples=demo_samples,
                    random_state=demo_seed
                )

                # Run demonstration
                demo_results = run_demo(
                    algorithm=algorithm,
                    X=X_demo,
                    y=y_demo,
                    test_size=demo_test_size,
                    random_state=demo_seed
                )

            st.success("✅ Demo completed!")

            # Display results
            st.subheader("📊 Demo Results")

            # Metrics
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            metric_col1.metric("Train Accuracy",
                               f"{demo_results['metrics']['train_accuracy']:.4f}")
            metric_col2.metric("Test Accuracy",
                               f"{demo_results['metrics']['test_accuracy']:.4f}")
            metric_col3.metric("Precision",
                               f"{demo_results['metrics']['precision']:.4f}")
            metric_col4.metric("F1-Score",
                               f"{demo_results['metrics']['f1_score']:.4f}")

            # Visualization
            if demo_results['figure'] is not None:
                st.subheader("🎨 Decision Boundary Visualization")
                st.pyplot(demo_results['figure'])
                st.caption(
                    "The colored regions show how the algorithm classifies different areas of the feature space.")
            else:
                st.info(
                    "Decision boundary visualization is only available for 2D datasets.")

            # Detailed metrics
            with st.expander("📋 Detailed Classification Report"):
                st.text(demo_results['metrics']['classification_report'])

            # Dataset preview
            with st.expander("👁️ View Demo Dataset"):
                demo_preview = pd.concat([X_demo, y_demo], axis=1)
                st.dataframe(demo_preview.head(20), use_container_width=True)

                # Dataset statistics
                st.write("**Class Distribution:**")
                st.bar_chart(y_demo.value_counts())

        # Algorithm Comparison
        st.markdown("---")
        st.subheader("⚖️ Compare Algorithms")
        st.markdown(
            "Compare this algorithm with others on the same dataset!")

        compare_button = st.button(
            "📊 Compare with Other Algorithms", key='edu_compare_algos')

        if compare_button or st.session_state.get('edu_comparison_running', False):
            st.session_state.edu_comparison_running = True

            # Select algorithms to compare
            algorithms_to_compare = [algorithm]  # Include current algorithm

            # Add a few other algorithms for comparison
            other_algos = [algo for algo in list(
                ALGORITHM_INFO.keys()) if algo != algorithm]
            selected_others = st.multiselect(
                "Select additional algorithms to compare",
                other_algos,
                default=other_algos[:2] if len(
                    other_algos) >= 2 else other_algos,
                key='edu_compare_selection'
            )

            algorithms_to_compare.extend(selected_others)

            if len(algorithms_to_compare) > 1:
                with st.spinner("Running comparison..."):
                    # Use the same demo dataset
                    X_demo, y_demo = get_demo_dataset(
                        demo_dataset,
                        n_samples=demo_samples,
                        random_state=demo_seed
                    )

                    comparison_df = compare_on_dataset(
                        algorithms=algorithms_to_compare,
                        X=X_demo,
                        y=y_demo,
                        test_size=demo_test_size,
                        random_state=demo_seed
                    )

                st.subheader("📈 Comparison Results")
                st.dataframe(comparison_df, use_container_width=True)

                # Visualize comparison
                st.subheader("📊 Performance Comparison")

                # Bar chart for test accuracy
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(10, 6))
                comparison_df.plot(
                    x='Algorithm',
                    y=['Train Accuracy', 'Test Accuracy', 'F1-Score'],
                    kind='bar',
                    ax=ax
                )
                ax.set_ylabel('Score')
                ax.set_title('Algorithm Performance Comparison')
                ax.legend(loc='lower right')
                ax.grid(True, alpha=0.3)
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                st.pyplot(fig)

                # Highlight best performing
                best_algo = comparison_df.loc[comparison_df['Test Accuracy'].idxmax(
                ), 'Algorithm']
                best_score = comparison_df['Test Accuracy'].max()
                st.success(
                    f"🏆 Best performing algorithm: **{best_algo}** with test accuracy of **{best_score:.4f}**")

    # Tab 3: Model Implementation
    with main_tab3:
        st.header("🤖 Model Implementation")

        # Create sub-tabs for training and prediction
        impl_tab1, impl_tab2 = st.tabs([
            "🏋️ Train New Model",
            "🔮 Make Predictions"
        ])

        # Sub-tab 1: Train New Model
        with impl_tab1:
            # Check if data is available
            if 'X' not in st.session_state or 'y' not in st.session_state:
                st.warning(
                    "⚠️ No data available. Please generate or upload data in the Home tab first.")
                st.info("""
                ### Steps to get started:
                1. Go to the **Home** tab
                2. Select "Generate Classification Data" from the sidebar
                3. Configure your features and classes
                4. Click "Generate Data & Configure"
                5. Return to this tab to train models
                """)
            else:
                X = st.session_state.X
                y = st.session_state.y

                st.success(
                    f"✅ Data loaded: {len(X)} samples, {len(X.columns)} features, {len(y.unique())} classes")

                algorithm_choice = st.selectbox(
                    "Select Algorithm to Train",
                    list(ALGORITHM_INFO.keys()),
                    key='impl_model_algo'
                )

                # Algorithm-specific parameters
                mode_params = st.session_state.get('mode_params', {
                    'Fast': {'max_iter': 100, 'n_estimators': 50},
                    'Balanced': {'max_iter': 500, 'n_estimators': 100},
                    'Thorough': {'max_iter': 1000, 'n_estimators': 200}
                })

                training_mode = st.session_state.get(
                    'training_mode', 'Balanced')

                with st.expander("⚙️ Model Hyperparameters"):
                    if algorithm_choice in ['Random Forest Classifier', 'Extra Trees Classifier']:
                        n_estimators = st.slider("Number of Estimators", 10, 500,
                                                 mode_params[training_mode]['n_estimators'], key='train_n_est')
                        max_depth = st.slider(
                            "Max Depth", 1, 50, 10, key='train_max_depth')
                        model_params = {
                            'n_estimators': n_estimators, 'max_depth': max_depth}

                    elif algorithm_choice == 'Multi-layer Perceptron':
                        hidden_layers = st.text_input(
                            "Hidden Layer Sizes (comma-separated)", "100,50", key='train_hidden')
                        max_iter = st.slider("Max Iterations", 100, 2000,
                                             mode_params[training_mode]['max_iter'], key='train_max_iter')
                        hidden_layer_sizes = tuple(
                            int(x.strip()) for x in hidden_layers.split(','))
                        model_params = {
                            'hidden_layer_sizes': hidden_layer_sizes, 'max_iter': max_iter}

                    elif algorithm_choice == 'K-Nearest Neighbors':
                        n_neighbors = st.slider(
                            "Number of Neighbors", 1, 20, 5, key='train_n_neighbors')
                        model_params = {'n_neighbors': n_neighbors}

                    elif algorithm_choice in ['Linear Support Vector Classification', 'Support Vector Classification']:
                        C = st.slider("Regularization (C)", 0.01,
                                      10.0, 1.0, key='train_C')
                        max_iter = st.slider("Max Iterations", 100, 2000,
                                             mode_params[training_mode]['max_iter'], key='train_svm_iter')
                        model_params = {'C': C, 'max_iter': max_iter}

                    else:
                        model_params = {}

                train_button = st.button(
                    "🚀 Train Model", type="primary", key='impl_train')

                if train_button or st.session_state.get('impl_model_trained', False):
                    st.session_state.impl_model_trained = True

                    with st.spinner(f"Training {algorithm_choice}..."):
                        model = ClassificationModel(
                            algorithm=algorithm_choice,
                            test_size=st.session_state.get('test_size', 0.2),
                            random_state=st.session_state.get(
                                'random_state', 42),
                            scaler_type=st.session_state.get(
                                'scaler_type', 'Standard Scaler'),
                            stratified=st.session_state.get(
                                'stratified', True),
                            cv_folds=st.session_state.get('cv_folds', None),
                            **model_params
                        )
                        model.fit(X, y)
                        metrics = model.evaluate()

                        # Store trained model components
                        st.session_state.trained_model = model.model
                        st.session_state.trained_scaler = model.scaler
                        st.session_state.trained_label_encoder = model.label_encoder
                        st.session_state.feature_names = list(X.columns)

                    st.success("✅ Model trained successfully!")

                    # Display metrics
                    st.subheader("📊 Performance Metrics")
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Train Accuracy",
                                f"{metrics['train_accuracy']:.4f}")
                    col2.metric("Test Accuracy",
                                f"{metrics['test_accuracy']:.4f}")
                    col3.metric("Precision", f"{metrics['precision']:.4f}")
                    col4.metric("F1-Score", f"{metrics['f1_score']:.4f}")

                    if metrics['cv_scores'] is not None:
                        st.subheader("📈 Cross-Validation Scores")
                        cv_df = pd.DataFrame({
                            'Fold': range(1, len(metrics['cv_scores']) + 1),
                            'Score': metrics['cv_scores']
                        })
                        st.dataframe(cv_df, use_container_width=True)
                        st.metric(
                            "Mean CV Score", f"{metrics['cv_scores'].mean():.4f} ± {metrics['cv_scores'].std():.4f}")

                    # Confusion Matrix
                    st.subheader("🎯 Confusion Matrix")
                    import matplotlib.pyplot as plt
                    import seaborn as sns
                    fig, ax = plt.subplots(figsize=(8, 6))
                    sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d',
                                xticklabels=st.session_state.get(
                                    'classes', y.unique()),
                                yticklabels=st.session_state.get(
                                    'classes', y.unique()),
                                cmap='Blues', ax=ax)
                    ax.set_ylabel('Actual')
                    ax.set_xlabel('Predicted')
                    st.pyplot(fig)

                    # Classification Report
                    st.subheader("📋 Detailed Classification Report")
                    st.text(metrics['classification_report'])

                    # Download buttons for model and scaler
                    st.markdown("---")
                    st.subheader("💾 Download Trained Model")
                    col1, col2 = st.columns(2)

                    with col1:
                        model_bytes = save_model(model)
                        st.download_button(
                            label="📥 Download Model (.pkl)",
                            data=model_bytes,
                            file_name=f"{algorithm_choice.replace(' ', '_')}_model.pkl",
                            mime="application/octet-stream"
                        )

                    with col2:
                        scaler_bytes = save_scaler(model.scaler)
                        st.download_button(
                            label="📥 Download Scaler (.pkl)",
                            data=scaler_bytes,
                            file_name=f"{algorithm_choice.replace(' ', '_')}_scaler.pkl",
                            mime="application/octet-stream"
                        )

        # Sub-tab 2: Make Predictions
        with impl_tab2:
            st.markdown("""
            ### 🔮 Make Predictions with Trained Model
            
            **Instructions:**
            1. Upload both model and scaler files from the sidebar
            2. Enter feature values or use the randomize button
            3. Click "Make Prediction" to see the results
            """)

            # File uploaders in sidebar
            st.sidebar.markdown("---")
            st.sidebar.subheader("📤 Upload Model Files")

            uploaded_model = st.sidebar.file_uploader(
                "Model File (.pkl)",
                type=['pkl'],
                key='upload_model'
            )

            uploaded_scaler = st.sidebar.file_uploader(
                "Scaler File (.pkl)",
                type=['pkl'],
                key='upload_scaler'
            )

            # Check if model files are uploaded or trained model exists
            model_available = False
            prediction_model = None
            prediction_scaler = None
            label_encoder = None
            feature_names = []

            if uploaded_model is not None and uploaded_scaler is not None:
                # Load uploaded model and scaler
                prediction_model = load_model(uploaded_model.read())
                prediction_scaler = load_scaler(uploaded_scaler.read())

                if prediction_model is not None and prediction_scaler is not None:
                    model_available = True
                    st.success(
                        "✅ Model and scaler loaded successfully from uploaded files!")

                    # Try to get feature names from scaler
                    if hasattr(prediction_scaler, 'feature_names_in_'):
                        feature_names = list(
                            prediction_scaler.feature_names_in_)
                    else:
                        # Default feature names
                        n_features = prediction_scaler.n_features_in_ if hasattr(
                            prediction_scaler, 'n_features_in_') else 4
                        feature_names = [
                            f'Feature_{i+1}' for i in range(n_features)]

            elif 'trained_model' in st.session_state and 'trained_scaler' in st.session_state:
                # Use trained model from current session
                prediction_model = st.session_state.trained_model
                prediction_scaler = st.session_state.trained_scaler
                label_encoder = st.session_state.get('trained_label_encoder')
                feature_names = st.session_state.get('feature_names', [])
                model_available = True
                st.info(
                    "ℹ️ Using model trained in current session. Upload files to use a different model.")

            if not model_available:
                st.warning(
                    "⚠️ No model available. Please upload model files or train a model in the 'Train New Model' tab.")
            else:
                # Display model info
                with st.expander("ℹ️ Model Information"):
                    st.write(
                        f"**Model Type:** {type(prediction_model).__name__}")
                    st.write(f"**Number of Features:** {len(feature_names)}")
                    st.write(f"**Features:** {', '.join(feature_names)}")
                    if hasattr(prediction_model, 'classes_'):
                        classes = prediction_model.classes_
                        if label_encoder is not None:
                            classes = label_encoder.inverse_transform(classes)
                        st.write(
                            f"**Classes:** {', '.join(map(str, classes))}")

                st.markdown("---")
                st.subheader("📝 Enter Feature Values")

                # Create input fields for each feature
                feature_values = {}

                # Get reference data for random generation
                X_ref = st.session_state.get('X', None)

                # Randomize button
                col1, col2 = st.columns([3, 1])
                with col2:
                    randomize = st.button(
                        "🎲 Randomize", key='randomize_features')

                if randomize:
                    feature_values = generate_random_values(
                        feature_names, X_ref)
                    st.session_state.random_values = feature_values

                # Use randomized values if available
                if 'random_values' in st.session_state:
                    default_values = st.session_state.random_values
                else:
                    default_values = {feat: 100.0 for feat in feature_names}

                # Display input fields in columns
                n_cols = 3
                cols = st.columns(n_cols)

                for i, feature in enumerate(feature_names):
                    with cols[i % n_cols]:
                        feature_values[feature] = st.number_input(
                            f"{feature}",
                            value=float(default_values.get(feature, 100.0)),
                            format="%.2f",
                            key=f'pred_input_{feature}'
                        )

                st.markdown("---")

                # Prediction button
                predict_button = st.button(
                    "🔮 Make Prediction", type="primary", key='make_prediction')

                if predict_button:
                    with st.spinner("Making prediction..."):
                        prediction, probabilities = make_prediction(
                            prediction_model,
                            prediction_scaler,
                            feature_values,
                            label_encoder
                        )

                    # Display prediction results
                    st.success("✅ Prediction complete!")

                    st.subheader("📊 Prediction Results")

                    # Show prediction
                    st.markdown(f"### Predicted Class: **{prediction}**")

                    # Show probabilities if available
                    if probabilities is not None:
                        st.subheader("📈 Class Probabilities")

                        # Get class names
                        if hasattr(prediction_model, 'classes_'):
                            classes = prediction_model.classes_
                            if label_encoder is not None:
                                classes = label_encoder.inverse_transform(
                                    classes)
                        else:
                            classes = [f'Class {i}' for i in range(
                                len(probabilities))]
