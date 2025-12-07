"""
Algorithm Education page.
Interactive guide for understanding ML algorithms.
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification, make_moons, make_circles
import matplotlib.pyplot as plt
import seaborn as sns

from utils.algorithms import get_all_algorithms, get_model_instance
from utils.preprocessing import preprocess_data
from utils.modeling import evaluate_model, plot_confusion_matrix

st.set_page_config(page_title="Algorithm Education",
                   page_icon="📚", layout="wide")

st.title("📚 Algorithm Education")
st.markdown("### Interactive Guide to Machine Learning Algorithms")

st.markdown("""
Welcome to the Algorithm Education page! This interactive guide helps you understand various machine learning algorithms used in classification tasks.

#### How to Use This Guide
1. Select an algorithm from the dropdown menu below
2. Explore its characteristics and implementation details
3. Try the interactive demo with different datasets
4. Compare performance metrics and visualizations
""")

# Get all algorithms
algorithms = get_all_algorithms()
algorithm_names = list(algorithms.keys())

# Algorithm selection
selected_algorithm = st.selectbox(
    "Choose an algorithm:",
    ["Choose an algorithm..."] + algorithm_names,
    key="algo_selector"
)

if selected_algorithm != "Choose an algorithm...":
    algo_info = algorithms[selected_algorithm]

    # Create tabs for algorithm information
    tab1, tab2, tab3 = st.tabs(
        ["📖 Overview", "🔢 Mathematical Details", "🎮 Interactive Demo"])

    # Tab 1: Overview
    with tab1:
        st.header(f"{selected_algorithm}")

        st.subheader("Description")
        st.write(algo_info['description'])

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("✅ Advantages")
            for adv in algo_info['advantages']:
                st.markdown(f"- {adv}")

        with col2:
            st.subheader("🎯 Common Use Cases")
            for use_case in algo_info['use_cases']:
                st.markdown(f"- {use_case}")

    # Tab 2: Mathematical Details
    with tab2:
        st.header("Mathematical Foundation")

        st.subheader("Formula")
        st.latex(algo_info['formula'])

        st.subheader("Key Parameters")

        params = algo_info['parameters']

        for param_name, param_info in params.items():
            with st.expander(f"📌 {param_name}"):
                st.write(f"**Default:** {param_info['default']}")
                st.write(f"**Description:** {param_info['description']}")
                st.write(f"**Range:** {param_info['range']}")

        st.subheader("Implementation Example")

        code_example = f"""
# Import the algorithm
from sklearn.{algo_info['model'].__module__} import {algo_info['model'].__name__}

# Initialize the model
model = {algo_info['model'].__name__}()

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {{accuracy:.4f}}")
"""

        st.code(code_example, language='python')

    # Tab 3: Interactive Demo
    with tab3:
        st.header("Interactive Demo")

        st.markdown("""
        Experiment with different datasets and see how the algorithm performs!
        """)

        # Dataset selection
        col1, col2 = st.columns([1, 2])

        with col1:
            st.subheader("Dataset Configuration")

            dataset_type = st.selectbox(
                "Select Dataset Type:",
                ["Linearly Separable", "Moons", "Circles", "Custom"]
            )

            n_samples = st.slider("Number of Samples:", 100, 2000, 500, 100)
            noise = st.slider("Noise Level:", 0.0, 0.5, 0.1, 0.05)
            random_state = st.number_input("Random Seed:", 0, 9999, 42)

            # Generate dataset
            if dataset_type == "Linearly Separable":
                X, y = make_classification(
                    n_samples=n_samples,
                    n_features=2,
                    n_redundant=0,
                    n_informative=2,
                    n_clusters_per_class=1,
                    flip_y=noise,
                    random_state=random_state
                )
            elif dataset_type == "Moons":
                X, y = make_moons(n_samples=n_samples,
                                  noise=noise, random_state=random_state)
            elif dataset_type == "Circles":
                X, y = make_circles(
                    n_samples=n_samples, noise=noise, factor=0.5, random_state=random_state)
            else:
                X, y = make_classification(
                    n_samples=n_samples,
                    n_features=2,
                    n_redundant=0,
                    n_informative=2,
                    random_state=random_state
                )

            df_demo = pd.DataFrame(X, columns=['Feature 1', 'Feature 2'])
            df_demo['Class'] = y

            # Train model button
            if st.button("🚀 Train and Visualize", type="primary"):
                with st.spinner("Training model..."):
                    try:
                        # Split data
                        from sklearn.model_selection import train_test_split
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=0.3, random_state=random_state
                        )

                        # Train model
                        model = get_model_instance(selected_algorithm)
                        model.fit(X_train, y_train)

                        # Evaluate
                        result = evaluate_model(
                            model, X_test, y_test, selected_algorithm)

                        st.session_state.demo_result = result
                        st.session_state.demo_model = model
                        st.session_state.demo_X = X
                        st.session_state.demo_y = y
                        st.session_state.demo_X_test = X_test
                        st.session_state.demo_y_test = y_test

                        st.success("✅ Model trained successfully!")

                    except Exception as e:
                        st.error(f"Error: {str(e)}")

        with col2:
            st.subheader("Results")

            if 'demo_result' in st.session_state:
                result = st.session_state.demo_result

                # Metrics
                metrics_cols = st.columns(4)

                with metrics_cols[0]:
                    st.metric("Accuracy", f"{result['accuracy']:.4f}")

                with metrics_cols[1]:
                    st.metric("Precision", f"{result['precision']:.4f}")

                with metrics_cols[2]:
                    st.metric("Recall", f"{result['recall']:.4f}")

                with metrics_cols[3]:
                    st.metric("F1-Score", f"{result['f1_score']:.4f}")

                # Visualization
                st.subheader("Decision Boundary Visualization")

                # Create mesh
                h = 0.02
                x_min, x_max = st.session_state.demo_X[:, 0].min(
                ) - 1, st.session_state.demo_X[:, 0].max() + 1
                y_min, y_max = st.session_state.demo_X[:, 1].min(
                ) - 1, st.session_state.demo_X[:, 1].max() + 1
                xx, yy = np.meshgrid(
                    np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

                # Predict on mesh
                Z = st.session_state.demo_model.predict(
                    np.c_[xx.ravel(), yy.ravel()])
                Z = Z.reshape(xx.shape)

                # Plot
                fig, ax = plt.subplots(figsize=(10, 8))

                ax.contourf(xx, yy, Z, alpha=0.4, cmap='RdYlBu')
                scatter = ax.scatter(
                    st.session_state.demo_X[:, 0],
                    st.session_state.demo_X[:, 1],
                    c=st.session_state.demo_y,
                    cmap='RdYlBu',
                    edgecolors='black',
                    s=50,
                    alpha=0.8
                )

                ax.set_xlabel('Feature 1', fontsize=12)
                ax.set_ylabel('Feature 2', fontsize=12)
                ax.set_title(
                    f'{selected_algorithm} - Decision Boundary', fontsize=14, fontweight='bold')
                plt.colorbar(scatter, ax=ax, label='Class')

                st.pyplot(fig)

                # Confusion Matrix
                st.subheader("Confusion Matrix")
                fig_cm = plot_confusion_matrix(
                    result['confusion_matrix'], ['Class 0', 'Class 1'])
                st.pyplot(fig_cm)

            else:
                st.info(
                    "👈 Configure the dataset and click 'Train and Visualize' to see results.")

else:
    st.info("👆 Select an algorithm from the dropdown to get started!")
