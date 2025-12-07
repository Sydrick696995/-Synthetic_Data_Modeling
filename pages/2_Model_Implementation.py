"""
Model Implementation page.
Upload and use trained models for predictions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

st.set_page_config(page_title="Model Implementation",
                   page_icon="🎯", layout="wide")

st.title("🎯 Model Implementation")
st.markdown("### Deploy and Test Your Trained Models")

st.markdown("""
#### Instructions:
1. Upload both model and scaler files from the sidebar
2. Enter feature values or use the randomize button
3. Click "Make Prediction" to see the results
""")

# Sidebar for file uploads
with st.sidebar:
    st.header("📁 Upload Model Files")

    model_file = st.file_uploader(
        "Model File (.pkl)",
        type=['pkl'],
        key="model_upload"
    )

    scaler_file = st.file_uploader(
        "Scaler File (.pkl)",
        type=['pkl'],
        key="scaler_upload"
    )

    if model_file and scaler_file:
        try:
            model = joblib.load(model_file)
            scaler = joblib.load(scaler_file)

            st.session_state.loaded_model = model
            st.session_state.loaded_scaler = scaler

            st.success("✅ Model and scaler loaded successfully!")

            # Display model info
            st.subheader("Model Information")
            st.write(f"**Type:** {type(model).__name__}")

            if hasattr(model, 'n_features_in_'):
                st.write(f"**Features:** {model.n_features_in_}")
                st.session_state.n_features = model.n_features_in_

            if hasattr(model, 'classes_'):
                st.write(f"**Classes:** {', '.join(map(str, model.classes_))}")
                st.session_state.classes = model.classes_

        except Exception as e:
            st.error(f"Error loading files: {str(e)}")

# Main content
if 'loaded_model' in st.session_state and 'loaded_scaler' in st.session_state:
    model = st.session_state.loaded_model
    scaler = st.session_state.loaded_scaler
    n_features = st.session_state.get('n_features', 4)
    classes = st.session_state.get('classes', [0, 1])

    st.header("🔮 Make Predictions")

    # Input method selection
    input_method = st.radio(
        "Choose input method:",
        ["Manual Input", "Upload CSV"],
        horizontal=True
    )

    if input_method == "Manual Input":
        # Feature input
        st.subheader("Enter Feature Values")

        # Default feature names
        feature_names = [f"Feature {i+1}" for i in range(n_features)]

        # Create columns for inputs
        cols = st.columns(min(n_features, 4))

        feature_values = []

        for idx in range(n_features):
            col_idx = idx % len(cols)
            with cols[col_idx]:
                value = st.number_input(
                    feature_names[idx],
                    value=0.0,
                    key=f"feature_{idx}"
                )
                feature_values.append(value)

        # Randomize button
        if st.button("🎲 Randomize Values"):
            st.session_state.randomize = True
            st.rerun()

        if st.session_state.get('randomize', False):
            feature_values = np.random.randn(n_features).tolist()
            st.session_state.randomize = False

        # Predict button
        if st.button("🚀 Make Prediction", type="primary", use_container_width=True):
            try:
                # Prepare input
                input_data = np.array(feature_values).reshape(1, -1)

                # Scale input
                input_scaled = scaler.transform(input_data)

                # Make prediction
                prediction = model.predict(input_scaled)[0]

                # Get probability if available
                if hasattr(model, 'predict_proba'):
                    probabilities = model.predict_proba(input_scaled)[0]
                else:
                    probabilities = None

                # Display results
                st.success("✅ Prediction Complete!")

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("Prediction Result")
                    st.markdown(f"### 🎯 Class: **{prediction}**")

                with col2:
                    if probabilities is not None:
                        st.subheader("Confidence Scores")

                        prob_df = pd.DataFrame({
                            'Class': classes,
                            'Probability': probabilities
                        })

                        st.dataframe(prob_df, use_container_width=True)

                        # Probability bar chart
                        import plotly.graph_objects as go

                        fig = go.Figure(data=[
                            go.Bar(
                                x=classes,
                                y=probabilities,
                                text=[f"{p:.2%}" for p in probabilities],
                                textposition='auto',
                                marker=dict(
                                    color=probabilities,
                                    colorscale='Viridis'
                                )
                            )
                        ])

                        fig.update_layout(
                            title="Prediction Confidence",
                            xaxis_title="Class",
                            yaxis_title="Probability",
                            showlegend=False,
                            height=300
                        )

                        st.plotly_chart(fig, use_container_width=True)

                # Input summary
                st.subheader("Input Summary")
                input_df = pd.DataFrame(
                    [feature_values], columns=feature_names)
                st.dataframe(input_df, use_container_width=True)

            except Exception as e:
                st.error(f"Prediction error: {str(e)}")

    else:  # Upload CSV
        st.subheader("Upload CSV File for Batch Prediction")

        uploaded_csv = st.file_uploader("Choose a CSV file", type=['csv'])

        if uploaded_csv is not None:
            try:
                df_predict = pd.read_csv(uploaded_csv)

                st.write("**Data Preview:**")
                st.dataframe(df_predict.head(), use_container_width=True)

                if st.button("🚀 Make Predictions", type="primary"):
                    with st.spinner("Making predictions..."):
                        # Scale data
                        X_scaled = scaler.transform(df_predict)

                        # Predict
                        predictions = model.predict(X_scaled)

                        # Get probabilities if available
                        if hasattr(model, 'predict_proba'):
                            probabilities = model.predict_proba(X_scaled)

                            # Add probability columns
                            for idx, class_name in enumerate(classes):
                                df_predict[f'Prob_Class_{class_name}'] = probabilities[:, idx]

                        df_predict['Prediction'] = predictions

                        st.success(f"✅ Made {len(predictions)} predictions!")

                        # Display results
                        st.subheader("Prediction Results")
                        st.dataframe(df_predict, use_container_width=True)

                        # Download button
                        csv = df_predict.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Predictions (CSV)",
                            data=csv,
                            file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )

                        # Summary statistics
                        st.subheader("Prediction Summary")

                        pred_counts = pd.Series(
                            predictions).value_counts().sort_index()

                        col1, col2 = st.columns(2)

                        with col1:
                            st.write("**Class Distribution:**")
                            st.dataframe(pred_counts, use_container_width=True)

                        with col2:
                            # Pie chart
                            import plotly.graph_objects as go

                            fig = go.Figure(data=[go.Pie(
                                labels=pred_counts.index,
                                values=pred_counts.values,
                                hole=0.3
                            )])

                            fig.update_layout(
                                title="Prediction Distribution",
                                height=300
                            )

                            st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(f"Error processing CSV: {str(e)}")

else:
    st.info(
        "👈 Please upload both model and scaler files from the sidebar to get started.")

    st.markdown("""
    ### What You Need:
    
    - **Model File (.pkl)**: The trained machine learning model
    - **Scaler File (.pkl)**: The feature scaler used during training
    
    These files are automatically saved when you train models in the Home page.
    """)
