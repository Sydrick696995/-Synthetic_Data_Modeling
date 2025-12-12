# Synthetic Data Modeling & Simulation

A full-stack Python project for exploring modeling and simulation using synthetic datasets. This project demonstrates data generation, exploratory data analysis (EDA), machine learning modeling, and outcome simulation using popular Python libraries.

## 🎯 Project Overview

This project implements **Option 1: Synthetic Data Modeling (General Application)** with the following features:

- Generate synthetic datasets with configurable properties
- Perform comprehensive exploratory data analysis
- Train and evaluate regression models
- Simulate outcomes and compare with original data
- Interactive Streamlit web interface

## 🚀 Features

### 1. Data Generation

- Create synthetic regression datasets using `scikit-learn`
- Configure sample size, feature count, and noise levels
- Add correlated features to demonstrate relationships
- Export known data properties for validation
- **Upload custom CSV files for analysis**

### 2. Exploratory Data Analysis (EDA)

- Distribution visualizations for all features and target
- Correlation heatmaps
- Feature-target relationship scatter plots
- Comprehensive summary statistics

### 3. Modeling

- Linear regression using `scikit-learn`
- Automatic train-test splitting
- Model coefficient extraction
- Performance tracking

### 4. Evaluation

- Multiple metrics: R², MSE, RMSE, MAE
- Actual vs. predicted visualizations
- Residual analysis plots
- Training and test set comparisons

### 5. Simulation

- Generate synthetic outcomes using trained models
- Compare simulated vs. original distributions
- Statistical comparison tables

## 📦 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:

```bash
git clone <repository-url>
cd Synthetic_Data_Analysis
```

2. Create a virtual environment (recommended):

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

**If installation fails with timeout errors:**

```bash
# Option 1: Install with increased timeout
pip install --timeout=120 -r requirements.txt

# Option 2: Install packages individually
pip install streamlit
pip install numpy pandas matplotlib seaborn scikit-learn

# Option 3: Upgrade pip first
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 🖥️ Usage

### Running the Streamlit App

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`.

### Using the Interface

1. **Choose Data Source**:

   - **Synthetic Data**: Generate data with configurable parameters
   - **Upload CSV**: Use your own dataset

2. **For Synthetic Data**:

   - Configure parameters in the sidebar:
     - Number of samples (100-5000)
     - Number of features (2-5)
     - Noise level (0-50)
     - Test size (10%-40%)
     - Number of simulations (100-5000)
   - Click "Generate Data & Train Model"

3. **For CSV Upload**:

   - Click "Upload CSV File"
   - Select a CSV file (must have at least 2 numeric columns and 10 rows)
   - Choose the target column from dropdown
   - Configure model parameters
   - Click "Process Data & Train Model"

4. **Explore Tabs**:
   - **Data Overview**: View sample data and statistics
   - **EDA**: Explore visualizations and correlations
   - **Modeling**: See model coefficients and training info
   - **Evaluation**: Analyze model performance
   - **Simulation**: Compare simulated vs. original outcomes

### Using as a Library

```python
from src.data_generation import generate_synthetic_data
from src.data_loader import load_csv, prepare_data_from_csv
from src.modeling import RegressionModel
from src.evaluation import calculate_metrics

# Option 1: Generate synthetic data
X, y = generate_synthetic_data(n_samples=1000, n_features=3, noise_level=10.0)

# Option 2: Load from CSV
import pandas as pd
df = pd.read_csv('your_data.csv')
X, y = prepare_data_from_csv(df, target_column='target')

# Train model
model = RegressionModel(test_size=0.2)
model.fit(X, y)

# Evaluate
y_pred = model.predict(model.X_test)
metrics = calculate_metrics(model.y_test, y_pred)
print(metrics)
```

## 📁 Project Structure

```
Synthetic_Data_Analysis/
│
├── src/
│   ├── data_generation.py    # Synthetic data generation
│   ├── data_loader.py         # CSV upload and validation
│   ├── eda.py                 # Exploratory data analysis
│   ├── modeling.py            # Model training and prediction
│   └── evaluation.py          # Performance evaluation
│
├── app.py                     # Streamlit application
├── requirements.txt           # Project dependencies
└── README.md                  # Project documentation
```

## 🔬 Technical Details

### Libraries Used

- **NumPy**: Numerical computations and array operations
- **Pandas**: Data manipulation and analysis
- **Matplotlib**: Data visualization
- **Seaborn**: Statistical visualizations
- **Scikit-learn**: Machine learning and data generation
- **Streamlit**: Interactive web interface

### Model Details

The project uses **Linear Regression** which is appropriate for:

- Continuous target variables
- Understanding feature relationships
- Baseline performance evaluation
- Interpretable coefficients

### Evaluation Metrics

- **R² Score**: Proportion of variance explained (0 to 1, higher is better)
- **MSE**: Mean squared error (lower is better)
- **RMSE**: Root mean squared error (same units as target)
- **MAE**: Mean absolute error (robust to outliers)

## 📊 Example Workflow

### Synthetic Data Workflow

1. **Generate**: Create a dataset with 1000 samples, 3 features, noise level 10
2. **Analyze**: Examine correlations and distributions
3. **Model**: Train linear regression (80/20 train-test split)
4. **Evaluate**: Achieve R² > 0.95 on test set
5. **Simulate**: Generate 1000 outcomes and compare distributions

### Custom CSV Workflow

1. **Upload**: Choose your CSV file
2. **Select**: Pick the target column
3. **Analyze**: View EDA visualizations
4. **Model**: Train on your data
5. **Evaluate**: Check performance metrics
6. **Simulate**: Generate predictions

## ❓ FAQ

### What CSV format is supported?

- Standard CSV files (.csv extension)
- At least 10 rows of data
- At least 2 numeric columns
- Header row with column names
- Missing values are automatically handled

### What if my CSV has non-numeric columns?

The app automatically filters to numeric columns only. Text columns will be ignored.

### Can I use classification datasets?

Currently, the app is designed for regression tasks only. Your target column should be continuous numeric values.

## 🚀 Deployment

### Streamlit Cloud

1. Push code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Deploy from your repository

### Local Deployment

```bash
streamlit run app.py --server.port 8501
```

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a pull request

## 📝 License

This project is open-source and available under the MIT License.

## 👥 Authors

- Sydrick Parra - Coding, Documentation
- Almira Calingacion - Coding, Documentation
- Angelo Umacam - Coding, Documentation

## 🙏 Acknowledgments

- Scikit-learn for excellent ML tools
- Streamlit for the interactive framework
- The Python data science community

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

**Note**: This project is for educational purposes, demonstrating modeling and simulation concepts with synthetic data.
