# Quick Start Guide

## Installation Issues? Try This:

### Step 1: Upgrade pip
```bash
python -m pip install --upgrade pip
```

### Step 2: Install core dependencies first
```bash
pip install numpy pandas
```

### Step 3: Install visualization libraries
```bash
pip install matplotlib seaborn
```

### Step 4: Install ML and web framework
```bash
pip install scikit-learn
pip install streamlit
```

### Step 5: Verify installation
```bash
python -c "import streamlit; import pandas; import sklearn; print('All packages installed successfully!')"
```

## Run the Application

```bash
streamlit run app.py
```

## Common Issues

### Timeout Errors
If you get timeout errors, try:
```bash
pip install --default-timeout=100 <package-name>
```

### Network Issues
Use a different PyPI mirror:
```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

### Permission Issues
On Windows, run Command Prompt or PowerShell as Administrator.

### Python Version
Ensure you're using Python 3.8 or higher:
```bash
python --version
```
