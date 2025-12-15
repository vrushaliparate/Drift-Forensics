# Automated Data Drift Forensics System

This repository contains an automated system for detecting data drift in ML pipelines and generating human-readable explanations using agentic AI and open-source LLMs.

## Overview

The system implements an agentic AI framework that:
1. Detects data drift between baseline and new datasets
2. Identifies features contributing most to drift using SHAP values
3. Generates human-readable explanations using template and LLM-based approaches
4. Provides comprehensive reporting and visualization

## Architecture

The system consists of four main agents:
- **Data Loader Agent**: Loads and preprocesses datasets
- **Drift Detection Agent**: Applies statistical and ML methods to detect drift
- **Drift Analysis Agent**: Uses SHAP to analyze feature importance for drift
- **Reasoning Agent**: Generates explanations and recommendations

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
from main import DriftForensicsSystem
from agents.data_loader_agent import DataLoaderAgent

# Initialize the system
drift_system = DriftForensicsSystem()

# Load datasets
data_loader = DataLoaderAgent()
baseline_data, test_data = data_loader.load_adult_income_dataset()

# Run drift analysis
report = drift_system.analyze_drift(baseline_data, test_data)

# Print explanation
print(report['explanation'])
```

## Dataset

This system uses the Adult Income dataset from UCI ML Repository to demonstrate drift detection capabilities.