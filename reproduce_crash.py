
import sys
import os
import pandas as pd
import numpy as np
import shap

# Add the project root to path to import modules
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from agents.drift_analysis_agent import DriftAnalysisAgent
from config.settings import AnalysisConfig

# Mock config
class MockConfig:
    top_features_count = 5

def reproduce():
    print("Starting reproduction...")
    
    # Create simple dummy data
    np.random.seed(42)
    n_samples = 100
    n_features = 5
    
    # Baseline
    baseline = pd.DataFrame(
        np.random.normal(0, 1, size=(n_samples, n_features)),
        columns=[f'feature_{i}' for i in range(n_features)]
    )
    
    # Test (drifted)
    test = pd.DataFrame(
        np.random.normal(1, 1, size=(n_samples, n_features)),
        columns=[f'feature_{i}' for i in range(n_features)]
    )
    
    print("Data created. Initializing agent...")
    config = AnalysisConfig()
    agent = DriftAnalysisAgent(config)
    
    print("Running analyze_drift_features...")
    try:
        agent.analyze_drift_features(baseline, test)
        print("Function finished successfully (No error reproduced).")
    except Exception as e:
        print(f"Caught expected error: {e}")
        import traceback
        traceback.print_exc()

        # If we can catch it inside, we might want to debug print inside the agent, 
        # but here we just want to confirm the crash.

if __name__ == "__main__":
    reproduce()
