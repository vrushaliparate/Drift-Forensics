from main_simple import DriftForensicsSystem, DataConfig, DriftConfig, AnalysisConfig, ReasoningConfig
import pandas as pd
import numpy as np

# Mock data loading
class MockDataLoader:
    def load_adult_income_dataset(self):
        from agents.data_loader_agent import DataLoaderAgent
        real_loader = DataLoaderAgent(DataConfig())
        # Load real but subsample heavily
        base, test = real_loader.load_adult_income_dataset()
        return base.sample(300, random_state=42), test.sample(300, random_state=42)

if __name__ == "__main__":
    print("Running Debug Pipeline with 300 rows...")
    
    # Configs
    data_config = DataConfig(drift_simulation=True, drift_magnitude=0.2)
    drift_config = DriftConfig(enable_advanced_stats=True)
    analysis_config = AnalysisConfig(enable_lime=True, enable_counterfactuals=True)
    reasoning_config = ReasoningConfig()
    
    # System
    system = DriftForensicsSystem(
        data_config=data_config,
        drift_config=drift_config,
        analysis_config=analysis_config,
        reasoning_config=reasoning_config
    )
    
    # Patch loader
    system.data_loader = MockDataLoader()
    
    # Run
    report = system.analyze_drift()
    
    # Create visualizations
    print("Creating visualizations...")
    system.create_visualizations(
        system.data_loader.baseline_data,
        system.data_loader.test_data,
        report, 
        save_path=system.results_dir
    )

    # Generate PDF
    pdf_path = f"{system.results_dir}/report_debug.pdf"
    system.generate_pdf_report(report, pdf_path)
    
    print(f"Debug run complete. Results in {system.results_dir}")
