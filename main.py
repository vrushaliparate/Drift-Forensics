from datetime import datetime
from typing import Dict
import pandas as pd
import sys
import os
# Add the project root to the path so relative imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agents.data_loader_agent import DataLoaderAgent
from agents.drift_detection_agent import DriftDetectionAgent
from agents.drift_analysis_agent import DriftAnalysisAgent
from agents.reasoning_agent import ReasoningAgent
from utils.visualization import DriftVisualization, PDFReportGenerator
from config.settings import (
    DataConfig, DriftConfig, AnalysisConfig, ReasoningConfig, VisualizationConfig
)


class DriftForensicsSystem:
    def __init__(
        self,
        data_config: DataConfig = None,
        drift_config: DriftConfig = None,
        analysis_config: AnalysisConfig = None,
        reasoning_config: ReasoningConfig = None,
        visualization_config: VisualizationConfig = None
    ):
        self.data_config = data_config or DataConfig()
        self.drift_config = drift_config or DriftConfig()
        self.analysis_config = analysis_config or AnalysisConfig()
        self.reasoning_config = reasoning_config or ReasoningConfig()
        self.visualization_config = visualization_config or VisualizationConfig()
        
        # Initialize agents
        self.data_loader = DataLoaderAgent(self.data_config)
        self.drift_detector = DriftDetectionAgent(self.drift_config)
        self.drift_analyzer = DriftAnalysisAgent(self.analysis_config)
        self.reasoning_agent = ReasoningAgent(self.reasoning_config)
        self.visualizer = DriftVisualization()
        self.pdf_generator = PDFReportGenerator()
    
    def analyze_drift(self, baseline_data: pd.DataFrame = None, test_data: pd.DataFrame = None):
        """
        Main method to perform complete drift analysis
        """
        # If no data provided, load the default dataset
        if baseline_data is None or test_data is None:
            print("Loading Adult Income dataset...")
            baseline_data, test_data = self.data_loader.load_adult_income_dataset()
        
        print("Detecting drift...")
        drift_results = self.drift_detector.detect_drift(baseline_data, test_data)
        
        print("Analyzing drift features...")
        drift_analysis = self.drift_analyzer.analyze_drift_features(baseline_data, test_data)
        drift_contributions = self.drift_analyzer.get_drift_contributions(baseline_data, test_data)
        
        # Add top features to the drift results
        drift_results['top_drifted_features'] = drift_analysis['top_drifted_features']
        
        print("Generating explanations...")
        final_report = self.reasoning_agent.format_output(drift_results, baseline_data, test_data)
        
        return final_report
    
    def create_visualizations(self, baseline_data: pd.DataFrame, test_data: pd.DataFrame, 
                            report: Dict, save_path: str = None):
        """
        Create all visualizations for the drift analysis
        """
        # Create feature drift plot
        if 'statistical_results' in report:
            self.visualizer.create_feature_drift_plot(report['statistical_results'])
        
        # Create distribution comparison plots
        self.visualizer.create_distribution_comparison(baseline_data, test_data)
        
        # Create SHAP plot if SHAP values are available
        if 'shap_values' in report:
            feature_names = baseline_data.columns.tolist()
            self.visualizer.create_shap_plot(report['shap_values'], feature_names)
        
        # Create overall summary
        if 'summary_statistics' in report:
            classifier_accuracy = report['summary_statistics'].get('classifier_accuracy', 0.5)
            self.visualizer.create_overall_drift_summary(classifier_accuracy)
        
        # If save_path provided, save visualizations
        if save_path:
            # For now, we'll just note that visualizations were created
            print(f"Visualizations created and could be saved to {save_path}")
    
    def generate_pdf_report(self, report: Dict, output_path: str = None):
        """
        Generate a PDF report of the drift analysis
        """
        return self.pdf_generator.generate_report(report, output_path)