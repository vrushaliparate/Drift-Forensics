from datetime import datetime
from typing import Dict
import pandas as pd
import sys
import os

# Add the project root to path to import modules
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
        self.results_dir = self.setup_results_directory()
        print(f"Results will be saved to: {self.results_dir}")

    def setup_results_directory(self) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", timestamp)
        os.makedirs(results_dir, exist_ok=True)
        # Create visualizations subdir
        os.makedirs(os.path.join(results_dir, "visualizations"), exist_ok=True)
        return results_dir
    
    def analyze_drift(self, baseline_data: pd.DataFrame = None, test_data: pd.DataFrame = None):
        """
        Main method to perform complete drift analysis
        """
        # If no data provided, load the default dataset
        if baseline_data is None or test_data is None:
            print("Loading Adult Income dataset...")
            baseline_data, test_data = self.data_loader.load_adult_income_dataset()
            
        # Store for visualization usage later if needed
        self.data_loader.baseline_data = baseline_data
        self.data_loader.test_data = test_data
        
        print("Detecting drift...")
        drift_results = self.drift_detector.detect_drift(baseline_data, test_data)
        
        print("Analyzing drift features...")
        drift_analysis = self.drift_analyzer.analyze_drift_features(baseline_data, test_data)
        drift_contributions = self.drift_analyzer.get_drift_contributions(baseline_data, test_data)
        
        # Add top features to the drift results
        # Add top features to the drift results
        drift_results['top_drifted_features'] = drift_analysis['top_drifted_features']
        drift_results['shap_values'] = drift_analysis.get('shap_values') # Pass SHAP values for visualization

        # LIME Analysis
        if getattr(self.analysis_config, 'enable_lime', False):
            print("Performing LIME analysis...")
            lime_results = self.drift_analyzer.explain_with_lime(baseline_data, test_data)
            drift_results['lime_explanations'] = lime_results
            
        # Counterfactuals
        if getattr(self.analysis_config, 'enable_counterfactuals', False):
            top_features_df = drift_results.get('top_drifted_features', pd.DataFrame())
            if not top_features_df.empty:
                print("Generating counterfactuals...")
                top_feature = top_features_df.iloc[0]['feature']
                cf_results = self.drift_analyzer.explain_with_counterfactuals(baseline_data, test_data, top_feature)
                drift_results['counterfactuals'] = cf_results
        
        print("Generating explanations...")
        final_report = self.reasoning_agent.format_output(drift_results, baseline_data, test_data)
        
        return final_report
    
    def create_visualizations(self, baseline_data: pd.DataFrame, test_data: pd.DataFrame, 
                            report: Dict, save_path: str = None):
        """
        Create all visualizations for the drift analysis
        """
        # Save visuals in subfolder
        viz_path = os.path.join(save_path, "visualizations") if save_path else None
        
        # Create feature drift plot
        if 'statistical_results' in report:
            self.visualizer.create_feature_drift_plot(report['statistical_results'], output_dir=viz_path)
            
        # Create PSI plot
        if 'advanced_statistical_results' in report:
             psi_scores = {k: v['psi'] for k, v in report['advanced_statistical_results'].items() if 'psi' in v}
             self.visualizer.create_psi_plot(psi_scores, output_dir=viz_path)
             
        # New Research Visualizations
        print("Generating research visualizations...")
        self.visualizer.create_radar_chart(report, output_dir=viz_path)
        self.visualizer.create_pca3d_plot(baseline_data, test_data, output_dir=viz_path)
        self.visualizer.create_temporal_drift_plot(baseline_data, test_data, output_dir=viz_path)
        
        if 'lime_explanations' in report:
            self.visualizer.create_lime_grid(report['lime_explanations'], output_dir=viz_path)
            
        if 'counterfactuals' in report:
            # Parse drift amount to get shift value for visualization
            # Simplified: we assume we can extract a numeric shift for the top feature
            cf_text = report['counterfactuals'].get('counterfactual_suggestion', "")
            # Heuristic extraction of feature name
            top_features = report.get('top_drifted_features', pd.DataFrame())
            if not top_features.empty:
                top_feature = top_features.iloc[0]['feature']
                # Calculate shift manually since text parsing is brittle
                if top_feature in baseline_data.columns and top_feature in test_data.columns:
                     if pd.api.types.is_numeric_dtype(baseline_data[top_feature]):
                         shift = baseline_data[top_feature].mean() - test_data[top_feature].mean()
                         self.visualizer.create_counterfactual_plot(baseline_data, test_data, top_feature, shift, output_dir=viz_path)
        
        # Create distribution comparison plots
        self.visualizer.create_distribution_comparison(baseline_data, test_data, output_dir=viz_path)
        
        # Create SHAP plot if SHAP values are available
        if 'shap_values' in report and report['shap_values'] is not None:
            feature_names = baseline_data.columns.tolist()
            self.visualizer.create_shap_plot(report['shap_values'], feature_names, output_dir=viz_path)
        
        # Create overall summary
        if 'summary_statistics' in report:
            classifier_accuracy = report['summary_statistics'].get('classifier_accuracy', 0.5)
            self.visualizer.create_overall_drift_summary(classifier_accuracy, output_dir=viz_path)
        
        # If save_path provided, save visualizations
        if save_path:
            # For now, we'll just note that visualizations were created
            print(f"Visualizations created and could be saved to {save_path}")
    
    def generate_pdf_report(self, report: Dict, output_path: str = None):
        """
        Generate a PDF report of the drift analysis
        """
        # Determine viz directory from output path
        vis_dir = None
        if output_path:
            vis_dir = os.path.join(os.path.dirname(output_path), "visualizations")
            
        return self.pdf_generator.generate_report(report, output_path, vis_dir=vis_dir)


if __name__ == "__main__":
    from config.settings import DataConfig, DriftConfig, AnalysisConfig, ReasoningConfig
    
    # Create configuration
    data_config = DataConfig(drift_simulation=True, drift_magnitude=0.15)
    drift_config = DriftConfig()
    analysis_config = AnalysisConfig()
    reasoning_config = ReasoningConfig()  # Keeping LLM disabled initially
    
    # Initialize the system
    system = DriftForensicsSystem(
        data_config=data_config,
        drift_config=drift_config,
        analysis_config=analysis_config,
        reasoning_config=reasoning_config
    )
    
    # Run drift analysis
    print("Starting drift analysis...")
    report = system.analyze_drift()
    
    # Print results
    print("\n" + "="*50)
    print("DRIFT ANALYSIS REPORT")
    print("="*50)
    print(f"Drift Detected: {report['drift_detected']}")
    print(f"Total Features: {report['summary_statistics']['total_features']}")
    print(f"Features with Drift: {report['summary_statistics']['drifted_features_count']}")
    print(f"Classifier Accuracy: {report['summary_statistics']['classifier_accuracy']:.3f}")
    
    print("\nTop Drifted Features:")
    top_features = report.get('top_drifted_features', [])
    if hasattr(top_features, 'head'):
        print(top_features.head())
    else:
        print(top_features)
    
    print("\nRecommendations:")
    for i, rec in enumerate(report['recommendations'], 1):
        print(f"{i}. {rec}")
    
    print("\nDetailed Explanation:")
    print(report['explanation'])
    
    # Create visualizations
    print("Creating visualizations...")
    system.create_visualizations(
        system.data_loader.baseline_data if hasattr(system.data_loader, 'baseline_data') else report.get('baseline_data'), 
        system.data_loader.test_data if hasattr(system.data_loader, 'test_data') else report.get('test_data'),
        report, 
        save_path=system.results_dir
    ) # Passing results_dir as save_path

    # Generate PDF report
    pdf_path = os.path.join(system.results_dir, "drift_analysis_report.pdf")
    pdf_output = system.generate_pdf_report(report, pdf_path)
    print(f"\nPDF report generated: {pdf_output}")
    print(f"All results saved to: {system.results_dir}")
    
    print("\nAnalysis complete!")