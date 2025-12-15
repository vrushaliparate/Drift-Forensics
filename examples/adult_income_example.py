if __name__ == "__main__":
    import sys
    import os
    # Add the project root to the path so we can import from main
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from main import DriftForensicsSystem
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
    
    # Generate PDF report
    pdf_output = system.generate_pdf_report(report, "drift_analysis_report.pdf")
    print(f"\nPDF report generated: {pdf_output}")
    
    print("\nAnalysis complete!")