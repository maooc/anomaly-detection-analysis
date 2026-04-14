import pandas as pd
from src.analyzer import (
    load_anomaly_data,
    calculate_zscore_anomalies,
    calculate_iqr_anomalies,
    calculate_rolling_anomalies,
    calculate_mahalanobis_distance,
    calculate_sensor_statistics,
    calculate_hourly_patterns,
    calculate_anomaly_scores,
    detect_collective_anomalies,
    calculate_feature_correlations,
    analyze_anomaly_distribution,
    calculate_detection_metrics,
    generate_anomaly_report
)
from src.visualizer import create_anomaly_visualization, create_sensor_comparison

def main():
    print("Loading anomaly data...")
    df = load_anomaly_data()
    
    feature_columns = ['temperature', 'pressure', 'humidity', 'flow_rate', 'vibration', 'power_consumption']
    
    print("Calculating Z-score anomalies...")
    df = calculate_zscore_anomalies(df, feature_columns)
    
    print("Calculating IQR anomalies...")
    df = calculate_iqr_anomalies(df, feature_columns)
    
    print("Calculating rolling anomalies...")
    df = calculate_rolling_anomalies(df, feature_columns)
    
    print("Calculating Mahalanobis distance...")
    df = calculate_mahalanobis_distance(df, feature_columns)
    
    print("Calculating anomaly scores...")
    df = calculate_anomaly_scores(df, feature_columns)
    
    print("Detecting collective anomalies...")
    df = detect_collective_anomalies(df)
    
    print("\nCalculating sensor statistics...")
    sensor_stats = calculate_sensor_statistics(df)
    print("\nSensor Statistics (first 10):")
    print(sensor_stats.head(10))
    
    print("\nCalculating hourly patterns...")
    hourly_stats = calculate_hourly_patterns(df)
    print("\nHourly Statistics:")
    print(hourly_stats)
    
    print("\nCalculating feature correlations...")
    corr_matrix = calculate_feature_correlations(df, feature_columns)
    print("\nFeature Correlations:")
    print(corr_matrix)
    
    print("\nAnalyzing anomaly distribution...")
    distribution = analyze_anomaly_distribution(df)
    print("\nAnomaly Distribution:")
    for key, value in distribution.items():
        print(f"  {key}: {value}")
    
    print("\nCalculating detection metrics...")
    metrics = calculate_detection_metrics(df)
    for method, metric in metrics.items():
        print(f"\n{method.upper()} Metrics:")
        for key, value in metric.items():
            print(f"  {key}: {value}")
    
    print("\nGenerating anomaly report...")
    report = generate_anomaly_report(df)
    print("\nAnomaly Report:")
    for key, value in report.items():
        print(f"  {key}: {value}")
    
    print("\nCreating visualizations...")
    create_anomaly_visualization(df)
    create_sensor_comparison(sensor_stats.head(20))
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
