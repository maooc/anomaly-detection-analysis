import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def create_anomaly_visualization(df):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax1 = axes[0, 0]
    normal = df[df['status'] == 'normal']
    anomaly = df[df['status'] == 'anomaly']
    ax1.scatter(normal['temperature'], normal['pressure'], alpha=0.5, label='Normal', s=10)
    ax1.scatter(anomaly['temperature'], anomaly['pressure'], alpha=0.7, label='Anomaly', s=20, c='red')
    ax1.set_title('Temperature vs Pressure')
    ax1.set_xlabel('Temperature')
    ax1.set_ylabel('Pressure')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    ax2.hist(df['anomaly_score'], bins=50, edgecolor='black', alpha=0.7)
    ax2.axvline(x=df['anomaly_score'].quantile(0.95), color='red', linestyle='--', label='95th percentile')
    ax2.set_title('Anomaly Score Distribution')
    ax2.set_xlabel('Anomaly Score')
    ax2.set_ylabel('Frequency')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[1, 0]
    if 'mahalanobis_distance' in df.columns:
        ax3.hist(df['mahalanobis_distance'], bins=50, edgecolor='black', alpha=0.7)
        ax3.set_title('Mahalanobis Distance Distribution')
        ax3.set_xlabel('Mahalanobis Distance')
        ax3.set_ylabel('Frequency')
        ax3.grid(True, alpha=0.3)
    
    ax4 = axes[1, 1]
    hourly_anomalies = df.groupby('hour')['status'].apply(lambda x: (x == 'anomaly').sum())
    ax4.bar(hourly_anomalies.index, hourly_anomalies.values, color='coral', alpha=0.7)
    ax4.set_title('Anomalies by Hour')
    ax4.set_xlabel('Hour')
    ax4.set_ylabel('Anomaly Count')
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('anomaly_analysis.png', dpi=150)
    plt.close()
    
    print("Anomaly visualization saved to anomaly_analysis.png")

def create_sensor_comparison(sensor_stats):
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = range(len(sensor_stats))
    width = 0.35
    
    ax.bar([i - width/2 for i in x], sensor_stats['temperature_mean'], width, label='Avg Temperature', alpha=0.7)
    ax.bar([i + width/2 for i in x], sensor_stats['pressure_mean'], width, label='Avg Pressure', alpha=0.7)
    
    ax.set_xlabel('Sensor ID')
    ax.set_ylabel('Value')
    ax.set_title('Sensor Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(sensor_stats['sensor_id'], rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('sensor_comparison.png', dpi=150)
    plt.close()
    
    print("Sensor comparison saved to sensor_comparison.png")
