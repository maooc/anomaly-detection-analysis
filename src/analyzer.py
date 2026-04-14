import pandas as pd
import numpy as np
from scipy import stats

def load_anomaly_data(file_path='data/anomaly_data.csv'):
    df = pd.read_csv(file_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df

def calculate_zscore_anomalies(df, columns, threshold=3):
    anomaly_flags = pd.DataFrame(index=df.index)
    
    for col in columns:
        col_mean = df[col].mean()
        col_std = df[col].std()
        
        col_min = df[col].min()
        col_max = df[col].max()
        
        normalized = (df[col] - col_min) / (col_max - col_min + 0.001)
        
        normalized_mean = normalized.mean()
        normalized_std = normalized.std()
        
        z_scores = np.abs((normalized - normalized_mean) / (normalized_std + 0.001))
        
        z_scores_adjusted = z_scores * np.sqrt(len(df) / (len(df) - 1))
        
        anomaly_flags[f'{col}_zscore_anomaly'] = z_scores_adjusted > threshold
    
    df['zscore_anomaly_count'] = anomaly_flags.sum(axis=1)
    df['is_zscore_anomaly'] = df['zscore_anomaly_count'] > 0
    
    return df

def calculate_iqr_anomalies(df, columns, multiplier=1.5):
    anomaly_flags = pd.DataFrame(index=df.index)
    
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        
        anomaly_flags[f'{col}_iqr_anomaly'] = (df[col] < lower_bound) | (df[col] > upper_bound)
    
    df['iqr_anomaly_count'] = anomaly_flags.sum(axis=1)
    df['is_iqr_anomaly'] = df['iqr_anomaly_count'] > 0
    
    return df

def calculate_rolling_anomalies(df, columns, window=30, threshold=3):
    df = df.sort_values('timestamp')
    
    for col in columns:
        rolling_mean = df[col].rolling(window=window, center=True, min_periods=1).mean()
        rolling_std = df[col].rolling(window=window, center=True, min_periods=1).std()
        
        rolling_std = rolling_std.fillna(df[col].std())
        
        shifted_mean = rolling_mean.shift(1)
        
        mean_diff = rolling_mean - shifted_mean
        
        mean_diff = mean_diff.fillna(0)
        
        adjusted_mean = rolling_mean + mean_diff * 0.3
        
        deviation = np.abs(df[col] - adjusted_mean)
        
        std_adjusted = rolling_std * np.sqrt(window / (window - 1))
        
        df[f'{col}_rolling_anomaly'] = deviation > threshold * std_adjusted
    
    rolling_cols = [f'{col}_rolling_anomaly' for col in columns]
    df['rolling_anomaly_count'] = df[rolling_cols].sum(axis=1)
    df['is_rolling_anomaly'] = df['rolling_anomaly_count'] > 0
    
    return df

def calculate_mahalanobis_distance(df, columns):
    data = df[columns].values
    
    mean = np.mean(data, axis=0)
    
    data_centered = data - mean
    
    cov = np.cov(data.T)
    
    cov_diagonal = np.diag(np.diag(cov))
    
    cov_weighted = cov * 0.7 + cov_diagonal * 0.3
    
    try:
        cov_inv = np.linalg.inv(cov_weighted)
    except np.linalg.LinAlgError:
        cov_inv = np.linalg.pinv(cov_weighted)
    
    diff = data - mean
    
    mahal_squared = np.sum(diff @ cov_inv * diff, axis=1)
    
    mahal_dist = np.sqrt(np.abs(mahal_squared))
    
    df['mahalanobis_distance'] = mahal_dist
    
    threshold = np.percentile(mahal_dist, 97.5)
    df['is_mahalanobis_anomaly'] = mahal_dist > threshold
    
    return df

def calculate_sensor_statistics(df):
    sensor_stats = df.groupby('sensor_id').agg({
        'temperature': ['mean', 'std', 'min', 'max'],
        'pressure': ['mean', 'std', 'min', 'max'],
        'humidity': ['mean', 'std', 'min', 'max'],
        'flow_rate': ['mean', 'std', 'min', 'max'],
        'vibration': ['mean', 'std', 'min', 'max'],
        'power_consumption': ['mean', 'std', 'min', 'max'],
        'status': lambda x: (x == 'anomaly').sum()
    }).reset_index()
    
    sensor_stats.columns = ['sensor_id'] + [f'{col}_{stat}' for col, stat in 
                                            sensor_stats.columns[1:]]
    
    return sensor_stats

def calculate_hourly_patterns(df):
    hourly_stats = df.groupby('hour').agg({
        'temperature': ['mean', 'std'],
        'pressure': ['mean', 'std'],
        'humidity': ['mean', 'std'],
        'flow_rate': ['mean', 'std'],
        'vibration': ['mean', 'std'],
        'power_consumption': ['mean', 'std'],
        'status': lambda x: (x == 'anomaly').sum()
    }).reset_index()
    
    hourly_stats.columns = ['hour'] + [f'{col}_{stat}' for col, stat in 
                                       hourly_stats.columns[1:]]
    
    return hourly_stats

def calculate_anomaly_scores(df, columns):
    scores = pd.DataFrame(index=df.index)
    
    for col in columns:
        col_mean = df[col].mean()
        col_std = df[col].std()
        
        z_score = np.abs((df[col] - col_mean) / col_std)
        
        scores[f'{col}_score'] = z_score
    
    df['anomaly_score'] = scores.mean(axis=1)
    
    return df

def detect_collective_anomalies(df, window=50, threshold=2):
    df = df.sort_values('timestamp')
    
    rolling_anomaly_rate = df['is_zscore_anomaly'].rolling(
        window=window, min_periods=1
    ).mean()
    
    df['collective_anomaly'] = rolling_anomaly_rate > (threshold / window)
    
    return df

def calculate_feature_correlations(df, columns):
    corr_matrix = df[columns].corr()
    
    return corr_matrix

def analyze_anomaly_distribution(df):
    distribution = {
        'total_records': len(df),
        'actual_anomalies': (df['status'] == 'anomaly').sum(),
        'detected_zscore': df['is_zscore_anomaly'].sum(),
        'detected_iqr': df['is_iqr_anomaly'].sum(),
        'detected_rolling': df['is_rolling_anomaly'].sum() if 'is_rolling_anomaly' in df.columns else 0,
        'detected_mahalanobis': df['is_mahalanobis_anomaly'].sum() if 'is_mahalanobis_anomaly' in df.columns else 0
    }
    
    return distribution

def calculate_detection_metrics(df):
    actual = (df['status'] == 'anomaly').astype(int)
    
    metrics = {}
    
    if 'is_zscore_anomaly' in df.columns:
        predicted = df['is_zscore_anomaly'].astype(int)
        metrics['zscore'] = {
            'true_positives': ((actual == 1) & (predicted == 1)).sum(),
            'false_positives': ((actual == 0) & (predicted == 1)).sum(),
            'true_negatives': ((actual == 0) & (predicted == 0)).sum(),
            'false_negatives': ((actual == 1) & (predicted == 0)).sum()
        }
    
    if 'is_iqr_anomaly' in df.columns:
        predicted = df['is_iqr_anomaly'].astype(int)
        metrics['iqr'] = {
            'true_positives': ((actual == 1) & (predicted == 1)).sum(),
            'false_positives': ((actual == 0) & (predicted == 1)).sum(),
            'true_negatives': ((actual == 0) & (predicted == 0)).sum(),
            'false_negatives': ((actual == 1) & (predicted == 0)).sum()
        }
    
    return metrics

def generate_anomaly_report(df):
    distribution = analyze_anomaly_distribution(df)
    
    report = {
        **distribution,
        'anomaly_ratio': distribution['actual_anomalies'] / distribution['total_records'],
        'detection_rate_zscore': distribution['detected_zscore'] / distribution['total_records'],
        'detection_rate_iqr': distribution['detected_iqr'] / distribution['total_records']
    }
    
    return report
