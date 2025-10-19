# Small analysis script to compare detectors and run evaluation curves
import numpy as np
import pandas as pd
from simulator import simulate_patient
from isolation_detector import train_isolation, score_stream
from agent import adapt_and_score
from eval import compute_window_labels, threshold_and_metrics

def run_experiment(seed=42):
    df, anoms = simulate_patient(length_sec=600, anomaly_types=['spike','arrhythmia'])
    iso = train_isolation(df)
    iso_scores = score_stream(df, iso)
    ae_scores = adapt_and_score(df, meta_model_path=None, K=10)
    labels = compute_window_labels(len(df), window_size=30, anomalies=anoms)
    iso_metrics = threshold_and_metrics(iso_scores, labels)
    ae_metrics = threshold_and_metrics(ae_scores, labels)
    print('Anomalies:', anoms)
    print('IsolationForest metrics:', iso_metrics)
    print('AE metrics:', ae_metrics)

if __name__ == '__main__':
    run_experiment()
