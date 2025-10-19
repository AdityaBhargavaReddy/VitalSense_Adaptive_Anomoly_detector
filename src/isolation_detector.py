import numpy as np
from sklearn.ensemble import IsolationForest
import joblib

def train_isolation(df, features=['HR','SpO2','RR','SysBP'], window_size=30):
    # aggregate windows by mean to train a simple isolation forest
    arr = df[features].values
    X = []
    for i in range(0, len(arr)-window_size+1):
        w = arr[i:i+window_size]
        X.append(w.mean(axis=0))
    X = np.stack(X)
    iso = IsolationForest(contamination=0.01, random_state=42)
    iso.fit(X)
    joblib.dump(iso, 'models/isolation_forest.joblib')
    return iso

def score_stream(df, iso_model, features=['HR','SpO2','RR','SysBP'], window_size=30):
    arr = df[features].values
    scores = []
    for i in range(0, len(arr)-window_size+1):
        w = arr[i:i+window_size]
        ms = w.mean(axis=0)
        s = iso_model.score_samples(ms.reshape(1,-1))[0]
        scores.append(-s)  # invert so higher = more anomalous
    return scores
