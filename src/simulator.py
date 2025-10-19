import numpy as np
import pandas as pd
RNG = np.random.default_rng(42)

def generate_baseline(length_sec=300, fs=1, hr_mean=70, hr_std=3, noise_std=0.5):
    t = np.arange(0, length_sec, 1/fs)
    hr = hr_mean + hr_std * np.sin(2*np.pi*0.01*t) + RNG.normal(0, noise_std, size=t.shape)
    spo2 = 98 + 0.5*np.sin(2*np.pi*0.005*t) + RNG.normal(0, 0.1, size=t.shape)
    rr = 16 + 1.0*np.sin(2*np.pi*0.02*t) + RNG.normal(0, 0.2, size=t.shape)
    sysbp = 120 + 3*np.sin(2*np.pi*0.007*t) + RNG.normal(0, 1.0, size=t.shape)
    df = pd.DataFrame({'t': t, 'HR': hr, 'SpO2': spo2, 'RR': rr, 'SysBP': sysbp})
    return df

def inject_spike(df, signal='HR', idx=None, magnitude=30, width=1):
    if idx is None:
        idx = int(RNG.integers(0, len(df)-width))
    df.loc[idx:idx+width, signal] += magnitude
    return df

def inject_drift(df, signal='SpO2', start=None, amount=-5):
    if start is None:
        start = int(RNG.integers(int(0.3*len(df)), int(0.7*len(df))))
    df.loc[start:, signal] += np.linspace(0, amount, len(df)-start)
    return df

def inject_arrhythmia_like(df, signal='HR', start=None, length=20):
    if start is None:
        start = int(RNG.integers(0, len(df)-length))
    noise = RNG.normal(0, 10, size=length)
    df.loc[start:start+length-1, signal] += noise
    return df

def simulate_patient(length_sec=600, fs=1, anomaly_types=None, randomize=True):
    # randomize baseline slightly per patient
    if randomize:
        hr_mean = int(RNG.integers(60, 85))
        hr_std = float(RNG.uniform(2,5))
    else:
        hr_mean, hr_std = 70, 3
    df = generate_baseline(length_sec, fs, hr_mean=hr_mean, hr_std=hr_std)
    anomalies = []
    if anomaly_types:
        for a in anomaly_types:
            if a == 'spike':
                idx = int(RNG.integers(0, len(df)))
                df = inject_spike(df, idx=idx)
                anomalies.append(('spike', idx))
            if a == 'drift':
                start = int(RNG.integers(0, len(df)))
                df = inject_drift(df, start=start)
                anomalies.append(('drift', start))
            if a == 'arrhythmia':
                start = int(RNG.integers(0, len(df)-50))
                df = inject_arrhythmia_like(df, start=start, length=50)
                anomalies.append(('arrhythmia', start))
    return df, anomalies

if __name__ == '__main__':
    df, anoms = simulate_patient(length_sec=600, anomaly_types=['spike','drift','arrhythmia'])
    df.to_csv('data/sample_patient.csv', index=False)
    print('Saved sample_patient.csv with anomalies:', anoms)
