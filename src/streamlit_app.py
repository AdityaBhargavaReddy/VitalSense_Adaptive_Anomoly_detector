import streamlit as st
import pandas as pd
import time
from simulator import simulate_patient
from agent import adapt_and_score
from isolation_detector import train_isolation, score_stream

st.set_page_config(layout='wide')
st.title('VitalSense — Adaptive Anomaly Detector (Demo)')

with st.sidebar:
    length = st.number_input('Stream length (seconds)', min_value=60, max_value=3600, value=300, step=60)
    inject_spike = st.checkbox('Inject spike', value=True)
    inject_drift = st.checkbox('Inject drift', value=False)
    inject_arr = st.checkbox('Inject arrhythmia', value=False)
    run_agent = st.button('Run agent (adapt + detect)')

anomaly_types = []
if inject_spike: anomaly_types.append('spike')
if inject_drift: anomaly_types.append('drift')
if inject_arr: anomaly_types.append('arrhythmia')

df, anoms = simulate_patient(length_sec=length, anomaly_types=anomaly_types)
st.write('Injected anomalies (positions)', anoms)

st.subheader('Live vitals preview (first 200 rows)')
st.dataframe(df.head(200))

if run_agent:
    with st.spinner('Adapting to patient and scoring...'):
        # train simple isolation for baseline comparison
        iso = train_isolation(df)
        iso_scores = score_stream(df, iso)
        ae_scores = adapt_and_score(df, meta_model_path=None, K=10)
    st.success('Done')
    # attach and plot
    df_plot = df.copy().reset_index(drop=True)
    window_size = 30

    # number of valid score windows we can compute
    num_scores = min(len(ae_scores), len(iso_scores), max(0, len(df_plot) - (window_size - 1)))

    # build the df slice that corresponds to the scores
    df_plot = df_plot.iloc[: num_scores + window_size - 1]

    # pad or trim score arrays so they exactly match df_plot length
    ae_values = list(ae_scores[:num_scores]) + [0] * (len(df_plot) - num_scores)
    iso_values = list(iso_scores[:num_scores]) + [0] * (len(df_plot) - num_scores)

    df_plot['AE_score'] = ae_values
    df_plot['ISO_score'] = iso_values

    st.line_chart(df_plot[['HR','AE_score','ISO_score']].set_index(df_plot['t']))
    st.write('First 200 rows with scores')
    st.dataframe(df_plot.head(200))
