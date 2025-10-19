        # VitalSense — Adaptive Anomaly Detector with Meta-Learning (Scaffold)
        **Stack**: Python, PyTorch, learn2learn (optional), Streamlit
        **Features included in this scaffold**:
        - Synthetic vital-sign generator (HR, SpO2, RR, SysBP) with injected anomalies
        - Baseline anomaly detectors: Isolation Forest + LSTM Autoencoder (PyTorch)
        - Lightweight MAML-style meta-train scaffold using `learn2learn` (optional)
        - Agent loop that adapts to a new patient using few-shot support windows
        - Streamlit demo app (`streamlit_app.py`) showing streamed vitals and anomaly scores
        - Evaluation utilities and analysis script to compare detector accuracy & adaptation
        - `requirements.txt` for easy setup


        ## Quick start

        1. Create a virtual environment and install dependencies:

           ```bash
           python -m venv .venv

           source .venv/bin/activate   # or .venv\Scripts\activate on Windows
           pip install -r requirements.txt
           ```

        2. Run the Streamlit demo (small simulated stream):

           ```bash
           streamlit run src/streamlit_app.py

           ```

3. Train baseline autoencoder:

```bash
python src/train_baseline.py
```

4. (Optional) Meta-train using learn2learn if installed:

```bash
python src/meta_train.py
```


Feel free to modify `src/simulator.py` to match real PhysioNet data or change sampling frequency.
