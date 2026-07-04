# CortiqoLabs — Research & Solution Development

**Track 3: Time Series / Anomaly Detection**

Hi! This repository has my solution for the CortiqoLabs Track 3 assignment. I built a machine learning baseline to detect anomalies in industrial sensor data. After that, I tried a Deep Learning approach (LSTM Autoencoder) to see if it can capture deeper temporal context better.

## Part A — Baseline Model (Isolation Forest)

**Goal:** Build a working anomaly detection pipeline for an industrial sensor dataset.

- **Dataset:** I used the **Numenta Anomaly Benchmark (NAB)**. Specifically, I picked the *Machine Temperature System Failure* dataset. It has temperature readings from an internal part of a big industrial machine, and the system failures are properly labeled.
- **Model:** I implemented an **Isolation Forest**. It is a good and lightweight statistical model for this.
- **Pipeline:** I created some basic temporal features, like 5-step rolling means and standard deviations, and also the hour of the day. This gives the Isolation Forest a little bit of local context before I train it.

## Part B — Open Exploration (LSTM Autoencoder)

### My Hypothesis

The Isolation Forest is very good at finding sudden, extreme spikes (point anomalies). But I think it struggles with **contextual anomalies**—times when the temperature is not necessarily extreme, but the *pattern or sequence* of temperatures is wrong for that specific time.

To test this idea, I implemented an **LSTM Autoencoder** in PyTorch. The model is trained only on normal data to compress and reconstruct sequences (length = 64). During testing, if the model sees a temporal pattern it hasn't seen before, it fails to reconstruct it well. I used the **Mean Squared Error (MSE) reconstruction loss** as my anomaly score.

### Results & Failure Handling

- **Isolation Forest:** It catches the most extreme temperature spikes effectively, but it also makes several false positive mistakes during normal operational fluctuations.
![Isolation Forest Predictions](outputs/figures/isolation_forest_plot.png)

- **LSTM Autoencoder:** I set the threshold for the reconstruction error at the 99.5th percentile of the training set. The LSTM successfully caught the subtle, sequential degradations right before the system failures, which the baseline model missed completely!
![LSTM Autoencoder Predictions](outputs/figures/lstm_autoencoder_plot.png)

### Next Steps

If I had to deploy this in a real industrial setting, I would try to do these next:
1. **Dynamic Thresholding:** Instead of a static percentile threshold, I want to implement a dynamic threshold (like Exponential Weighted Moving Average of the reconstruction error). This helps account for gradual drift in the machine's normal temperature as it gets older.
2. **Multivariate Expansion:** Industrial machines usually don't fail based on just one sensor. I would expand the LSTM input to take multivariate data (like vibration, pressure, RPM) to detect when cross-sensor correlations break down.

---

### How to Run

1. `pip install -r requirements.txt`
2. `python scripts/run_baseline.py` (Trains and tests the Isolation Forest)
3. `python scripts/run_exploration.py` (Trains and tests the LSTM Autoencoder)
