# Smart Water Leakage Detection

## Problem statement
Water leakage in pipelines can waste water, but normal changes in water demand can also cause flow readings to fluctuate. This project applies a Kalman Filter to smooth noisy water-flow measurements and a Hidden Markov Model (HMM) to classify flow patterns as normal or potentially abnormal. The Python prototype will use simulated flow data to generate possible-leak alerts and evaluate its predictions.

## Run the project
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Run `python -m pip install -r requirements.txt`.
4. Run `python main.py`.

## Included files
- `main.py` - Kalman Filter, HMM, evaluation metrics and graph.
- `water_flow_data.csv` - 1,000 simulated labelled readings.
- `requirements.txt` - required libraries.

## Important
The dataset is simulated, not collected from a real machine or pipeline. Results demonstrate a Python prototype only. Validate with labelled real sensor data before claiming real-world accuracy. HMM predictions may vary with data and model settings.
