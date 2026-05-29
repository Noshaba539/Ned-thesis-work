
# MNIST Machine Unlearning Project

## Features
- CNN-based MNIST classification
- Selective Machine Unlearning
- Differential Privacy-inspired noise
- Accuracy visualization
- Retain-set preservation

## Expected Results
- Initial Accuracy: 97%–99%
- Post-Unlearning Accuracy: 92%–96%

## Run Commands

### Install Dependencies
pip install -r requirements.txt

### Train Model
python train.py

### Run Full SISA + DP Pipeline
python sisa_pipeline.py
### Run Amnesiac Unlearning
python amnesiac_unlearning.py
### Generate Graph
python visualization.py
