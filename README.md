# AI Cyber Threat Prediction System

A Python-based cybersecurity threat detection and prediction system that combines machine learning with rule-based risk assessment, attack-chain detection, explainable security analysis, and alert generation.

The system processes cybersecurity events from JSON files, performs preprocessing and feature engineering, predicts a threat level using a trained machine-learning model, evaluates the result using rule-based security logic, detects attack patterns, and generates security alerts.

The project uses a layered architecture with application, domain, infrastructure, and ML components.

## Features

* JSON-based cybersecurity event ingestion
* Event validation and preprocessing
* Timestamp normalization and time-difference calculation
* Feature engineering from event sequences
* 11 ML features
* Synthetic balanced ML dataset generation
* Stratified train/test split
* Random Forest production model
* Random Forest and SVM benchmarks
* Decision Tree baseline
* Model comparison
* 5-fold cross-validation
* Prediction confidence using `predict_proba`
* Model persistence with `joblib`
* Rule-based threat assessment
* ML/rule-based assessment comparison
* Risk explanation
* Event severity calculation
* Attack type detection
* Multi-stage attack-chain detection
* Security alert generation
* Feature importance analysis
* Asynchronous analysis jobs
* In-memory and PostgreSQL persistence components
* FastAPI application layer
* Command-line interface
* Automated tests with pytest
* GitHub Actions CI

## Project Architecture

```text
ai-cyber-threat-prediction/
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── data/
│   ├── events.json
│   ├── ml_dataset.json
│   └── scenarios/
│       ├── normal.json
│       ├── low.json
│       ├── medium.json
│       └── high.json
│
├── models/
│   └── threat_model.joblib
│
├── src/
│   │
│   ├── application/
│   │   ├── analyze_threat.py
│   │   ├── composition.py
│   │   ├── job.py
│   │   ├── job_repository.py
│   │   ├── model_evaluation.py
│   │   └── ...
│   │
│   ├── alerts/
│   │   └── ...
│   │
│   ├── bootstrap/
│   │   └── ...
│   │
│   ├── config/
│   │   └── settings.py
│   │
│   ├── detection/
│   │   ├── alerts.py
│   │   ├── assessment.py
│   │   ├── attack_type.py
│   │   ├── explanation.py
│   │   ├── rules.py
│   │   └── severity.py
│   │
│   ├── features/
│   │   └── ...
│   │
│   ├── ingestion/
│   │   └── ...
│   │
│   ├── infrastructure/
│   │   └── ...
│   │
│   ├── pipeline/
│   │   └── ...
│   │
│   ├── prediction/
│   │   ├── baseline.py
│   │   ├── compare_models.py
│   │   ├── cross_validation.py
│   │   ├── data/
│   │   │   └── generator.py
│   │   ├── dataset.py
│   │   ├── evaluate.py
│   │   ├── features.py
│   │   ├── final_evaluation.py
│   │   ├── legacy_prediction_engine.py
│   │   ├── model.py
│   │   ├── model_comparison.py
│   │   ├── persistence.py
│   │   ├── predict.py
│   │   └── train.py
│   │
│   ├── preprocessing/
│   │   ├── event_loader.py
│   │   ├── events.py
│   │   └── normalize.py
│   │
│   ├── risk/
│   │   └── ...
│   │
│   ├── main.py
│   └── ...
│
├── tests/
│   ├── test_dataset.py
│   ├── test_persistence.py
│   ├── test_prediction.py
│   ├── test_prediction_engine.py
│   ├── test_threat_pipeline.py
│   └── ...
│
├── docker-compose.yml
├── docs/
├── PROJECT_CASE_STUDY.md
├── pytest.ini
├── reports/
├── requirements.txt
├── requirements-ml.txt
├── README.md
└── .gitignore
```

The exact implementation is divided into separate layers so that machine-learning logic can evolve without breaking the application architecture.

## How It Works

The system follows a multi-stage analysis pipeline:

1. Cybersecurity events are loaded from a JSON source.
2. Events are validated and normalized.
3. Timestamp differences are calculated.
4. Features are extracted from the event sequence.
5. The ML prediction engine converts the extracted features into the model input vector.
6. The saved Random Forest model predicts the threat level.
7. Prediction confidence is calculated from model probabilities.
8. Rule-based security logic independently evaluates the event sequence.
9. Correlations and attack chains are analysed.
10. The system identifies the likely attack type.
11. Risk explanations and event severity information are generated.
12. The ML prediction and rule-based assessment are compared.
13. A security alert is generated when appropriate.

The production architecture uses a prediction-engine abstraction, allowing the underlying ML model to be replaced without changing the application pipeline.

## Machine Learning Pipeline

The current ML pipeline consists of:

```text
Synthetic Dataset
       │
       ▼
Dataset Loading
       │
       ▼
Stratified Train/Test Split
       │
       ▼
Model Benchmarking
       │
       ├── Random Forest
       ├── Logistic Regression
       └── SVM
       │
       ▼
Holdout Evaluation
       │
       ▼
Random Forest Selected
       │
       ▼
Training on Full Dataset
       │
       ▼
joblib Persistence
       │
       ▼
Production Prediction Engine
```

## Dataset

The project currently uses a synthetic cybersecurity dataset generated specifically for the ML pipeline.

The dataset contains:

* **1000 samples**
* **4 balanced threat classes**
* **250 samples per class**
* **11 numerical features**

Classes:

* `normal`
* `low`
* `medium`
* `high`

The dataset is generated by:

```bash
python -m src.prediction.data.generator
```

The generated dataset is stored in:

```text
data/ml_dataset.json
```

### Important limitation

The dataset is synthetic and intentionally designed for development and architectural validation.

Therefore, perfect or near-perfect benchmark results **must not be interpreted as real-world cybersecurity detection accuracy**.

A production cybersecurity system would require validation against representative real-world or independently generated data.

## Extracted ML Features

The production model currently uses the following 11 features:

1. `port_scan_count`
2. `failed_login_count`
3. `successful_login_count`
4. `event_count`
5. `unique_source_count`
6. `time_span_seconds`
7. `failed_login_rate`
8. `successful_login_rate`
9. `rapid_failed_login_count`
10. `port_scan_followed_by_failed_login`
11. `failed_login_followed_by_successful_login`

The feature vector is created centrally by:

```text
src/prediction/features.py
```

This ensures that training and production inference use the same feature ordering.

## Dataset Split

The dataset is divided using a stratified 80/20 train/test split.

Configuration:

```text
Test size: 20%
Random state: 42
Stratification: enabled
```

Result:

```text
Training samples: 800
Test samples: 200
```

Each split preserves the class distribution.

Dataset loading and splitting are implemented in:

```text
src/prediction/dataset.py
```

## Model Comparison

The project compares several machine-learning algorithms using the same 11-feature synthetic cybersecurity dataset and the same stratified 80/20 train/test split.

### Holdout Evaluation

The current holdout evaluation produced:

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| **Random Forest** | **0.9050** | **0.9048** |
| SVM | 0.8850 | 0.8848 |
| Logistic Regression | 0.8000 | 0.7985 |

Random Forest achieved the strongest holdout performance and was selected as the production model.

### Final Evaluation

The final Random Forest evaluation on the 20% holdout set produced:

```text
Accuracy: 0.9050
Macro F1: 0.9048
```

Classification report:

```text
              precision    recall  f1-score   support

high              1.00      1.00      1.00        50
low               0.82      0.90      0.86        50
medium            0.93      0.80      0.86        50
normal            0.88      0.92      0.90        50

accuracy                              0.91       200
macro avg         0.91      0.91      0.90       200
```

Confusion matrix:

```text
[[50  0  0  0]
 [ 0 45  2  3]
 [ 0  7 40  3]
 [ 0  3  1 46]]
```

The Random Forest performs particularly well on the `high` class, while the main remaining confusion occurs between `low` and `medium`.

These results describe performance on the current synthetic benchmark dataset and should not be interpreted as production-world accuracy.

## Production Model

The trained production model is stored as:

```text
models/threat_model.joblib
```

The current production model is a `RandomForestClassifier` with 200 trees and `random_state=42`.

Model persistence is implemented in:

```text
src/prediction/persistence.py
```

The model can be retrained with:

```bash
python -m src.prediction.train
```

This trains the final Random Forest model using the complete dataset and saves it to the `models/` directory.

## Prediction Example

To test the saved model directly:

```bash
python -m src.prediction.predict
```

Example:

```text
Prediction: high
```

The model also provides class probabilities through `predict_proba`, which are used as prediction confidence information.

## Model Evaluation

Run the final model evaluation with:

```bash
python -m src.prediction.final_evaluation
```

The evaluation compares the supported models on the same stratified holdout set and reports accuracy, macro F1, classification reports, and confusion matrices.

The current Random Forest benchmark is:

```text
Accuracy: 0.9050
Macro F1: 0.9048
```

These results are based on the synthetic development dataset and are intended for development and architectural validation rather than production-world performance claims.

## Real-World Dataset Experiments

The project evaluates machine learning models on two public cybersecurity network-flow datasets: UNSW-NB15 and CIC-IDS2017.

These datasets contain network-flow records rather than the event sequences used by the existing application pipeline. They are evaluated through a separate ML research and inference path to preserve the existing application architecture.

### UNSW-NB15

The experiments include categorical encoding, numerical preprocessing, invalid-value handling, feature engineering, class balancing and multiclass model comparison.

Best result obtained:

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| XGBoost with feature engineering and class balancing | 0.6774 | 0.5247 |

The macro F1 score highlights the difficulty of identifying minority attack classes.

### CIC-IDS2017

The CIC-IDS2017 experiments use network-flow features, preprocessing and feature engineering. The feature engineering step adds 26 derived features, resulting in 103 model input features.

#### Stratified multiclass benchmark

A Random Forest model achieved the following results on a stratified 80/20 train/test split:

| Metric | Result |
| --- | ---: |
| Accuracy | 0.9939 |
| Macro F1 | 0.8484 |
| Weighted F1 | 0.9956 |

This is an IID benchmark, not a guarantee of real-world detection accuracy. Performance was weaker for minority classes, particularly Bot and Web Attack categories.

#### Scenario-based evaluation

A separate experiment trained on Monday-to-Thursday captures and tested on Friday captures.

Training captures:
- Benign-Monday
- Bruteforce-Tuesday
- DoS-Wednesday
- Infiltration-Thursday
- WebAttacks-Thursday

Test captures:
- Botnet-Friday
- DDoS-Friday
- Portscan-Friday

Some test attack classes, including DDoS, PortScan and Bot, were absent from training. A supervised classifier cannot learn a distinct class label it has never seen. This experiment illustrates why distribution shift and unseen attacks must be evaluated separately from a random stratified split.

#### Saved model and inference

The CIC model is stored separately from the event-based model:

`models/cic_multiclass_random_forest.joblib`

Model persistence is implemented in `src/prediction/real_data/cic_model_persistence.py`.

The standalone inference engine is implemented in `src/prediction/real_data/cic_prediction_engine.py`. It applies feature engineering and preprocessing before returning a predicted class and confidence.

Run the inference-engine test:

```bash
python -m pytest tests/test_cic_prediction_engine.py -v
```

#### Separate ML paths

- **Event-based application model:** uses 11 event-sequence features and `models/threat_model.joblib`.
- **Network-flow research model:** uses dataset-specific features and preprocessing, with the CIC model stored in `models/cic_multiclass_random_forest.joblib`.

Keeping these paths separate avoids forcing incompatible network-flow inputs into the existing application pipeline.

## CIC Botnet Generalization

A separate binary XGBoost experiment evaluated a model trained on CIC-IDS2017 against the CIC-IDS2018 Botnet-Friday dataset.

At the default threshold of 0.5, cross-dataset Bot recall was approximately 0.018%, despite a ROC-AUC of 0.9372. Lowering the threshold to 0.005 increased recall to approximately 95.5%, but the benign false-positive rate rose to approximately 9.0%.

A separate CIC-IDS2018 within-dataset block validation reported near-perfect metrics. This result is not evidence of cross-dataset generalization: the evaluation used contiguous row blocks, not a verified timestamp-based split, and potential dataset dependencies have not been ruled out.

A controlled five-seed ECE Flag Count ablation found identical results between the baseline and the zeroed-feature variant. Removing ECE increased variability on CIC-IDS2018, so ECE remains in the feature pipeline for now.

Detailed methodology, results and limitations:

- [CIC Botnet Generalization Final Report](reports/CIC_BOTNET_GENERALIZATION_FINAL_REPORT.md)
- [ECE Flag Count Ablation Final Report](reports/cic_botnet_ece_controlled/FINAL_REPORT.md)
- [CIC-IDS2017 to CIC-IDS2018: Botnet Detection Case Study](PROJECT_CASE_STUDY.md)
- [Research Reports and Experimental Results](reports/README.md)

These experiments demonstrate the importance of cross-dataset validation and threshold selection. They do not establish production readiness.

## Behavioral Analysis and False-Positive Research

In addition to the main threat-detection pipeline and cross-dataset Botnet experiments, the project includes a separate research track focused on false-positive behavior in CIC-IDS2018 Infiltration traffic.

The experiments investigate:

- Behavioral clustering and stability of false-positive traffic.
- Differences between confidently misclassified benign flows and matched benign controls.
- The relationship between TCP flag patterns and Flow IAT Min.
- Incremental predictive information from TCP flags across Infil1 and Infil2 transfer directions.
- Feature-group ablation, permutation importance, and sensitivity analysis.
- Flow IAT Min regime classification and residual behavior.

The research combines clustering, statistical association tests, matching procedures, feature ablation, and predictive evaluation.

Key research documents:

- [Behavior Relabeling v2 Research Findings](reports/behavior_relabeling_v2/research_findings.md)
- [Infiltration False Positives: Caliper Sensitivity Analysis](reports/behavior_relabeling_v2/final_caliper_comparison/research_results_discussion.md)
- [Research Reports Index](reports/README.md)

These experiments are exploratory and observational. Predictive associations and differences between traffic groups do not establish causality or prove that individual features independently explain false-positive predictions. Results should be interpreted within their specific datasets, sampling procedures, and evaluation settings.

## Threat Levels

The system supports four threat levels:

| Level    | Description                                                                                       |
| -------- | ------------------------------------------------------------------------------------------------- |
| `normal` | No significant suspicious activity                                                                |
| `low`    | Suspicious authentication activity                                                                |
| `medium` | Suspicious scanning or repeated authentication activity                                           |
| `high`   | Multi-stage malicious activity involving reconnaissance, credential attacks and successful access |

## Attack Types

The system identifies several attack categories:

| Attack type             | Description                                                                        |
| ----------------------- | ---------------------------------------------------------------------------------- |
| `normal`                | No significant attack pattern detected                                             |
| `brute_force`           | Multiple failed login attempts                                                     |
| `port_scanning`         | Port scanning activity detected                                                    |
| `credential_compromise` | Failed authentication followed by successful authentication                        |
| `multi_stage_attack`    | Combination of reconnaissance, failed authentication and successful authentication |

## Attack Chain Detection

The system can identify multi-stage attack chains from correlated events.

For example:

```text
port_scan
    ↓
failed_login
    ↓
successful_login
```

This can produce:

```text
attack_type: multi_stage_attack
stage_count: 3
```

The attack-chain analysis is separate from the ML prediction and contributes to the overall risk assessment.

## Security Alerts

Security alerts are generated from the risk assessment and detected attack type.

Example:

```text
CRITICAL SECURITY ALERT: multi_stage_attack detected (confidence: 98%)
```

The system also provides explanations and severity information, for example:

```text
Risk explanation:
  - Port scan activity detected
  - Failed login attempts detected
  - Successful login after failed attempts detected

Risk severity:
  - MEDIUM: Port scan activity detected
  - LOW: Failed login attempts detected
  - HIGH: Successful login after failed attempts detected
```

## Running the System

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For additional machine learning research scripts, install the optional ML dependencies:

```bash
pip install -r requirements-ml.txt
```

### PostgreSQL for Integration Tests

Start the PostgreSQL 17 service using Docker Compose:

```bash
docker compose up -d postgres
```

The service uses port `5433` on the host and the `cyber_threats` database. The database schema is initialized from `src/infrastructure/persistence/sql`.

Run the default analysis:

```bash
python -m src.main
```

Run a specific scenario:

```bash
python -m src.main data/scenarios/high.json
```

Available scenarios include:

```text
data/scenarios/normal.json
data/scenarios/low.json
data/scenarios/medium.json
data/scenarios/high.json
```

## Command-Line Interface

Display available CLI options:

```bash
python -m src.main --help
```

The main application supports:

```text
python -m src.main [-h] [--evaluate] [events_file]
```

The event file is optional and defaults to:

```text
data/events.json
```

The `--evaluate` option runs the current ML evaluation pipeline.

## API and Application Layer

The project also contains an application/API layer for asynchronous threat analysis and job processing.

The architecture supports:

* threat analysis requests
* asynchronous jobs
* job lifecycle management
* job repositories
* in-memory persistence
* PostgreSQL persistence
* FastAPI endpoints
* dependency composition through application/bootstrap components

The ML implementation is integrated through application-level ports rather than being directly coupled to the main pipeline.

This allows the ML model to evolve independently of the rest of the application architecture.

## Running Tests

Run the complete test suite:

```bash
python -m pytest
```

Current result:

```text
Latest local result: 173 passed, 73 warnings.
```

The tests cover:

* event ingestion
* preprocessing
* normalization
* feature extraction
* dataset loading
* dataset splitting
* model prediction
* model persistence
* prediction engine
* risk assessment
* rule-based detection
* attack-chain detection
* alert generation
* threat pipeline
* asynchronous analysis
* job lifecycle
* API behavior
* PostgreSQL repositories
* configuration
* model evaluation

The test suite passes successfully. Warnings include third-party
deprecation notices and scikit-learn model-version compatibility warnings.
Some saved models were created with scikit-learn 1.9.0 and are loaded
with version 1.9.1.

PostgreSQL integration tests require the PostgreSQL service to be running.
Start it locally with `docker compose up -d postgres`.

## Example

Running the default application:

```bash
python -m src.main
```

Current example output:

```text
AI Cyber Threat Prediction System

Project started successfully!

Input: data/events.json

ML prediction: high

Confidence: 98.18%

Threat level: high

Attack type: multi_stage_attack

Assessment agreement: YES

Risk explanation:
  - Port scan activity detected
  - Failed login attempts detected
  - Successful login after failed attempts detected

Risk severity:
  - MEDIUM: Port scan activity detected
  - LOW: Failed login attempts detected
  - HIGH: Successful login after failed attempts detected

Alert: CRITICAL SECURITY ALERT: multi_stage_attack detected (confidence: 98%)
```

## Feature Importance

The prediction module supports feature-importance analysis.

For the Random Forest production model, feature importance is estimated using the model's impurity-based feature importance values.

The feature names correspond to the 11 production ML features listed above.

These values describe the trained model and should not be interpreted as universal measures of cybersecurity risk.

## Continuous Integration

The project uses GitHub Actions to automatically run the test suite.

The workflow is located at:

```text
.github/workflows/tests.yml
```

The workflow runs on pushes and pull requests targeting the `main` branch. It uses Python 3.12, starts a PostgreSQL 17 service, installs the base dependencies, initializes the database schema, and runs the complete pytest suite.

The latest GitHub Actions workflow run completed successfully.

## Current Status

The project currently provides a working cybersecurity threat detection and prediction MVP with:

* modular application architecture
* cybersecurity event ingestion
* preprocessing and normalization
* feature engineering
* 11-feature ML pipeline
* synthetic balanced dataset
* stratified train/test split
* model comparison
* 5-fold cross-validation
* Random Forest production model
* model persistence
* prediction confidence
* rule-based threat assessment
* ML/rule-based assessment comparison
* risk explanation
* event severity analysis
* attack type detection
* multi-stage attack-chain detection
* security alert generation
* asynchronous job processing
* API layer
* PostgreSQL persistence components
* CLI support
* predefined threat scenarios
* automated tests
* GitHub Actions CI

## Limitations

This project is an educational cybersecurity ML MVP rather than a production intrusion-detection platform.

The primary application ML pipeline currently uses synthetic data. Separate research pipelines have been evaluated on real-world datasets, but these experiments do not yet replace the synthetic dataset in the primary application pipeline.

Therefore:

* benchmark accuracy does not represent real-world detection accuracy
* model confidence is not necessarily calibrated to real-world probabilities
* attack patterns are simplified
* the dataset does not represent the full diversity of cybersecurity telemetry
* additional validation on independent real-world data is required

The current rule-based attack-chain detection is also intentionally simplified.

A production system would require additional capabilities such as:

* large representative cybersecurity datasets
* independent external validation datasets
* temporal and sequence-aware modelling
* probability calibration
* concept-drift monitoring
* false-positive analysis
* adversarial robustness
* model monitoring
* explainability improvements
* broader attack coverage
* real SIEM/security-tool integration
* production authentication and authorization
* structured observability
* scalable deployment

## Future Improvements

Although the project already includes real-world dataset experiments, temporal feature analysis, attack-chain detection, a FastAPI application layer, and automated CI testing, several areas remain open for further development.

Potential future improvements include:

- expanding independent validation across additional real-world datasets
- calibrating prediction probabilities
- experimenting with sequence-based machine learning models
- introducing continuous model monitoring
- tracking model performance and data drift over time
- improving observability and structured logging
- containerizing the complete application
- expanding CI/CD capabilities
- adding automated deployment workflows
- integrating with real cybersecurity infrastructure

## Project Status

The current ML improvement roadmap has been completed through the following stages:

1. ML implementation audit
2. Dataset improvement
3. Feature engineering and preprocessing
4. Stratified train/test split
5. Model comparison
6. Full evaluation
7. Model persistence
8. Integration with the existing architecture
9. Automated tests and final verification
