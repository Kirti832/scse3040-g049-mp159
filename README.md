# 🌍 Tomorrow's Air Quality – Jaipur (MP159) MLOPS Project

### Group G049 | SCSE3040 – MLOps | Batch 25

An end-to-end Machine Learning Operations (MLOps) project focused on predicting tomorrow's air quality in Jaipur using machine learning, model tracking, data versioning, automated testing, and deployment.

## 📌 Project Overview

Air pollution is a major environmental challenge in urban areas. This project aims to build a machine learning pipeline that predicts future air quality using historical and relevant environmental data.

The project demonstrates the complete ML lifecycle, including:

- Data auditing and preprocessing
- Feature engineering and model training
- Experiment tracking and model registry
- Model monitoring and drift detection
- Model retraining
- API-based model inference
- Containerization and deployment
- Automated testing and CI/CD

## 🎯 Project Objectives

- Develop a machine learning model for air quality prediction.
- Maintain reproducibility through data and model versioning.
- Track experiments and model performance using MLflow.
- Monitor changes in incoming data and detect drift.
- Provide predictions through a FastAPI service.
- Automate testing using GitHub Actions.
- Deploy the application using Docker and Kubernetes.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data processing |
| Scikit-learn | Machine learning |
| MLflow | Experiment tracking and model registry |
| DVC | Data version control |
| FastAPI | Prediction API |
| Pydantic | Input validation |
| Pytest | Automated testing |
| Docker | Containerization |
| Kubernetes | Application deployment |
| GitHub Actions | CI/CD automation |

## 📂 Repository Structure

```text
scse3040-g049-mp159/
│
├── .dvc/                    # DVC configuration
├── .github/workflows/       # CI/CD workflows
├── app/
│   └── main.py              # FastAPI application
├── data/
│   └── raw/                 # Raw datasets
├── k8s/
│   ├── deployment.yaml      # Kubernetes deployment
│   └── service.yaml         # Kubernetes service
├── models/
│   └── model.joblib         # Trained model
├── predictions/
│   └── holdout_predictions.csv
├── reports/
│   └── findings.yaml        # Model findings and metrics
├── src/
│   └── mp159/               # ML pipeline modules
├── tests/                   # Automated tests
│
├── Dockerfile
├── dockerignore
├── mlflow.db
├── params.yaml
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Kirti832/scse3040-g049-mp159.git
cd scse3040-g049-mp159
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux/macOS:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open the API documentation:

```text
http://localhost:8000/docs
```

Health endpoint:

```text
http://localhost:8000/health
```

## 🚀 MLOps Pipeline

The project follows an end-to-end MLOps workflow:

1. **Data Auditing:** Examine datasets for quality and consistency.
2. **Data Preprocessing:** Clean and prepare the input data.
3. **Model Training:** Train machine learning models.
4. **Experiment Tracking:** Record experiments and model performance using MLflow.
5. **Model Selection:** Maintain the selected model artifact.
6. **Drift Monitoring:** Monitor incoming data for distribution changes.
7. **Model Retraining:** Support model updates when required.
8. **Inference:** Generate predictions through the FastAPI service.
9. **Deployment:** Package and deploy the application using Docker and Kubernetes.
10. **CI/CD:** Run automated tests through GitHub Actions.

## 🧪 Testing

Run the automated test suite using:

```bash
pytest
```

The tests cover the project modules and API functionality.

## 🐳 Docker

Build the Docker image:

```bash
docker build -t mp159-api:1.0 .
```

Run the container:

```bash
docker run -p 8000:8000 mp159-api:1.0
```

## ☸️ Kubernetes Deployment

The project includes Kubernetes deployment and service manifests.

Apply the deployment:

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

## 👥 Team Members

| Enrollment Number | Team Member |
|---|---|
| S24CSEU1269 | Aarushi Chakraborty |
| S24CSEU1416 | Himanshu Kumar |
| S24CSEU0012 | Kirti Narayan |

## 👨‍🏫 Academic Information

- **Course:** SCSE3040 – MLOps
- **Batch:** 25
- **Faculty:** Dr. Avantika Saklani
- **Group:** G049
- **Problem ID:** MP159

## 📌 Conclusion

This project demonstrates how machine learning can be integrated with modern MLOps practices to create a reproducible, testable, monitorable, and deployable air quality prediction system.

The implementation brings together machine learning, data versioning, experiment tracking, API development, containerization, orchestration, and automation in one complete workflow.
