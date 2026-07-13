# 🌐 Multi-Agent Supply Chain Optimization System

![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU_Optimized-ee4c2c.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.103.0-009688.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.26.0-FF4B4B.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

An advanced, AI-driven Supply Chain Optimization System built to forecast demand, detect anomalies, model network risks via Graph Neural Networks (GNN), and optimize inventory using Reinforcement Learning (RL). 

This system is specifically architected to be highly efficient, relying on CPU-optimized micro-models that can run entirely on standard hardware without requiring heavy GPU clusters.

---

## 🚀 Key Features

*   **📈 Demand Forecasting (Micro-LSTM)**
    *   Predicts future order volumes using a highly optimized PyTorch LSTM.
    *   Implements first-order differencing to handle real-world non-stationary data and trend shifts.
    *   Easily beats naive persistence baselines with an R² of > 0.94.
*   **🕵️ Anomaly Detection (Isolation Forest)**
    *   Scans supply chain transactions to identify late delivery risks and fraudulent/anomalous shipping patterns.
*   **🕸️ Network Risk Modeling (GNN)**
    *   Constructs a synthetic supply chain graph (Market → Region → Customer Segment) using NetworkX.
    *   Utilizes PyTorch Geometric (GCN) to classify nodes and predict cascading disruption impacts.
*   **🤖 Inventory Optimization (Reinforcement Learning)**
    *   Custom OpenAI Gymnasium environment for dynamic inventory management.
    *   Trains a Stable-Baselines3 PPO agent to balance "reorder quantity" and "reorder timing" against holding and stockout costs.
*   **⏱️ What-If Simulation Engine (SimPy)**
    *   Event-driven simulation allowing users to inject scenarios (e.g., "Supplier delayed by 2 weeks") and measure the ripple effect across the supply chain.
*   **💻 Full-Stack Application**
    *   **Backend:** FastAPI providing RESTful endpoints for all ML models and simulators.
    *   **Frontend:** Streamlit dashboard featuring interactive Altair/Plotly visualizations.

---

## 🏗️ Architecture

```mermaid
graph TD;
    A[Raw Data] --> B(Data Ingestion & Transformation);
    B --> C(Demand Forecasting LSTM);
    B --> D(Anomaly Detection);
    B --> E(Network GNN);
    C --> F(RL Inventory Optimizer);
    D --> F;
    E --> F;
    F --> G(SimPy What-If Engine);
    G <--> H[FastAPI Backend];
    H <--> I[Streamlit Dashboard];
```

---

## 📁 Repository Structure

```text
Supply-Chain-Optimization/
├── api/                        # FastAPI Backend endpoints
├── artifacts/                  # Serialized models, scalers, and metrics
├── data/                       # Raw dataset directory
├── logs/                       # System execution logs
├── mlruns/                     # MLflow local tracking
├── src/
│   ├── components/
│   │   ├── anomaly_detection.py
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   ├── demand_forecasting.py
│   │   ├── network_gnn.py
│   │   ├── rl_optimizer.py
│   │   └── simulation.py
│   ├── logger.py               # Custom logging configuration
│   ├── exception.py            # Custom exception handling
│   └── utils.py                # Helper functions (metrics, I/O)
├── streamlit_app/              # Frontend UI
├── docker-compose.yml          # Multi-container orchestration
├── Dockerfile                  # Container definition
├── requirements.txt            # Python dependencies
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/Supply-Chain-Optimization.git
cd Supply-Chain-Optimization
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Provide the Data
Ensure the `DataCoSupplyChainDataset.csv` is placed inside the `data/` directory.

---

## 🧠 Running the ML Pipeline

You can run individual components of the pipeline to train models and generate artifacts. The pipeline strictly handles data preprocessing, training, and serializing models to the `artifacts/` folder.

```bash
# 1. Ingest Data
python -m src.components.data_ingestion

# 2. Transform Data
python -m src.components.data_transformation

# 3. Train Demand Forecasting LSTM
python -m src.components.demand_forecasting

# 4. Train Anomaly Detection
python -m src.components.anomaly_detection

# 5. Train Network GNN
python -m src.components.network_gnn

# 6. Train RL Agent
python -m src.components.rl_optimizer
```

---

## 🌐 Running the Application (Docker)

The easiest way to spin up both the FastAPI backend and the Streamlit frontend is using Docker Compose.

```bash
docker-compose up --build
```
*   **FastAPI Docs:** `http://localhost:8000/docs`
*   **Streamlit UI:** `http://localhost:8501`

*(Alternatively, you can run them locally using `uvicorn api.main:app --reload` and `streamlit run streamlit_app/app.py`).*

---

## 📊 Dataset
This project uses the [DataCo Smart Supply Chain for Big Data Analysis](https://data.mendeley.com/datasets/8gx2fvg2k6/5) dataset, which contains real-world logistics and supply chain data, making it ideal for forecasting, anomaly detection, and routing optimization.

---

## 🛠️ Tech Stack
*   **Data Processing:** Pandas, NumPy, Scikit-learn
*   **Deep Learning:** PyTorch, PyTorch Geometric
*   **Reinforcement Learning:** Stable-Baselines3, Gymnasium
*   **Simulation & Graphs:** SimPy, NetworkX
*   **Deployment:** FastAPI, Streamlit, Docker
*   **MLOps:** MLflow, GitHub Actions

---
*Built with precision to optimize supply chains through AI.*
