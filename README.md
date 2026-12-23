# Real Time Big Data (Fraud Detection) Pipeline

I built an open-source streaming fraud-detection system (built on Apache Kafka, Apache Spark, and PostgreSQL). 

It trains a machine-learning model on mobile-money transaction data, then scores transactions **in real time** as they flow through the pipeline, flagging suspected fraud into a database.

Built as a big-data analytics project using the PaySim dataset (~6.3M synthetic mobile-money transactions). Credits to owner of dataset.

---

## Architecture

The system runs as two phases:

**Phase 1 || Training (offline)**
Loads the PaySim data into Spark, engineers fraud-detection features, trains a Random Forest classifier, evaluates it, and saves the trained model to disk.

**Phase 2 || Live scoring (streaming)**
A producer replays transactions into Kafka. Spark Structured Streaming reads them in real time, rebuilds the same features, loads the saved model, scores each transaction, and writes flagged frauds into PostgreSQL. A dashboard reads from Postgres.

```
PaySim CSV  >  Producer  >  Kafka  >  Spark (scores w/ saved model)  >  PostgreSQL  >  Dashboard
```

Kafka and PostgreSQL run in Docker. Spark and the model run locally via PySpark.

---

## Tech stack

- **Apache Kafka** || real-time transaction stream
- **Apache Spark (PySpark) + MLlib** || distributed processing and the fraud model
- **PostgreSQL** || storage for flagged frauds
- **Docker Compose** || runs Kafka and Postgres
- **Python 3.12** || producer, training, and scoring scripts

---

## The model

Fraud in PaySim only occurs in `TRANSFER` and `CASH_OUT` transactions, so the pipeline filters to those. The key engineered features are **balance-error** signals that measure whether the money reconciles:

- `errorBalanceOrig = newbalanceOrig + amount - oldbalanceOrg`
- `errorBalanceDest = oldbalanceDest + amount - newbalanceDest`

For legitimate transactions these are ~0; for fraud they are non-zero. A Random Forest is trained with class weighting to handle the severe imbalance (~0.13% of transactions are fraud). Evaluation uses precision, recall, F1, and AUPRC || not accuracy, which is misleading on imbalanced data.

**Feature importance** confirms the approach: the two balance-error features account for roughly 89% of the model's decisions.

---

## Setup

### Prerequisites
- Docker Desktop
- Java 17 (Temurin JDK)
- Python 3.12

### 1. Get the data
Download the PaySim dataset from [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1), unzip it, and place the CSV in the project folder renamed to `Paysim.csv`.

### 2. Start Kafka and Postgres
```bash
docker compose up -d
```

### 3. Set up the Python environment
```bash
python -m venv spark-env
# Windows:
.\spark-env\Scripts\activate
pip install pyspark pandas==2.2.3 pyarrow kafka-python
```

### 4. Train the model
```bash
python train_model.py
```
This trains on a sample by default (`SAMPLE_FRACTION` in the script; set to `1.0` for the full dataset) and saves the model to a `fraud_model/` folder.

---

## Project structure

```
.
├── docker-compose.yml     # Kafka + Postgres services
├── producer.py            # Streams PaySim transactions into Kafka
├── train_model.py         # Phase 1: trains and saves the fraud model
├── README.md
└── .gitignore
```

---

## Notes

- The dataset (`Paysim.csv`), the Python environment (`spark-env/`), and the trained model (`fraud_model/`) are excluded from version control || see `.gitignore`. Re-create them by downloading the data and running the setup steps above.
- On Windows, Spark requires `winutils.exe` and `hadoop.dll` for local file operations. Place them in `C:\hadoop\bin`, set `HADOOP_HOME=C:\hadoop`, and add `C:\hadoop\bin` to `PATH`.

---

## Roadmap

- [x] Phase 1 || model training and evaluation is done 
WORKING ON this:
- [ ] Phase 2 || live Kafka → Spark Streaming → Postgres scoring
- [ ] Dashboard for live fraud monitoring
- [ ] Throughput / latency benchmarking (single-core vs multi-core)
