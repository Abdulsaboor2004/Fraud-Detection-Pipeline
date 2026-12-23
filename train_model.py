"""
train_model.py  —  PHASE 1: train the fraud model (offline, from the CSV)
--------------------------------------------------------------------------
What this does, in order:
  1. Load Paysim.csv into Spark
  2. Keep only TRANSFER and CASH_OUT (the only types fraud appears in)
  3. Build the "balance error" clues + encode 'type'
  4. Split into train / test
  5. Handle the fraud imbalance with class weighting
  6. Train a Random Forest
  7. Evaluate it (confusion matrix, precision, recall, F1, AUPRC)
  8. Save the trained model to disk  ->  folder 'fraud_model'

Run it (inside the spark-env pocket):
    python train_model.py
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

# ---------- settings you can change ----------
CSV_FILE        = "Paysim.csv"   # your data file (note the capital P)
SAMPLE_FRACTION = 0.08           # ~500k rows for a fast first run. Set to 1.0 for ALL 6.3M
MODEL_OUT       = "fraud_model"  # folder the trained model is saved into
# ---------------------------------------------

# Start Spark, using all CPU cores. Quiet the log spam.
spark = (SparkSession.builder
         .appName("FraudTraining")
         .master("local[*]")
         .config("spark.sql.shuffle.partitions", "8")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

print("\n=== 1. Loading data ===")
df = spark.read.csv(CSV_FILE, header=True, inferSchema=True)
if SAMPLE_FRACTION < 1.0:
    df = df.sample(fraction=SAMPLE_FRACTION, seed=42)
print(f"Rows loaded: {df.count():,}")

print("\n=== 2. Keeping only TRANSFER and CASH_OUT ===")
df = df.filter(col("type").isin("TRANSFER", "CASH_OUT"))
print(f"Rows after filter: {df.count():,}")

print("\n=== 3. Building features (the balance-error clues) ===")
# For an honest transaction these come out ~0; for fraud they come out non-zero.
df = df.withColumn("errorBalanceOrig", col("newbalanceOrig") + col("amount") - col("oldbalanceOrg"))
df = df.withColumn("errorBalanceDest", col("oldbalanceDest") + col("amount") - col("newbalanceDest"))

print("\n=== 4. Splitting into train / test ===")
train, test = df.randomSplit([0.8, 0.2], seed=42)
train.cache(); test.cache()
print(f"Train rows: {train.count():,}   Test rows: {test.count():,}")

print("\n=== 5. Handling the fraud imbalance (class weights) ===")
total  = train.count()
frauds = train.filter(col("isFraud") == 1).count()
non    = total - frauds
# Balanced weighting: rare class (fraud) gets a much bigger weight.
w_fraud = total / (2.0 * frauds)
w_norm  = total / (2.0 * non)
train = train.withColumn("classWeight", when(col("isFraud") == 1, w_fraud).otherwise(w_norm))
print(f"Fraud rows in training: {frauds:,} of {total:,}  ->  fraud weight = {w_fraud:.1f}")

print("\n=== 6. Training the Random Forest ===")
# Pipeline = encode 'type' -> bundle features -> train model, all as one saved unit.
indexer   = StringIndexer(inputCol="type", outputCol="typeIndex", handleInvalid="keep")
assembler = VectorAssembler(
    inputCols=["typeIndex", "amount", "errorBalanceOrig", "errorBalanceDest"],
    outputCol="features")
rf = RandomForestClassifier(
    labelCol="isFraud", featuresCol="features", weightCol="classWeight",
    numTrees=100, maxDepth=10, seed=42)

model = Pipeline(stages=[indexer, assembler, rf]).fit(train)
print("Training done.")

print("\n=== 7. Evaluating on the held-back test data ===")
pred = model.transform(test)

tp = pred.filter((col("isFraud") == 1) & (col("prediction") == 1.0)).count()
fp = pred.filter((col("isFraud") == 0) & (col("prediction") == 1.0)).count()
tn = pred.filter((col("isFraud") == 0) & (col("prediction") == 0.0)).count()
fn = pred.filter((col("isFraud") == 1) & (col("prediction") == 0.0)).count()

precision = tp / (tp + fp) if (tp + fp) else 0.0
recall    = tp / (tp + fn) if (tp + fn) else 0.0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
auprc     = BinaryClassificationEvaluator(
    labelCol="isFraud", metricName="areaUnderPR").evaluate(pred)

print("\n  Confusion matrix (test set)")
print("  ---------------------------------------------")
print(f"   Fraud caught        (true positives) : {tp:,}")
print(f"   Fraud missed        (false negatives): {fn:,}")
print(f"   False alarms        (false positives): {fp:,}")
print(f"   Correctly cleared   (true negatives) : {tn:,}")
print("  ---------------------------------------------")
print(f"   Precision : {precision:.3f}   (of those flagged, how many were really fraud)")
print(f"   Recall    : {recall:.3f}   (of all real fraud, how much we caught)")
print(f"   F1        : {f1:.3f}")
print(f"   AUPRC     : {auprc:.3f}   (best single score for rare-fraud)")

print("\n  Which clues mattered most")
print("  ---------------------------------------------")
names = ["type", "amount", "errorBalanceOrig", "errorBalanceDest"]
importances = model.stages[-1].featureImportances.toArray()
for n, imp in sorted(zip(names, importances), key=lambda x: -x[1]):
    print(f"   {n:18s}: {imp:.3f}")

print("\n=== 8. Saving the model ===")
model.write().overwrite().save(MODEL_OUT)
print(f"Saved to folder: {MODEL_OUT}")

spark.stop()
print("\nDone.\n")
