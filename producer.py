"""
producer.py
-----------
Reads the PaySim CSV one row at a time and pushes each transaction
into Kafka, as if the payments were happening live right now.

This is the "source" station of your pipeline. Run it and watch
transactions stream into Kafka.
"""

import csv
import json
import time
from kafka import KafkaProducer

# ---------- settings you can change ----------
CSV_FILE = "Paysim.csv"     # the data file, sitting in this same folder (capital P)
TOPIC    = "transactions"   # the Kafka channel we send into
LIMIT    = 2000             # how many rows to send this run. Set to None to stream ALL 6.3M
SLEEP    = 0.02             # pause between sends in seconds. Smaller = faster. 0 = full speed
# ---------------------------------------------

# Connect to the Kafka that's running inside Docker.
# Each transaction is turned into JSON text before being sent.
producer = KafkaProducer(
    bootstrap_servers="localhost:9092",
    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
)

print(f"Connected to Kafka. Streaming '{CSV_FILE}' into topic '{TOPIC}'...\n")

sent = 0
frauds = 0
start = time.time()

try:
    with open(CSV_FILE, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            producer.send(TOPIC, row)          # push one transaction into Kafka
            sent += 1

            # Fraud rows are rare (~0.13%), so flag them when they go by
            if row.get("isFraud") == "1":
                frauds += 1
                print(f"  [{sent}]  >>> FRAUD sent   type={row['type']}  amount={row['amount']}")
            elif sent % 200 == 0:
                print(f"  [{sent}]  ...{sent} transactions sent")

            if LIMIT and sent >= LIMIT:
                break

            time.sleep(SLEEP)

    producer.flush()
    elapsed = time.time() - start
    print(f"\nDone. Sent {sent} transactions ({frauds} of them fraud) in {elapsed:.1f}s.")

except FileNotFoundError:
    print(f"ERROR: Could not find '{CSV_FILE}'. Make sure it's in this folder, named exactly that.")
except KeyboardInterrupt:
    producer.flush()
    print(f"\nStopped early. Sent {sent} transactions before you pressed Ctrl+C.")
finally:
    producer.close()
