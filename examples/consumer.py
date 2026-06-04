# consumer.py
import json
import mochi.mofka.client as mofka
from mochi.mofka.client import AdaptiveBatchSize

driver = mofka.MofkaDriver(group_file="/home/hjajula/mofka/mofka.json")
topic = driver.open_topic("my_topic")

consumer = topic.consumer(
    name="test_consumer",
    batch_size=AdaptiveBatchSize
)

print("Listening for messages... (Ctrl+C to stop)")
count = 0
try:
    while True:
        event = consumer.pull().wait()
        message = event.metadata  # already a dict, no json.loads needed
        print(f"[{count+1}] {json.dumps(message, indent=2)}")
        count += 1
except KeyboardInterrupt:
    print(f"\nDone. Received {count} messages total.")