# loop_test.py
import random
import time
from flowcept import Flowcept, flowcept_task


@flowcept_task
def add(x, y):
    return x + y


@flowcept_task
def multiply(x, y):
    time.sleep(random.uniform(0.1, 0.3))  # simulate some work
    return x * y


@flowcept_task
def compute(a, b, c):
    time.sleep(random.uniform(0.1, 0.5))
    return (a + b) * c


if __name__ == "__main__":
    with Flowcept(workflow_name="loop_test", check_safe_stops=False):
        for i in range(100):
            x = random.randint(1, 100)
            y = random.randint(1, 100)
            z = random.randint(1, 100)

            r1 = add(x, y)
            r2 = multiply(x, y)
            r3 = compute(x, y, z)

            print(f"[{i+1}/100] add={r1}, multiply={r2}, compute={r3}")

    print("Done! Data sent to Mofka and dumped to buffer file.")