# benchmark_latency.py — замер задержки инференса (уровень 2)
import statistics
import sys
import time

import requests

URL = "http://localhost:8000/predict"
N = 200
TIMEOUT = 5

PAYLOAD = {
    "Type": "M",
    "Air temperature [K]": 298.4,
    "Process temperature [K]": 308.7,
    "Rotational speed [rpm]": 1420.0,
    "Torque [Nm]": 78.5,
    "Tool wear [min]": 245,
}

def one_request():
    start = time.perf_counter()
    r = requests.post(URL, json=PAYLOAD, timeout=TIMEOUT)
    elapsed = (time.perf_counter() - start) * 1000
    if r.status_code != 200:
        print(f"HTTP {r.status_code}: {r.text[:500]}")
        sys.exit(1)
    return elapsed

def main():
    for _ in range(20):          # прогрев: соединение + загрузка модели
        one_request()

    latencies = [one_request() for _ in range(N)]
    lat_sorted = sorted(latencies)
    p95 = lat_sorted[int(0.95 * len(lat_sorted)) - 1]

    print(f"Запросов: {N}")
    print(f"Медиана: {statistics.median(latencies):.2f} ms")
    print(f"p95:     {p95:.2f} ms")
    print(f"max:     {max(latencies):.2f} ms")
    print(f"Норматив < 50 ms: {'ВЫПОЛНЕН' if p95 < 50 else 'НАРУШЕН'}")

if __name__ == "__main__":
    main()
