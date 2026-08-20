Host Anomaly Project
Run with:
  source venv/bin/activate
  python3 detect_syscalls.py --real
Traces:
  Place benign traces in benign_traces/ and test traces in test_traces/.
  Name test anomalies with prefix anom_ and benign tests with prefix benign_.
Output:
  results/detection_results_pca.csv
