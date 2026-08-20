# Linux Syscall Anomaly Detection

A host-based anomaly detection project that uses Linux system-call traces to model normal process behaviour and identify activity that significantly deviates from a benign baseline.

## Project Aim

The aim of this project was to implement and evaluate a lightweight host anomaly detector using system-call behaviour.

Rather than training a traditional binary classifier on both benign and malicious samples, the system builds a statistical model of normal behaviour from benign traces and flags new traces when their behaviour differs significantly from that baseline.

## Threat Model

The project considers a local adversary who introduces or executes anomalous binaries on a Linux host.

The assumption is that suspicious binaries may exhibit unusual runtime behaviour through different sequences or frequencies of system calls compared with trusted programs.

The detector therefore treats significant statistical deviation from the learned benign baseline as suspicious behaviour requiring further investigation.

## How the System Works

The detection pipeline consists of the following stages:

```text
Linux Program
     ↓
System-call collection with strace
     ↓
Trace parsing
     ↓
Syscall feature extraction
     ↓
Variance-based feature selection
     ↓
PCA dimensionality reduction
     ↓
Benign statistical baseline
     ↓
Mahalanobis distance
     ↓
Threshold comparison
     ↓
Benign / Anomalous
```

## 1. System-Call Collection

System-call traces were collected in a Linux environment using `strace`.

Benign traces were generated from normal utilities and workloads including:

* `ls`
* `cat`
* `echo`
* `find`
* simple Python scripts

Simulated anomalous workloads were also created, including behaviour such as repeated directory creation and unusual process activity.

The collected traces were processed so that only system-call names were retained and stored as `.sys` files.

## 2. Trace Parsing

The Python implementation parses trace files and extracts ordered syscall names.

For example, a raw trace containing system calls such as:

```text
openat(...)
read(...)
read(...)
close(...)
```

is transformed into a sequence similar to:

```text
openat
read
read
close
```

These sequences are then used for feature extraction.

## 3. Feature Extraction

Each trace is converted into a numerical representation based primarily on syscall-frequency features.

The implementation supports:

* unigram syscall frequencies
* optional bigram frequencies

Unigrams represent individual syscall usage.

Bigrams can represent pairs of consecutive system calls, allowing some sequential behaviour to be captured.

The resulting counts are normalised so traces of different lengths can be compared more effectively.

## 4. Feature Selection

A `VarianceThreshold` filter is used to remove near-constant features.

Features that show almost no variation across the benign training traces provide little information for distinguishing behaviour and can also create numerical problems later in the pipeline.

Removing these features reduces unnecessary dimensions before PCA is applied.

## 5. Principal Component Analysis

Principal Component Analysis (PCA) is applied after feature selection.

PCA reduces the feature space while retaining the most useful variation present in the benign traces.

The number of PCA components is selected safely according to the number of available samples and features.

The implementation prevents the number of components from exceeding:

```text
number of training samples - 1
```

This was particularly important because the experiment used a relatively small benign training set.

## 6. Benign Behavioural Baseline

The anomaly model is trained using only benign traces.

After preprocessing and PCA transformation, the system calculates statistical properties of the benign feature vectors.

These include:

* mean behaviour
* feature standard deviation
* covariance between dimensions

These statistics form the normal behavioural baseline against which new traces are compared.

## 7. Mahalanobis-Distance Detection

Mahalanobis distance is used as the anomaly score.

Unlike ordinary Euclidean distance, Mahalanobis distance considers both:

* differences from the mean
* covariance between features

Conceptually:

```text
Behaviour close to benign baseline
                ↓
        Low anomaly score

Behaviour far from benign baseline
                ↓
        High anomaly score
```

A higher score therefore indicates that a trace differs more strongly from the behaviour observed in the benign training data.

## Numerical Stability

Two additional measures were implemented to improve numerical stability.

### Covariance regularisation

A small regularisation value is added to the covariance matrix before inversion.

This reduces problems caused by singular or poorly conditioned covariance matrices.

### Minimum standard-deviation floor

A minimum standard deviation is applied during feature standardisation.

This prevents dimensions with extremely small variance from producing disproportionately large anomaly scores.

If normal matrix inversion fails, the implementation can also use the pseudoinverse.

## Detection Threshold

After the benign baseline is trained, Mahalanobis scores are calculated for the benign training samples.

The detection threshold is set at the:

```text
95th percentile of benign training scores
```

A new trace is classified using:

```text
score <= threshold → benign

score > threshold  → anomalous
```

This means the threshold is derived from the observed benign training distribution rather than being manually hard-coded.

## Evaluation

The reported experiment used:

```text
Training traces:
9 benign traces

Test traces:
2 anomalous traces
1 benign trace
```

The PCA-reduced benign training data produced a Mahalanobis-distance threshold of approximately:

```text
7.04
```

Both anomalous traces produced scores substantially above the threshold and were correctly identified as anomalies.

The benign test trace produced a score close to the threshold after similar longer-running benign behaviour was added to the training data.

This showed that the composition of the benign baseline strongly affects anomaly-detection behaviour.

## What I Implemented

The project involved implementing the complete detection pipeline in Python, including:

* parsing Linux `strace` output
* extracting syscall sequences
* loading multiple trace files
* building a syscall vocabulary
* generating normalised syscall-frequency vectors
* applying variance-based feature selection
* reducing dimensions using PCA
* standardising transformed features
* calculating covariance statistics
* applying covariance regularisation
* calculating Mahalanobis-distance anomaly scores
* calculating a percentile-based detection threshold
* classifying test traces as benign or anomalous
* exporting detection results to CSV

## Project Structure

```text
linux-syscall-anomaly-detection/
│
├── detect_syscalls.py
├── anomaly.sh
├── requirements.txt
├── architecture.png
├── README.md
└── .gitignore
```

When running experiments locally, the program also uses:

```text
benign_traces/
test_traces/
results/
```

## Running the Project

### Create a virtual environment

```bash
python3 -m venv venv
```

### Activate it

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Prepare traces

Place benign training traces inside:

```text
benign_traces/
```

Place evaluation traces inside:

```text
test_traces/
```

Test files use the following naming convention:

```text
anom_*    → anomalous trace
benign_*  → benign trace
```

### Run

```bash
python3 detect_syscalls.py --real
```

Detection results are written to the `results/` directory.

## Technologies Used

* Python 3
* Linux
* `strace`
* NumPy
* pandas
* SciPy
* scikit-learn
* Principal Component Analysis
* Mahalanobis distance
* statistical anomaly detection

## What I Learned

### Linux system-call monitoring

I learned how Linux programs interact with the operating system through system calls and how `strace` can be used to observe this behaviour.

### Turning security telemetry into features

Raw syscall traces cannot directly be used by a statistical model.

I learned how to parse system-call activity and convert it into numerical frequency-based features suitable for analysis.

### Behavioural anomaly detection

The project demonstrated how a detector can be trained using only normal behaviour instead of requiring labelled examples of every possible attack.

New behaviour can then be evaluated according to how far it deviates from the benign baseline.

### PCA and dimensionality reduction

I learned why high-dimensional feature spaces can create problems when working with small datasets and how PCA can reduce those dimensions before anomaly scoring.

### Mahalanobis distance

I learned how Mahalanobis distance differs from ordinary distance measures by considering covariance between variables.

This made it suitable for comparing new behavioural observations against a multivariate benign baseline.

### Numerical stability

Implementing covariance-based detection also showed me practical problems that are not obvious from the mathematical formula alone.

I had to account for:

* near-zero variance
* covariance inversion
* limited training samples
* high-dimensional data

I addressed these using feature filtering, PCA, covariance regularisation, a standard-deviation floor, and pseudoinverse fallback.

### Importance of the benign baseline

One of the main lessons from the experiment was that anomaly detection depends strongly on the quality and diversity of the normal baseline.

A legitimate process can appear anomalous if its behaviour is poorly represented in the benign training set.

Adding more representative benign behaviour improved the classification of the benign test trace.

## Limitations

This was an experimental implementation rather than a production host intrusion-detection system.

Important limitations include:

* only nine benign traces were used in the reported evaluation
* only three test traces were used
* anomalous behaviour was simulated
* results depend strongly on how representative the benign baseline is
* the threshold was derived from a small training population
* syscall-frequency representations cannot capture all aspects of program behaviour
* PCA and covariance estimates are affected by limited sample size

The results should therefore be interpreted as a demonstration of the anomaly-detection approach rather than evidence of production-level detection performance.

## Future Work

Reasonable extensions of the work would include:

* collecting a much larger and more diverse benign dataset
* testing against real malicious executable behaviour
* comparing unigram and bigram representations systematically
* evaluating alternative threshold-selection methods
* measuring false-positive rates using larger benign test sets
* comparing Mahalanobis distance with other anomaly-detection techniques
* analysing how the detector performs against previously unseen workloads

## Key Takeaway

This project demonstrated how Linux system-call telemetry can be transformed into a statistical behavioural baseline and used for host anomaly detection.

The most important technical lesson was that anomaly detection depends not only on the scoring algorithm, but also on:

```text
Trace quality
      +
Feature representation
      +
Dimensionality reduction
      +
Stable statistical modelling
      +
Representative benign training data
      +
Threshold selection
```

The project gave me practical experience connecting operating-system behaviour, Python-based data processing, statistical modelling, and host-security detection.
