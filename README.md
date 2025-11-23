# SNVLFDR-JAX

High-performance implementation of the SNVLFDR algorithm using JAX.

## Overview
SNVLFDR-JAX is a Python library for estimating the Local False Discovery Rate (LFDR) of Single Nucleotide Variants (SNVs) using an Empirical Bayes approach. It leverages JAX for hardware acceleration and massive parallelism.

## Installation

### Prerequisites
- Python 3.10+
- JAX
- Pandas
- Scipy
- Typer

### Install from source
```bash
pip install .
```

## Quick Start (Testing with Synthetic Data)

You can generate a synthetic dataset and run the tool immediately to see it in action.

1.  **Generate Data**:
    ```bash
    python examples/generate_data.py
    ```
    This creates `example_data.csv` with 10,000 sites.

2.  **Run SNVLFDR**:
    ```bash
    python -m snvlfdr.cli run --input example_data.csv --output results.csv
    ```

3.  **Check Results**:
    The `results.csv` will contain the calculated LFDR for each site.

## Docker Usage

To run the tool using Docker (recommended for Windows users to avoid `pysam` issues):

1.  **Build the image**:
    ```bash
    docker build -t snvlfdr .
    ```

2.  **Run with data**:
    Mount your data directory to `/data` in the container:
    ```bash
    docker run -v $(pwd):/data snvlfdr run --input /data/example_data.csv --output /data/results.csv
    ```

## Input Format
The input file should be a CSV with the following columns:
- `CHR`: Chromosome
- `POS`: Position
- `REF_COUNT`: Reference allele count
- `ALT_COUNT`: Alternative allele count
- `QUALITY`: Phred-scaled quality score (e.g., mapping quality or base quality)

## Features
- **JAX-accelerated**: Vectorized likelihood calculations and EM algorithm.
- **Empirical Bayes**: Estimates the null probability ($\pi_0$) from the data.
- **Grid Integration**: Numerical integration for the alternative hypothesis.

## License
MIT
