import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from snvlfdr import model, io as snv_io
import time

def generate_synthetic_data(n_sites=10000, pi0=0.9, depth=100, q_score=30, theta=0.2):
    np.random.seed(42)
    
    # Error rate
    e = 10**(-q_score/10.0)
    
    # True state (0=Null, 1=Alt)
    is_alt = np.random.random(n_sites) > pi0
    
    ref_counts = np.zeros(n_sites, dtype=int)
    alt_counts = np.zeros(n_sites, dtype=int)
    
    for i in range(n_sites):
        if not is_alt[i]:
            # Null: P(Ref) = 1-e, P(Alt) = e/3
            # We simulate Ref vs Alt (ignoring other errors for simplicity of count)
            # R ~ Binom(depth, 1-e)
            # M ~ Binom(depth - R, e/3 / (e)) ? No.
            # Better: Multinomial(depth, [1-e, e/3, e/3, e/3])
            counts = np.random.multinomial(depth, [1-e, e/3, e/3, e/3])
            ref_counts[i] = counts[0]
            alt_counts[i] = counts[1] # Specific Alt
        else:
            # Alt: P(Ref) = (1-theta)(1-e) + theta(e/3)
            # P(Alt) = theta(1-e) + (1-theta)(e/3)
            p_ref = (1-theta)*(1-e) + theta*(e/3)
            p_alt = theta*(1-e) + (1-theta)*(e/3)
            p_others = 1.0 - p_ref - p_alt
            if p_others < 0: p_others = 0
            
            counts = np.random.multinomial(depth, [p_ref, p_alt, p_others/2, p_others/2])
            ref_counts[i] = counts[0]
            alt_counts[i] = counts[1]
            
    df = pd.DataFrame({
        'CHR': ['chr1'] * n_sites,
        'POS': np.arange(n_sites),
        'REF_COUNT': ref_counts,
        'ALT_COUNT': alt_counts,
        'QUALITY': [q_score] * n_sites
    })
    
    return df, is_alt

def run_validation():
    print("Generating synthetic data...")
    n_sites = 10000
    true_pi0 = 0.9
    df, is_alt = generate_synthetic_data(n_sites=n_sites, pi0=true_pi0)
    
    # Save to CSV
    csv_path = "tests/synthetic.csv"
    # Ensure directory exists
    os.makedirs("tests", exist_ok=True)
    df.to_csv(csv_path, index=False)
    
    print("Loading data...")
    data = snv_io.load_data(csv_path)
    
    print("Running JAX model...")
    start = time.time()
    est_pi0, lfdr = model.fit_em(data)
    lfdr.block_until_ready()
    duration = time.time() - start
    
    print(f"True pi0: {true_pi0}")
    print(f"Estimated pi0: {est_pi0:.4f}")
    print(f"Time for {n_sites} sites: {duration:.4f}s")
    
    # Check accuracy
    lfdr_np = np.array(lfdr)
    mean_lfdr_h0 = np.mean(lfdr_np[~is_alt])
    mean_lfdr_h1 = np.mean(lfdr_np[is_alt])
    
    print(f"Mean LFDR for Null sites: {mean_lfdr_h0:.4f} (Expected ~1.0)")
    print(f"Mean LFDR for Alt sites: {mean_lfdr_h1:.4f} (Expected ~0.0)")
    
    if abs(est_pi0 - true_pi0) < 0.05:
        print("SUCCESS: pi0 estimation is accurate.")
    else:
        print("WARNING: pi0 estimation is off.")

if __name__ == "__main__":
    run_validation()
