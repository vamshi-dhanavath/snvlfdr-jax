import sys
import os
import numpy as np
import pandas as pd

def generate_synthetic_csv(output_path="example_data.csv", n_sites=10000, pi0=0.9, depth=100, q_score=30, theta=0.2):
    """
    Generates a synthetic CSV file mimicking SNV data.
    """
    print(f"Generating synthetic data with {n_sites} sites...")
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
            counts = np.random.multinomial(depth, [1-e, e/3, e/3, e/3])
            ref_counts[i] = counts[0]
            alt_counts[i] = counts[1]
        else:
            # Alt: Mixture model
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
    
    # Add a 'True_State' column for validation (not used by model, but good for checking)
    df['TRUE_STATE'] = ['Alt' if x else 'Null' for x in is_alt]
    
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")
    return output_path

if __name__ == "__main__":
    generate_synthetic_csv()
