import pandas as pd
import jax.numpy as jnp
import numpy as np

def phred_to_error_prob(q_score):
    """
    Convert Phred quality score to error probability.
    e = 10^(-Q/10)
    """
    return 10.0 ** (-q_score / 10.0)

try:
    import pysam
except ImportError:
    pysam = None

def load_bam(bam_path: str):
    """
    Load data from a BAM file.
    Extracts counts and quality scores for all sites.
    
    Returns:
        data: Dictionary containing JAX arrays.
    """
    if pysam is None:
        raise ImportError("pysam is not installed. Please install it to read BAM files.")
        
    # Open BAM file
    # We need to iterate over the whole file or specific regions.
    # For now, we'll iterate over all reads and build a pileup.
    # Note: This can be slow for large BAMs.
    
    ref_counts = []
    alt_counts = []
    qualities = []
    chroms = []
    positions = []
    
    with pysam.AlignmentFile(bam_path, "rb") as bamfile:
        # Iterate over pileup columns
        for pileupcolumn in bamfile.pileup():
            chrom = pileupcolumn.reference_name
            pos = pileupcolumn.reference_pos
            
            # Get reference base (if available, otherwise we might need a reference fasta)
            # Without reference fasta, we can't know which is Ref and which is Alt easily
            # unless we assume the majority is Ref or use the MD tag.
            # For this implementation, we will assume we have a way to know Ref.
            # Actually, pileupcolumn doesn't give Ref base directly without reference file.
            # We will use a simplified approach: Most frequent base is Ref, second is Alt.
            # OR we require a reference genome.
            
            # For the purpose of this task, let's assume we are looking for SNVs and 
            # we can infer Ref from the reads if majority match.
            
            bases = [read.alignment.query_sequence[read.query_position] 
                     for read in pileupcolumn.pileups if not read.is_del and not read.is_refskip]
            
            if not bases:
                continue
                
            # Count bases
            from collections import Counter
            counts = Counter(bases)
            
            # Simple heuristic: Most common is Ref
            if len(counts) < 2:
                # Only one base type found, likely Ref
                r_count = len(bases)
                a_count = 0
                # Quality: average quality of all bases
                quals = [read.alignment.query_qualities[read.query_position] 
                         for read in pileupcolumn.pileups if not read.is_del and not read.is_refskip]
                q_score = np.mean(quals) if quals else 0
            else:
                most_common = counts.most_common(2)
                ref_base = most_common[0][0]
                alt_base = most_common[1][0]
                
                r_count = counts[ref_base]
                a_count = counts[alt_base]
                
                # Quality: weighted average or just average of all?
                # The math says Qi is weighted average of Base Quality and Mapping Quality.
                # For simplicity here, we take average Base Quality of all reads at this site.
                quals = [read.alignment.query_qualities[read.query_position] 
                         for read in pileupcolumn.pileups if not read.is_del and not read.is_refskip]
                q_score = np.mean(quals) if quals else 0
            
            ref_counts.append(r_count)
            alt_counts.append(a_count)
            qualities.append(q_score)
            chroms.append(chrom)
            positions.append(pos)
            
    # Convert to arrays
    ref_counts = jnp.array(ref_counts, dtype=jnp.float32)
    alt_counts = jnp.array(alt_counts, dtype=jnp.float32)
    quality = np.array(qualities)
    
    error_rates = jnp.array(phred_to_error_prob(quality), dtype=jnp.float32)
    total_counts = ref_counts + alt_counts
    
    df = pd.DataFrame({
        'CHR': chroms,
        'POS': positions,
        'REF_COUNT': ref_counts,
        'ALT_COUNT': alt_counts,
        'QUALITY': quality
    })
    
    return {
        'ref_counts': ref_counts,
        'alt_counts': alt_counts,
        'total_counts': total_counts,
        'error_rates': error_rates,
        'df': df
    }

def load_data(file_path: str):
    """
    Load data from a CSV or BAM file.
    """
    if file_path.endswith('.bam'):
        return load_bam(file_path)
        
    df = pd.read_csv(file_path)
    
    # Validate columns
    required_cols = ['REF_COUNT', 'ALT_COUNT', 'QUALITY']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
            
    ref_counts = jnp.array(df['REF_COUNT'].values, dtype=jnp.float32)
    alt_counts = jnp.array(df['ALT_COUNT'].values, dtype=jnp.float32)
    quality = df['QUALITY'].values
    
    # Calculate error rates
    error_rates = jnp.array(phred_to_error_prob(quality), dtype=jnp.float32)
    
    # Total counts (assuming only ref and alt are relevant for depth, or if provided)
    # If TOTAL_COUNT is in columns, use it. Else R+M.
    if 'TOTAL_COUNT' in df.columns:
        total_counts = jnp.array(df['TOTAL_COUNT'].values, dtype=jnp.float32)
    else:
        total_counts = ref_counts + alt_counts
        
    return {
        'ref_counts': ref_counts,
        'alt_counts': alt_counts,
        'total_counts': total_counts,
        'error_rates': error_rates,
        'df': df # Keep original dataframe for metadata
    }

def save_results(df: pd.DataFrame, lfdr_values, output_path: str):
    """
    Save results to CSV.
    """
    # Convert JAX array to numpy
    lfdr_np = np.array(lfdr_values)
    
    df['LFDR'] = lfdr_np
    df.to_csv(output_path, index=False)
