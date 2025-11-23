import jax
import jax.numpy as jnp
from . import core

def fit_em(data, initial_pi0=0.9, max_iter=100, tol=1e-6, grid_points=100):
    """
    Fit the SNVLFDR model using EM algorithm to estimate pi0.
    
    Args:
        data: Dictionary with JAX arrays (ref_counts, alt_counts, total_counts, error_rates)
        initial_pi0: Initial guess for pi0
        max_iter: Maximum iterations
        tol: Convergence tolerance
        grid_points: Number of points for theta grid integration
        
    Returns:
        pi0: Estimated pi0
        lfdr: Array of LFDR values
    """
    ref_counts = data['ref_counts']
    alt_counts = data['alt_counts']
    total_counts = data['total_counts']
    error_rates = data['error_rates']
    
    # Define grid for theta (0 to 1)
    # Avoid 0 and 1 to prevent log(0) issues if not handled, though core handles it.
    # Usually somatic mutations are low frequency, but we cover full range.
    grid_thetas = jnp.linspace(0.001, 0.999, grid_points)
    
    # Pre-calculate likelihoods as they don't depend on pi0
    null_ll = core.calculate_null_likelihood(ref_counts, total_counts, error_rates)
    alt_ll = core.calculate_alt_likelihood(ref_counts, alt_counts, total_counts, error_rates, grid_thetas)
    
    pi0 = initial_pi0
    
    for i in range(max_iter):
        # E-step: Calculate LFDR (posterior probability of H0)
        lfdr = core.estimate_lfdr(null_ll, alt_ll, pi0)
        
        # M-step: Update pi0
        # pi0 is the prior probability of H0.
        # MLE for pi0 is the mean of the posteriors (LFDRs).
        new_pi0 = jnp.mean(lfdr)
        
        # Check convergence
        if jnp.abs(new_pi0 - pi0) < tol:
            pi0 = new_pi0
            break
            
        pi0 = new_pi0
        
    # Final LFDR calculation
    lfdr = core.estimate_lfdr(null_ll, alt_ll, pi0)
    
    return pi0, lfdr
