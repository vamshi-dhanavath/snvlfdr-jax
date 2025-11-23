import jax
import jax.numpy as jnp
import jax.scipy.special

@jax.jit
def calculate_null_likelihood(ref_counts, total_counts, error_rates):
    """
    Calculate log P(X | H0).
    H0: theta = 0.
    P(Ref) = 1 - e
    P(NonRef) = e
    Each specific NonRef base has probability e/3.
    
    Args:
        ref_counts: Array of shape (N,)
        total_counts: Array of shape (N,)
        error_rates: Array of shape (N,)
        
    Returns:
        log_likelihoods: Array of shape (N,)
    """
    e = jnp.clip(error_rates, 1e-10, 1.0 - 1e-10)
    
    log_p_ref = jnp.log(1.0 - e)
    log_p_err = jnp.log(e / 3.0)
    
    # P(X|H0) propto (1-e)^R * (e/3)^(K-R)
    ll = ref_counts * log_p_ref + (total_counts - ref_counts) * log_p_err
    return ll

@jax.jit
def calculate_alt_likelihood(ref_counts, alt_counts, total_counts, error_rates, grid_thetas):
    """
    Calculate log P(X | H1) using grid integration.
    H1: theta > 0.
    
    P(Ref | theta) = (1-theta)(1-e) + theta(e/3)
    P(Alt | theta) = theta(1-e) + (1-theta)(e/3)
    P(Other | theta) = e/3
    
    Args:
        ref_counts: (N,)
        alt_counts: (N,)
        total_counts: (N,)
        error_rates: (N,)
        grid_thetas: (G,) array of theta values
        
    Returns:
        log_likelihoods: (N,)
    """
    # Broadcast over grid
    # Inputs: (N, 1)
    # Grid: (1, G)
    
    R = ref_counts[:, None]
    M = alt_counts[:, None]
    K = total_counts[:, None]
    e = error_rates[:, None]
    theta = grid_thetas[None, :]
    
    e = jnp.clip(e, 1e-10, 1.0 - 1e-10)
    
    p_ref = (1.0 - theta) * (1.0 - e) + theta * (e / 3.0)
    p_alt = theta * (1.0 - e) + (1.0 - theta) * (e / 3.0)
    p_other = e / 3.0
    
    # Avoid log(0)
    p_ref = jnp.clip(p_ref, 1e-10, 1.0)
    p_alt = jnp.clip(p_alt, 1e-10, 1.0)
    
    term1 = R * jnp.log(p_ref)
    term2 = M * jnp.log(p_alt)
    term3 = (K - R - M) * jnp.log(p_other)
    
    log_prob_theta = term1 + term2 + term3
    
    # Integrate: mean over grid (assuming uniform prior on grid)
    # log(mean(exp(x))) = logsumexp(x) - log(G)
    
    log_likelihood = jax.scipy.special.logsumexp(log_prob_theta, axis=1) - jnp.log(grid_thetas.shape[0])
    
    return log_likelihood

@jax.jit
def estimate_lfdr(null_ll, alt_ll, pi0):
    """
    Calculate LFDR.
    psi = (pi0 * P0) / (pi0 * P0 + (1-pi0) * P1)
    
    Args:
        null_ll: (N,) log P(X|H0)
        alt_ll: (N,) log P(X|H1)
        pi0: scalar or (N,)
        
    Returns:
        lfdr: (N,)
    """
    log_pi0 = jnp.log(pi0)
    log_1_minus_pi0 = jnp.log(1.0 - pi0)
    
    log_num = log_pi0 + null_ll
    
    # Stack for logsumexp: [log(pi0*P0), log((1-pi0)*P1)]
    # We want log(pi0*P0 + (1-pi0)*P1)
    
    term1 = log_num
    term2 = log_1_minus_pi0 + alt_ll
    
    # Use jnp.stack to create a new axis for logsumexp
    # If inputs are (N,), stack gives (N, 2)
    stacked = jnp.stack([term1, term2], axis=1)
    log_denom = jax.scipy.special.logsumexp(stacked, axis=1)
    
    log_lfdr = log_num - log_denom
    return jnp.exp(log_lfdr)
