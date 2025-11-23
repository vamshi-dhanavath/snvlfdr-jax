import typer
from . import io as snv_io
from . import model
import time
import jax

app = typer.Typer()

@app.command()
def run(
    input_path: str = typer.Option(..., "--input", "-i", help="Path to input CSV or BAM file"),
    output_path: str = typer.Option(..., "--output", "-o", help="Path to output CSV file"),
):
    """
    Run SNVLFDR on a CSV or BAM file.
    """
    # Enable JAX 64-bit if needed, but 32 is usually fine for speed.
    # jax.config.update("jax_enable_x64", True)
    
    print(f"Loading data from {input_path}...")
    try:
        data = snv_io.load_data(input_path)
    except Exception as e:
        print(f"Error loading data: {e}")
        raise typer.Exit(code=1)
    
    print(f"Loaded {len(data['ref_counts'])} sites.")
    print("Fitting model...")
    
    start_time = time.time()
    # Force compilation first if we want pure timing, but for CLI user includes compilation.
    pi0, lfdr = model.fit_em(data)
    # Block until ready to measure time correctly for JAX
    lfdr.block_until_ready()
    end_time = time.time()
    
    print(f"Estimated pi0: {pi0:.4f}")
    print(f"Time taken: {end_time - start_time:.4f} seconds")
    
    print(f"Saving results to {output_path}...")
    snv_io.save_results(data['df'], lfdr, output_path)
    print("Done.")

def main():
    app()

if __name__ == "__main__":
    main()
