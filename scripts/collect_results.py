import os
import pandas as pd
import re
import glob
from pathlib import Path

def extract_graph_info(filename):
    """
    Extract graph type, size, density, and rewired parameter from the filename or path.
    Expected format may vary, but common patterns include:
    - {optimization_method}_{graph_type}_nNodes{size}_density{density}.csv
    - {optimization_method}_{graph_type}_{size}_{density}.csv
    - {optimization_method}_time_{graph_type}_nNodes{size}_density{density}.csv
    - For LRM_ER_rewired: may include rewired parameter like 'rew{value}'
    """
    basename = os.path.basename(filename)
    path_parts = filename.split(os.sep)
    
    # Extract optimization method from the directory structure
    optimization_method = None
    for part in path_parts:
        if part in ['annealing', 'annealing_centrality', 'grass', 'aco', 'pso', 'pso_centrality', 'GA', 'ga_cg', 'random', 'qsa']:
            optimization_method = part
            break
    
    # Extract graph type from path
    graph_type = None
    for part in path_parts:
        if part in ['BA', 'ER', 'LRM_ER_rewired']:
            graph_type = part
            break
    
    # If not found in path, try to extract from filename
    if not graph_type:
        graph_type_match = re.search(r'_(BA|ER|LRM_ER_rewired)_', basename)
        if graph_type_match:
            graph_type = graph_type_match.group(1)
    
    # Extract size (nNodes parameter)
    size_match = re.search(r'nNodes(\d+)', basename)
    size = size_match.group(1) if size_match else 'unknown'
    
    # Extract density parameter
    density_match = re.search(r'density(\d+)', basename)
    density = density_match.group(1) if density_match else 'unknown'
    
    # Extract rewired parameter for LRM_ER_rewired graphs
    rewired = 0  # Default value for all graphs
    if graph_type == 'LRM_ER_rewired':
        # Try to extract rewired parameter from filename (format like 'rew5')
        rewired_match = re.search(r'rew(\d+)', basename)
        if rewired_match:
            rewired = rewired_match.group(1)
    
    return graph_type, size, density, optimization_method, rewired

def collect_results(base_dir, output_file):
    """
    Collect all CSV result files, add metadata, and combine into a single CSV.
    
    Args:
        base_dir: Directory to search for CSV files
        output_file: Path to save the combined CSV
    """
    all_results = []
    
    # Find all CSV files in the directory and subdirectories
    csv_files = glob.glob(os.path.join(base_dir, "**", "*.csv"), recursive=True)
    
    for file_path in csv_files:
        try:
            # Skip the output file if it already exists
            if os.path.abspath(file_path) == os.path.abspath(output_file):
                continue
                
            # Skip files that contain "Permutations" in their path
            if "Permutations" in file_path:
                # print(f"Skipping permutation file: {file_path}")
                continue
                
            # Read the CSV file
            df = pd.read_csv(file_path)
            
            # Extract graph metadata
            graph_type, size, density, optimization_method, rewired = extract_graph_info(file_path)
            
            # Add metadata columns
            df['graph_type'] = graph_type
            df['size'] = size
            df['density'] = density
            df['optimization_method'] = optimization_method
            df['rewired'] = rewired
            df['source_file'] = os.path.basename(file_path)
            
            # Append to our collection
            all_results.append(df)
            print(f"Processed: {file_path}")
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
    
    if not all_results:
        print("No CSV files found to process.")
        return
    
    # Combine all results
    combined_df = pd.concat(all_results, ignore_index=True)
    
    # Save to output file
    combined_df.to_csv(output_file, index=False)
    print(f"Combined results saved to {output_file}")
    print(f"Total rows: {len(combined_df)}")

if __name__ == "__main__":
    # Base directory to search for CSV files
    base_directory = Path(__file__).parent.parent
    
    # Only search in the solutions directory
    solutions_directory = os.path.join(base_directory, "solutions")
    
    # Output file path
    output_filepath = os.path.join(base_directory, "results", "combined_results.csv")
    
    # Create results directory if it doesn't exist
    os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
    
    # Collect and combine results
    collect_results(solutions_directory, output_filepath)
