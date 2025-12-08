import pandas as pd
import numpy as np
from collections import Counter
import sys

def analyze_column_distribution(csv_file, column_name, output_prefix="distribution"):
    """
    Analyze the distribution of integer values in a CSV column.

    Parameters:
    - csv_file: path to the CSV file
    - column_name: name of the column to analyze
    - output_prefix: prefix for output files (plots, reports)
    """
    try:
        # Read the CSV file
        df = pd.read_csv(csv_file)

        # Check if column exists
        if column_name not in df.columns:
            print(f"Error: Column '{column_name}' not found.")
            print(f"Available columns: {list(df.columns)}")
            return

        # Convert to numeric and drop NaN values
        data = pd.to_numeric(df[column_name], errors='coerce').dropna()

        # Convert to integers
        data = data.astype(int)

        # Show top 10 most frequent values
        print("\n   Top 10 most frequent values:")
        top_10 = data.value_counts().head(10)
        for value, count in top_10.items():
            percentage = (count / len(data)) * 100
            print(f"{column_name}   {value}: {count} ({percentage:.1f}%)")
    except Exception as e:
        print(f"Error loading CSV: {e}")
        raise


csv_file = sys.argv[1]
analyze_column_distribution(csv_file, 'formal')
analyze_column_distribution(csv_file, 'engage')
analyze_column_distribution(csv_file, 'type')
analyze_column_distribution(csv_file, 'sentimental')
analyze_column_distribution(csv_file, 'local')
