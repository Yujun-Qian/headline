import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib
import sys


import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import joblib
from datetime import datetime
import os
import sys

class VectorPCAProcessor:
    """
    Process vectors stored in CSV (2 vectors per row) and perform PCA
    """

    def __init__(self, scaler_path, pca_path):
        """
        Initialize processor

        Args:
            vector_dim: Dimension of each vector
            standardize: Whether to standardize before PCA
        """
        self.scaler = joblib.load(scaler_path)
        self.pca = joblib.load(pca_path)

    def load_vectors_from_csv(self, csv_path, delimiter=','):
        """
        Load vectors from CSV where each row contains two vectors
        """
        print(f"Loading vectors from {csv_path}...")

        try:
            # Read CSV
            df = pd.read_csv(csv_path, header=0, delimiter=delimiter)

            vectors_list = []

            for idx, row in df.iterrows():
                if idx != 3:
                    continue

                row_values = row.values

                # Extract two vectors
                vector1 = row_values[3846:]
                print(vector1.shape)

                embeddings_scaled = self.scaler.transform(vector1.reshape(1, -1))
                embeddings_pca = self.pca.transform(embeddings_scaled)
                print(embeddings_scaled.shape)
                print(embeddings_pca.shape)

                print(f"{embeddings_pca}")

        except Exception as e:
            print(f"Error loading CSV: {e}")
            raise



print("\n--- Applying to New Data ---")

scaler_path = sys.argv[1]
pca_path = sys.argv[2]


# Load the saved models

# Apply the transformations IN THE SAME ORDER
# Use .transform() ONLY, NOT .fit_transform()

processor = VectorPCAProcessor(scaler_path, pca_path)

# Load vectors
processor.load_vectors_from_csv(sys.argv[3])
print("I am here 1")

loaded_array = np.load(sys.argv[4])
print(loaded_array.shape)
print(f"{loaded_array[3]}")

print("I am here 2")
