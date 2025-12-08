import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib
import sys
import math
import pandas as pd
from datetime import datetime
import os

class VectorPCAProcessor:
    """
    Process vectors stored in CSV (2 vectors per row) and perform PCA
    """

    def __init__(self, scaler_title_path, pca_title_path, scaler_entity_path, pca_entity_path):
        """
        Initialize processor

        Args:
            vector_dim: Dimension of each vector
            standardize: Whether to standardize before PCA
        """
        self.title_scaler = joblib.load(scaler_title_path)
        self.title_pca = joblib.load(pca_title_path)
        self.entity_scaler = joblib.load(scaler_entity_path)
        self.entity_pca = joblib.load(pca_entity_path)

    def load_vectors_from_csv(self, csv_path, delimiter=','):
        """
        Load vectors from CSV where each row contains two vectors
        """
        print(f"Loading vectors from {csv_path}...")

        try:
            # Read CSV
            df = pd.read_csv(csv_path, header=0, delimiter=delimiter)

            embeddings1 = []
            embeddings2 = []

            for idx, row in df.iterrows():

                row_values = row.values

                # Extract two vectors
                vector1 = row_values[6:3846]
                vector2 = row_values[3846:]
                print(vector1.shape, flush=True)
                print(vector2.shape, flush=True)

                embeddings_scaled = self.title_scaler.transform(vector1.reshape(1, -1))
                embeddings_pca = self.title_pca.transform(embeddings_scaled)
                print(embeddings_scaled.shape)
                print(embeddings_pca.shape)
                embeddings1.append(embeddings_pca.reshape(-1))


                embeddings_scaled = self.entity_scaler.transform(vector2.reshape(1, -1))
                embeddings_pca = self.entity_pca.transform(embeddings_scaled)
                print(embeddings_scaled.shape)
                print(embeddings_pca.shape)
                embeddings2.append(embeddings_pca.reshape(-1))

            embeddings1 = np.array(embeddings1)
            embeddings2 = np.array(embeddings2)
            print(f"embeddings1 shape: {embeddings1.shape}")
            print(f"embeddings2 shape: {embeddings2.shape}")

            embedding1_columns = [f'embedding1_{i}' for i in range(3840)]
            embedding2_columns = [f'embedding2_{i}' for i in range(3840)]
            df = df.drop(columns=embedding1_columns)
            df = df.drop(columns=embedding2_columns)

            df['photo_play_cnt'] = np.log(df['photo_play_cnt'] + 1)

            embedding1_columns = [f'embedding1_{i}' for i in range(351)]
            embedding2_columns = [f'embedding2_{i}' for i in range(452)]
            print(len(embedding1_columns))
            print(len(embedding2_columns))
            embeddings1_df = pd.DataFrame(embeddings1, columns=embedding1_columns)
            embeddings2_df = pd.DataFrame(embeddings2, columns=embedding2_columns)

            result_df = pd.concat([df, embeddings1_df, embeddings2_df], axis=1)
            result_df.to_csv('output.csv', index=False)

        except Exception as e:
            print(f"Error loading CSV: {e}")
            raise



print("\n--- Applying to New Data ---")

scaler_title_path = sys.argv[1]
pca_title_path = sys.argv[2]
scaler_entity_path = sys.argv[3]
pca_entity_path = sys.argv[4]


# Load the saved models

# Apply the transformations IN THE SAME ORDER
# Use .transform() ONLY, NOT .fit_transform()

processor = VectorPCAProcessor(scaler_title_path, pca_title_path, scaler_entity_path, pca_entity_path)

# Load vectors
processor.load_vectors_from_csv(sys.argv[5])
print("I am here 1")

#loaded_array = np.load(sys.argv[4])
#print(loaded_array.shape)
#print(f"{loaded_array[3]}")
