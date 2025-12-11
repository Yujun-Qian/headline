import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import pickle
from tqdm import tqdm
import os
import torch
import sys
import joblib
import math
from datetime import datetime
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class XGBoostRegressionTrainer:
    def __init__(self, df, model_file, label_column, categorical_columns,
                 embedding1_columns, embedding2_columns,
                 test_size=0.2, random_state=42):
        """
        Initialize the XGBoost regression trainer.

        Parameters:
        - csv_file: path to the CSV file
        - label_column: name of the target/label column
        - categorical_columns: list of categorical column names
        - embedding1_columns: list of first embedding column names (300 columns)
        - embedding2_columns: list of second embedding column names (400 columns)
        - test_size: proportion of data for testing
        - random_state: random seed for reproducibility
        """
        self.df = df
        self.label_column = label_column
        self.categorical_columns = categorical_columns
        self.embedding1_columns = embedding1_columns
        self.embedding2_columns = embedding2_columns
        self.test_size = test_size
        self.random_state = random_state

        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.model = joblib.load(model_file)

    def load_and_preprocess_data(self):
        """Load data and perform preprocessing."""
        print("Loading data...")
        df = self.df
        print(f"Data shape: {df.shape}")

        # Separate features and target
        X = df.drop(columns=['title'])

        # Encode categorical features
        print("\nEncoding categorical features...")
        for col in self.categorical_columns:
            if col in X.columns:
                print(f"{col}", flush=True)
                le = joblib.load(col + '.pkl')
                X[col] = le.transform(X[col].astype(int))
                self.label_encoders[col] = le

        # Feature engineering for embeddings (optional)
        print("\nProcessing embedding features...")

        # Add embedding statistics as features
        if self.embedding1_columns:
            X['embedding1_mean'] = X[self.embedding1_columns].mean(axis=1)
            X['embedding1_std'] = X[self.embedding1_columns].std(axis=1)
            X['embedding1_max'] = X[self.embedding1_columns].max(axis=1)
            X['embedding1_min'] = X[self.embedding1_columns].min(axis=1)

        if self.embedding2_columns:
            X['embedding2_mean'] = X[self.embedding2_columns].mean(axis=1)
            X['embedding2_std'] = X[self.embedding2_columns].std(axis=1)
            X['embedding2_max'] = X[self.embedding2_columns].max(axis=1)
            X['embedding2_min'] = X[self.embedding2_columns].min(axis=1)

        return X

    def evaluate_model(self, X_test):
        """Evaluate the trained model."""
        print("\nEvaluating model...")

        # Make predictions
        y_pred = self.model.predict(X_test)


        # Create evaluation plots
        # self.create_evaluation_plots(y_test, y_pred)

        df = self.df
        title = df['title']
        y_pred = pd.DataFrame(y_pred, columns=['pred'])
        result_df = pd.concat([title, y_pred], axis=1)
        result_df.to_csv('evaluate.csv', index=False)

        return

class VectorPCAProcessor:
    """
    Process vectors stored in CSV (2 vectors per row) and perform PCA
    """

    def __init__(self):
        """
        Initialize processor

        Args:
            vector_dim: Dimension of each vector
            standardize: Whether to standardize before PCA
        """
        self.title_scaler = None
        self.title_pca = None
        self.entity_scaler = None
        self.entity_pca = None

    def load_vectors_from_csv(self, df):
        print(f"handling features...")

        try:

            embeddings1 = []
            embeddings2 = []

            for idx, row in df.iterrows():

                row_values = row.values

                # Extract two vectors
                vector1 = row_values[6:3846]
                vector2 = row_values[3846:]
                print(vector1.shape, flush=True)
                print(vector2.shape, flush=True)

                #embeddings_scaled = self.title_scaler.transform(vector1.reshape(1, -1))
                #embeddings_pca = self.title_pca.transform(vector1.reshape(1, -1))
                #print(embeddings_scaled.shape)
                #print(embeddings_pca.shape)
                embeddings1.append(vector1)


                #embeddings_scaled = self.entity_scaler.transform(vector2.reshape(1, -1))
                #embeddings_pca = self.entity_pca.transform(vector2.reshape(1, -1))
                #print(embeddings_scaled.shape)
                #print(embeddings_pca.shape)
                embeddings2.append(vector2)

            embeddings1 = np.array(embeddings1)
            embeddings2 = np.array(embeddings2)
            print(f"embeddings1 shape: {embeddings1.shape}")
            print(f"embeddings2 shape: {embeddings2.shape}")


            df.loc[df['formal'] > 2, 'formal'] = 1
            df.loc[df['formal'] < 1, 'formal'] = 1

            df.loc[df['engage'] > 10, 'engage'] = 3
            df.loc[df['engage'] < 1, 'engage'] = 3

            df.loc[df['engage'] == 1, 'engage'] = 1
            df.loc[df['engage'] == 2, 'engage'] = 1
            df.loc[df['engage'] == 3, 'engage'] = 1
            df.loc[df['engage'] == 4, 'engage'] = 2
            df.loc[df['engage'] == 5, 'engage'] = 2
            df.loc[df['engage'] >= 6, 'engage'] = 3


            df.loc[df['type'] > 3, 'type'] = 1
            df.loc[df['type'] < 1, 'type'] = 1

            df.loc[df['sentimental'] > 2, 'sentimental'] = 2
            df.loc[df['sentimental'] < 0, 'sentimental'] = 2

            df.loc[df['local'] > 2, 'local'] = 1
            df.loc[df['local'] < 1, 'local'] = 1
            return df

        except Exception as e:
            print(f"Error loading CSV: {e}")
            raise


def process_dual_sentences_and_save_embeddings(
    input_csv_path,
    sentence1_column,
    sentence2_column,
    output_csv_path=None,
    output_pickle_path=None,
    model_name='./KaLM-Embedding-Gemma3-12B-2511',
    batch_size=32,
    combine_embeddings='both'  # 'concatenate', 'average', 'difference', or 'both'
):
    """
    Process CSV file to generate embeddings for two sentences and save with categorical features.

    Args:
        input_csv_path: Path to input CSV file
        sentence1_column: Name of the first sentence column
        sentence2_column: Name of the second sentence column
        output_csv_path: Path to save processed data as CSV (optional)
        output_pickle_path: Path to save processed data as pickle (optional)
        model_name: Sentence transformer model name
        batch_size: Batch size for embedding generation
        combine_embeddings: How to combine the two embeddings

    Returns:
        DataFrame with embeddings and original features
    """

    # Load the CSV file
    print(f"Loading data from {input_csv_path}...")
    df = pd.read_csv(input_csv_path)
    print(f"Loaded {len(df)} samples")

    # Initialize the sentence transformer model
    print(f"Loading sentence transformer model: {model_name}...", flush=True)
    model = SentenceTransformer(
        model_name,
        trust_remote_code=True,
        model_kwargs={
            "torch_dtype": torch.bfloat16,
        },
    )
    model.max_seq_length = 512

    embedding_dim = model.get_sentence_embedding_dimension()
    print(f"Model loaded. Embedding dimension: {embedding_dim}", flush=True)

    # Extract sentences
    sentences1 = df[sentence1_column].tolist()
    sentences2 = df[sentence2_column].tolist()

    prompt = "Instruct: Classifying the category of Brazilian Portuguese news.\nQuery:"

    # Generate embeddings for both sentences
    print("Generating embeddings for sentence 1...", flush=True)
    embeddings1 = []
    for i in tqdm(range(0, len(sentences1), batch_size)):
        batch = sentences1[i:i + batch_size]
        batch_embeddings = model.encode(batch, prompt=prompt, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False)
        if i % 1000 == 0:
            print(f"{batch_embeddings}", flush=True)
        embeddings1.extend(batch_embeddings)
    embeddings1 = np.array(embeddings1)
    print(f"embeddings1: {embeddings1}")

    print("Generating embeddings for sentence 2...")
    embeddings2 = []
    for i in tqdm(range(0, len(sentences2), batch_size)):
        batch = sentences2[i:i + batch_size]
        batch_embeddings = model.encode(batch, prompt=prompt, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False)
        if i % 1000 == 0:
            print(f"{batch_embeddings}", flush=True)
        embeddings2.extend(batch_embeddings)
    embeddings2 = np.array(embeddings2)

    # Combine embeddings based on strategy
    if combine_embeddings == 'concatenate':
        combined_embeddings = np.hstack([embeddings1, embeddings2])
        embedding_type = 'concatenated'
    elif combine_embeddings == 'average':
        combined_embeddings = (embeddings1 + embeddings2) / 2
        embedding_type = 'averaged'
    elif combine_embeddings == 'difference':
        combined_embeddings = embeddings1 - embeddings2
        embedding_type = 'difference'
    elif combine_embeddings == 'both':
        # Keep both separate
        combined_embeddings = None
        embedding_type = 'separate'
    else:
        raise ValueError(f"Unknown combine_embeddings method: {combine_embeddings}")

    # Create result dataframes
    # Get categorical features (excluding sentence columns)
    categorical_features = df.drop(columns=[sentence2_column])

    if combine_embeddings == 'both':
        # Store embeddings separately
        df_with_arrays = categorical_features.copy()
        df_with_arrays['sentence1_embedding'] = list(embeddings1)
        df_with_arrays['sentence2_embedding'] = list(embeddings2)

        # For CSV format, expand embeddings into columns
        embedding1_columns = [f'embedding1_{i}' for i in range(embedding_dim)]
        embedding2_columns = [f'embedding2_{i}' for i in range(embedding_dim)]
        embeddings1_df = pd.DataFrame(embeddings1, columns=embedding1_columns)
        embeddings2_df = pd.DataFrame(embeddings2, columns=embedding2_columns)
        result_df = pd.concat([categorical_features, embeddings1_df, embeddings2_df], axis=1)
    else:
        # Store combined embeddings
        df_with_arrays = categorical_features.copy()
        df_with_arrays['combined_embedding'] = list(combined_embeddings)

        # For CSV format, expand embeddings into columns
        embedding_columns = [f'embedding_{i}' for i in range(combined_embeddings.shape[1])]
        embeddings_df = pd.DataFrame(combined_embeddings, columns=embedding_columns)
        result_df = pd.concat([categorical_features, embeddings_df], axis=1)

    # Save the results
    if output_csv_path:
        print(f"Saving to CSV: {output_csv_path}")
        result_df.to_csv(output_csv_path, index=False)
        print(f"Saved {len(result_df)} samples with {len(result_df.columns)} features")

    if output_pickle_path:
        print(f"Saving to pickle: {output_pickle_path}")
        with open(output_pickle_path, 'wb') as f:
            pickle.dump({
                'data': df_with_arrays,
                'embedding_dim': embedding_dim,
                'model_name': model_name,
                'sentence1_column': sentence1_column,
                'sentence2_column': sentence2_column,
                'embedding_type': embedding_type,
                'embeddings1': embeddings1,
                'embeddings2': embeddings2
            }, f)
        print("Pickle file saved with metadata")

    return result_df, df_with_arrays

def create_similarity_features(embeddings1, embeddings2):
    """
    Create similarity features between two sets of embeddings.

    Returns:
        Dictionary with various similarity metrics
    """
    from sklearn.metrics.pairwise import cosine_similarity

    similarities = {}

    # Cosine similarity
    cos_sim = np.array([cosine_similarity([e1], [e2])[0, 0]
                       for e1, e2 in zip(embeddings1, embeddings2)])
    similarities['cosine_similarity'] = cos_sim

    # Euclidean distance
    euclidean_dist = np.linalg.norm(embeddings1 - embeddings2, axis=1)
    similarities['euclidean_distance'] = euclidean_dist

    # Manhattan distance
    manhattan_dist = np.sum(np.abs(embeddings1 - embeddings2), axis=1)
    similarities['manhattan_distance'] = manhattan_dist

    return similarities

# Advanced version with more features
class DualSentenceEmbeddingProcessor:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        """Initialize the processor."""
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

    def process_csv(self,
                    csv_path,
                    sentence1_column,
                    sentence2_column,
                    include_similarity_features=True,
                    include_individual_embeddings=True,
                    include_combined_embeddings=True,
                    batch_size=32):
        """
        Process CSV with multiple embedding options.

        Returns:
            DataFrame with all requested features
        """
        # Load data
        df = pd.read_csv(csv_path)

        # Generate embeddings
        print(f"Processing {len(df)} samples...")
        sentences1 = df[sentence1_column].tolist()
        sentences2 = df[sentence2_column].tolist()

        # Batch encode
        embeddings1 = self.model.encode(sentences1, batch_size=batch_size, show_progress_bar=True)
        embeddings2 = self.model.encode(sentences2, batch_size=batch_size, show_progress_bar=True)

        # Create feature dataframe
        features_df = df.drop(columns=[sentence1_column, sentence2_column]).copy()

        # Store embeddings as arrays for easy access
        features_df['embedding1_array'] = list(embeddings1)
        features_df['embedding2_array'] = list(embeddings2)

        # Add individual embeddings if requested
        if include_individual_embeddings:
            # Sentence 1 embeddings
            for i in range(self.embedding_dim):
                features_df[f'sent1_emb_{i}'] = embeddings1[:, i]

            # Sentence 2 embeddings
            for i in range(self.embedding_dim):
                features_df[f'sent2_emb_{i}'] = embeddings2[:, i]

        # Add combined embeddings if requested
        if include_combined_embeddings:
            # Concatenated
            concatenated = np.hstack([embeddings1, embeddings2])
            for i in range(concatenated.shape[1]):
                features_df[f'concat_emb_{i}'] = concatenated[:, i]

            # Average
            averaged = (embeddings1 + embeddings2) / 2
            for i in range(self.embedding_dim):
                features_df[f'avg_emb_{i}'] = averaged[:, i]

            # Difference
            difference = embeddings1 - embeddings2
            for i in range(self.embedding_dim):
                features_df[f'diff_emb_{i}'] = difference[:, i]

        # Add similarity features if requested
        if include_similarity_features:
            similarities = create_similarity_features(embeddings1, embeddings2)
            for key, values in similarities.items():
                features_df[key] = values

        return features_df

    def prepare_for_training(self, features_df, target_column, feature_type='all'):
        """
        Prepare features for model training.

        Args:
            features_df: DataFrame from process_csv
            target_column: Name of target column
            feature_type: 'all', 'similarity_only', 'embeddings_only', 'concatenated'

        Returns:
            X, y arrays ready for training
        """
        # Define feature groups
        embedding_cols = [col for col in features_df.columns if 'emb_' in col]
        similarity_cols = ['cosine_similarity', 'euclidean_distance', 'manhattan_distance']
        categorical_cols = [col for col in features_df.columns
                           if col not in embedding_cols + similarity_cols +
                           ['embedding1_array', 'embedding2_array', target_column]]

        # Select features based on type
        if feature_type == 'all':
            feature_cols = embedding_cols + similarity_cols + categorical_cols
        elif feature_type == 'similarity_only':
            feature_cols = similarity_cols + categorical_cols
        elif feature_type == 'embeddings_only':
            feature_cols = embedding_cols + categorical_cols
        elif feature_type == 'concatenated':
            feature_cols = [col for col in embedding_cols if 'concat_' in col] + categorical_cols
        else:
            raise ValueError(f"Unknown feature_type: {feature_type}")

        # One-hot encode categorical features if needed
        features_subset = features_df[feature_cols]
        features_encoded = pd.get_dummies(features_subset, columns=categorical_cols)

        X = features_encoded.values
        y = features_df[target_column].values if target_column in features_df.columns else None

        return X, y, features_encoded.columns.tolist()

# Example usage
if __name__ == "__main__":
    input_csv_path = sys.argv[1]
    # Basic usage
    result_df, df_with_arrays = process_dual_sentences_and_save_embeddings(
        input_csv_path=input_csv_path,
        sentence1_column='title',  # Change to your column names
        sentence2_column='entity',
        output_csv_path='temp.csv',
        output_pickle_path='temp.pkl',
        model_name='./KaLM-Embedding-Gemma3-12B-2511',
        # Beware!!!
        batch_size=1,
        combine_embeddings='both'  # or 'average', 'difference', 'both'
    )

    processor = VectorPCAProcessor()
    result_df = processor.load_vectors_from_csv(result_df)

    model_file = sys.argv[2]
    label_column = 'photo_play_cnt'
    categorical_columns = ['formal', 'engage', 'type', 'sentimental', 'local']
    embedding1_columns = [f'embedding1_{i}' for i in range(3840)]
    embedding2_columns = [f'embedding2_{i}' for i in range(3840)]
    trainer = XGBoostRegressionTrainer(result_df, model_file, label_column, categorical_columns, embedding1_columns, embedding2_columns, test_size=0.2, random_state=42)
    X = trainer.load_and_preprocess_data()
    trainer.evaluate_model(X)
