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

    def __init__(self, vector_dim=3840, standardize=True):
        """
        Initialize processor

        Args:
            vector_dim: Dimension of each vector
            standardize: Whether to standardize before PCA
        """
        self.vector_dim = vector_dim
        self.standardize = standardize
        self.scaler = StandardScaler() if standardize else None
        self.vectors = None
        self.pca = None
        self.transformed_vectors = None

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
                row_values = row.values

                # Check dimensions
                expected_values = self.vector_dim

                # Extract two vectors
                vector1 = row_values[3846:]

                # Validate vectors (check for NaN or infinite values)
                if np.any(np.isnan(vector1)) or np.any(np.isinf(vector1)):
                    print(f"Warning: Row {idx}, vector 1 contains invalid values")
                else:
                    vectors_list.append(vector1)


            # Convert to numpy array
            self.vectors = np.array(vectors_list, dtype=np.float32)

            print(f"Successfully loaded {self.vectors.shape[0]} vectors")
            print(f"Vector dimensions: {self.vectors.shape[1]}")

            # Basic statistics
            print(f"\nVector statistics:")
            print(f"  Mean: {np.mean(self.vectors):.4f}")
            print(f"  Std: {np.std(self.vectors):.4f}")
            print(f"  Min: {np.min(self.vectors):.4f}")
            print(f"  Max: {np.max(self.vectors):.4f}")

            return self.vectors

        except Exception as e:
            print(f"Error loading CSV: {e}")
            raise

    def train_pca(self, n_components=None, variance_ratio=0.95):
        """
        Train PCA on loaded vectors
        """
        if self.vectors is None:
            raise ValueError("No vectors loaded. Please load vectors first.")

        print("\nTraining PCA...")

        # Standardize if required
        if self.standardize:
            vectors_scaled = self.scaler.fit_transform(self.vectors)
            print("Vectors standardized")
        else:
            vectors_scaled = self.vectors

        # Determine components
        if n_components is None:
            # Auto-select based on variance
            pca_full = PCA()
            pca_full.fit(vectors_scaled)

            cumsum_var = np.cumsum(pca_full.explained_variance_ratio_)
            n_components = np.argmax(cumsum_var >= variance_ratio) + 1

            print(f"Auto-selected {n_components} components for {variance_ratio*100}% variance")
            print(f"Components needed for different variance levels:")
            for var_level in [0.90, 0.95, 0.99]:
                n_comp = np.argmax(cumsum_var >= var_level) + 1
                print(f"  {var_level*100}% variance: {n_comp} components")

        # Train final PCA
        self.pca = PCA(n_components=n_components)
        self.transformed_vectors = self.pca.fit_transform(vectors_scaled)

        print(f"\nPCA Results:")
        print(f"  Components: {self.pca.n_components_}")
        print(f"  Explained variance: {self.pca.explained_variance_ratio_.sum():.4f}")
        print(f"  Original shape: {self.vectors.shape}")
        print(f"  Transformed shape: {self.transformed_vectors.shape}")

        return self.pca, self.transformed_vectors

    def save_results(self, output_dir='pca_results'):
        """
        Save all PCA results
        """
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save models
        joblib.dump(self.pca, os.path.join(output_dir, f'pca_model.pkl'))
        if self.scaler:
            joblib.dump(self.scaler, os.path.join(output_dir, f'scaler.pkl'))

        # Save vectors
        np.save(os.path.join(output_dir, f'transformed_vectors_{timestamp}.npy'),
                self.transformed_vectors)
        np.save(os.path.join(output_dir, f'pca_components_{timestamp}.npy'),
                self.pca.components_)
        np.save(os.path.join(output_dir, f'explained_variance_{timestamp}.npy'),
                self.pca.explained_variance_ratio_)

        # Save report
        self._save_report(output_dir, timestamp)

        # Create visualizations
        # self._create_visualizations(output_dir, timestamp)

        print(f"\nAll results saved to {output_dir}/")

        return timestamp

    def _save_report(self, output_dir, timestamp):
        """
        Save detailed text report
        """
        report_path = os.path.join(output_dir, f'pca_report_{timestamp}.txt')

        with open(report_path, 'w') as f:
            f.write("PCA Analysis Report\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Timestamp: {timestamp}\n")
            f.write(f"Number of vectors: {self.vectors.shape[0]}\n")
            f.write(f"Original dimensions: {self.vectors.shape[1]}\n")
            f.write(f"Reduced dimensions: {self.pca.n_components_}\n")
            f.write(f"Standardization applied: {self.standardize}\n")
            f.write(f"Total explained variance: {self.pca.explained_variance_ratio_.sum():.6f}\n\n")

            f.write("Explained Variance by Component:\n")
            f.write("-" * 40 + "\n")
            cumsum = 0
            for i, var in enumerate(self.pca.explained_variance_ratio_):
                cumsum += var
                f.write(f"PC{i+1:3d}: {var:8.6f} ({var*100:6.2f}%) | Cumulative: {cumsum:8.6f} ({cumsum*100:6.2f}%)\n")

            f.write("\n" + "=" * 60 + "\n")

    def _create_visualizations(self, output_dir, timestamp):
        """
        Create comprehensive visualizations
        """
        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')

        # Create figure with subplots
        fig = plt.figure(figsize=(20, 15))

        # 1. Scree plot
        ax1 = plt.subplot(2, 3, 1)
        n_show = min(50, len(self.pca.explained_variance_ratio_))
        ax1.plot(range(1, n_show + 1), self.pca.explained_variance_ratio_[:n_show], 'bo-')
        ax1.set_xlabel('Principal Component')
        ax1.set_ylabel('Explained Variance Ratio')
        ax1.set_title('Scree Plot')
        ax1.grid(True, alpha=0.3)

        # 2. Cumulative variance
        ax2 = plt.subplot(2, 3, 2)
        cumsum_var = np.cumsum(self.pca.explained_variance_ratio_)
        ax2.plot(range(1, len(cumsum_var) + 1), cumsum_var, 'g-', linewidth=2)
        ax2.axhline(y=0.90, color='r', linestyle='--', alpha=0.7, label='90%')
        ax2.axhline(y=0.95, color='orange', linestyle='--', alpha=0.7, label='95%')
        ax2.axhline(y=0.99, color='purple', linestyle='--', alpha=0.7, label='99%')
        ax2.set_xlabel('Number of Components')
        ax2.set_ylabel('Cumulative Explained Variance')
        ax2.set_title('Cumulative Explained Variance')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. 2D scatter of first two PCs
        ax3 = plt.subplot(2, 3, 3)
        if self.transformed_vectors.shape[1] >= 2:
            scatter = ax3.scatter(self.transformed_vectors[:, 0],
                                 self.transformed_vectors[:, 1],
                                 c=range(len(self.transformed_vectors)),
                                 cmap='viridis', alpha=0.6)
            ax3.set_xlabel(f'PC1 ({self.pca.explained_variance_ratio_[0]:.2%})')
            ax3.set_ylabel(f'PC2 ({self.pca.explained_variance_ratio_[1]:.2%})')
            ax3.set_title('First Two Principal Components')
            plt.colorbar(scatter, ax=ax3, label='Vector Index')

        # 4. 3D scatter of first three PCs
        if self.transformed_vectors.shape[1] >= 3:
            ax4 = plt.subplot(2, 3, 4, projection='3d')
            ax4.scatter(self.transformed_vectors[:, 0],
                       self.transformed_vectors[:, 1],
                       self.transformed_vectors[:, 2],
                       c=range(len(self.transformed_vectors)),
                       cmap='viridis', alpha=0.6)
            ax4.set_xlabel(f'PC1 ({self.pca.explained_variance_ratio_[0]:.2%})')
            ax4.set_ylabel(f'PC2 ({self.pca.explained_variance_ratio_[1]:.2%})')
            ax4.set_zlabel(f'PC3 ({self.pca.explained_variance_ratio_[2]:.2%})')
            ax4.set_title('First Three Principal Components')

        # 5. Component loadings heatmap
        ax5 = plt.subplot(2, 3, 5)
        n_comp_show = min(20, self.pca.n_components_)
        n_feat_show = min(100, self.pca.components_.shape[1])

        # Sample features evenly
        feat_indices = np.linspace(0, self.pca.components_.shape[1]-1, n_feat_show, dtype=int)

        sns.heatmap(self.pca.components_[:n_comp_show, feat_indices],
                   cmap='RdBu_r', center=0,
                   xticklabels=[f'F{i}' for i in feat_indices],
                   yticklabels=[f'PC{i+1}' for i in range(n_comp_show)],
                   ax=ax5)
        ax5.set_title(f'Component Loadings (first {n_comp_show} PCs, sampled features)')
        ax5.set_xlabel('Features (sampled)')

        # 6. Reconstruction error
        ax6 = plt.subplot(2, 3, 6)
        reconstruction_errors = []
        n_components_range = range(1, min(100, self.pca.n_components_) + 1, 5)

        for n in n_components_range:
            # Reconstruct with n components
            transformed_n = self.transformed_vectors[:, :n]
            reconstructed = transformed_n @ self.pca.components_[:n, :]

            if self.scaler:
                reconstructed = self.scaler.inverse_transform(reconstructed)

            error = np.mean((self.vectors - reconstructed) ** 2)
            reconstruction_errors.append(error)

        ax6.plot(n_components_range, reconstruction_errors, 'ro-')
        ax6.set_xlabel('Number of Components')
        ax6.set_ylabel('Mean Squared Reconstruction Error')
        ax6.set_title('Reconstruction Error vs Components')
        ax6.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'pca_analysis_{timestamp}.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

# Example usage
if __name__ == "__main__":
    # Initialize processor
    processor = VectorPCAProcessor(vector_dim=3840, standardize=True)

    # Load vectors
    processor.load_vectors_from_csv(sys.argv[1])

    # Train PCA
    processor.train_pca(n_components=None, variance_ratio=0.95)

    # Save results
    timestamp = processor.save_results()

    print("\n" + "="*60)
    print("PCA processing completed successfully!")
    print("="*60)
