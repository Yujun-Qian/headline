import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import warnings
import sys
warnings.filterwarnings('ignore')

class XGBoostRegressionTrainer:
    def __init__(self, csv_file, label_column, categorical_columns,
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
        self.csv_file = csv_file
        self.label_column = label_column
        self.categorical_columns = categorical_columns
        self.embedding1_columns = embedding1_columns
        self.embedding2_columns = embedding2_columns
        self.test_size = test_size
        self.random_state = random_state

        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.model = None

    def load_and_preprocess_data(self):
        """Load data and perform preprocessing."""
        print("Loading data...")
        df = pd.read_csv(self.csv_file)
        print(f"Data shape: {df.shape}")

        # Separate features and target
        X = df.drop(columns=[self.label_column])
        X = X.drop(columns=['title'])
        y = df[self.label_column]

        # Encode categorical features
        print("\nEncoding categorical features...")
        for col in self.categorical_columns:
            if col in X.columns:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(int))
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


        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )


        return X_train, X_test, y_train, y_test

    def train_model(self, X_train, y_train, X_test, y_test,
                    use_grid_search=False, early_stopping=True):
        """Train XGBoost regression model."""

        if use_grid_search:
            print("\nPerforming grid search for hyperparameter tuning...")
            param_grid = {
                #'n_estimators': [100, 200, 300],
                #'max_depth': [3, 5, 7, 9],
                #'learning_rate': [0.01, 0.05, 0.1],
                #'subsample': [0.8, 0.9, 1.0],
                #'colsample_bytree': [0.8, 0.9, 1.0],
                #'reg_alpha': [0, 0.1, 1],
                #'reg_lambda': [0, 0.1, 1]
                'n_estimators': [100, 200, 300],
                'max_depth': [5, 7, 9],
                'learning_rate': [0.05, 0.1],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0],
                'reg_alpha': [0, 0.1],
                'reg_lambda': [1]
            }

            xgb_model = xgb.XGBRegressor(
                objective='reg:squarederror',
                random_state=self.random_state,
                early_stopping_rounds=50,
                n_jobs=-1
            )

            grid_search = GridSearchCV(
                xgb_model, param_grid,
                cv=5, scoring='neg_mean_squared_error',
                verbose=1, n_jobs=-1
            )

            grid_search.fit(X_train, y_train, eval_set=[(X_test, y_test)],)
            self.model = grid_search.best_estimator_
            print(f"\nBest parameters: {grid_search.best_params_}")

        else:
            # Train with default or specified parameters
            print("\nTraining XGBoost model...")

            if early_stopping:
                # Use early stopping
                self.model = xgb.XGBRegressor(
                    n_estimators=1000,  # Set high, will stop early
                    max_depth=9,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1,
                    early_stopping_rounds = 100,
                    objective='reg:squarederror',
                    random_state=self.random_state,
                    n_jobs=-1
                )

                # Fit with early stopping
                self.model.fit(
                    X_train, y_train,
                    eval_set=[(X_test, y_test)],
                    verbose=100
                )

                print(f"\nBest iteration: {self.model.best_iteration}")

            else:
                # Train without early stopping
                self.model = xgb.XGBRegressor(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1,
                    objective='reg:squarederror',
                    random_state=self.random_state,
                    n_jobs=-1
                )

                self.model.fit(X_train, y_train, verbose=True)

        return self.model

    def evaluate_model(self, X_test, y_test):
        """Evaluate the trained model."""
        print("\nEvaluating model...")

        # Make predictions
        y_pred = self.model.predict(X_test)

        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        print(f"\nTest Set Performance:")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"R² Score: {r2:.4f}")

        # Create evaluation plots
        # self.create_evaluation_plots(y_test, y_pred)

        # 8. 特征重要性分析
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
            indices = np.argsort(importance)[-20:]  # Top 20 features

            feature_names = self.model.get_booster().feature_names
            top_features = [feature_names[i] for i in indices]
            top_importance = importance[indices]

            print(top_features)
            print(top_importance)

        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'predictions': y_pred
        }

    def create_evaluation_plots(self, y_true, y_pred):
        """Create evaluation plots."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # 1. Actual vs Predicted
        ax1 = axes[0, 0]
        ax1.scatter(y_true, y_pred, alpha=0.5)
        ax1.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        ax1.set_xlabel('Actual Values')
        ax1.set_ylabel('Predicted Values')
        ax1.set_title('Actual vs Predicted')

        # 2. Residuals
        ax2 = axes[0, 1]
        residuals = y_true - y_pred
        ax2.scatter(y_pred, residuals, alpha=0.5)
        ax2.axhline(y=0, color='r', linestyle='--')
        ax2.set_xlabel('Predicted Values')
        ax2.set_ylabel('Residuals')
        ax2.set_title('Residual Plot')

        # 3. Residual Distribution
        ax3 = axes[1, 0]
        ax3.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        ax3.set_xlabel('Residuals')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Residual Distribution')

        # 4. Feature Importance (top 20)
        ax4 = axes[1, 1]
        importance = self.model.feature_importances_
        indices = np.argsort(importance)[-20:]  # Top 20 features

        feature_names = self.model.get_booster().feature_names
        top_features = [feature_names[i] for i in indices]
        top_importance = importance[indices]

        ax4.barh(range(len(top_features)), top_importance)
        ax4.set_yticks(range(len(top_features)))
        ax4.set_yticklabels(top_features)
        ax4.set_xlabel('Importance')
        ax4.set_title('Top 20 Feature Importances')

        plt.tight_layout()
        plt.savefig('xgboost_evaluation_plots.png', dpi=300, bbox_inches='tight')
        print("\nEvaluation plots saved to 'xgboost_evaluation_plots.png'")
        plt.close()

        # Additional feature importance plot
        self.plot_feature_importance()

    def plot_feature_importance(self, max_features=30):
        """Plot detailed feature importance."""
        plt.figure(figsize=(10, 8))

        # Get feature importance
        importance = self.model.feature_importances_
        feature_names = self.model.get_booster().feature_names

        # Create dataframe for easier plotting
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False).head(max_features)

        # Plot
        plt.barh(importance_df['feature'], importance_df['importance'])
        plt.xlabel('Feature Importance')
        plt.title(f'Top {max_features} Most Important Features')
        plt.gca().invert_yaxis()

        plt.tight_layout()
        plt.savefig('feature_importance_detailed.png', dpi=300, bbox_inches='tight')
        print("Feature importance plot saved to 'feature_importance_detailed.png'")
        plt.close()

    def save_model(self, model_path='xgboost_model.pkl',
                   preprocessor_path='preprocessor.pkl'):
        """Save the trained model and preprocessors."""
        # Save model
        joblib.dump(self.model, model_path)
        print(f"\nModel saved to '{model_path}'")

        # Save preprocessors
        preprocessor_data = {
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'categorical_columns': self.categorical_columns,
            'embedding1_columns': self.embedding1_columns,
            'embedding2_columns': self.embedding2_columns
        }
        joblib.dump(preprocessor_data, preprocessor_path)
        print(f"Preprocessors saved to '{preprocessor_path}'")

    def cross_validate(self, X, y, cv=5):
        """Perform cross-validation."""
        print(f"\nPerforming {cv}-fold cross-validation...")

        cv_scores = cross_val_score(
            self.model, X, y,
            cv=cv, scoring='neg_mean_squared_error',
            n_jobs=-1
        )

        rmse_scores = np.sqrt(-cv_scores)

        print(f"Cross-validation RMSE scores: {rmse_scores}")


csv_file = sys.argv[1]
label_column = 'photo_play_cnt'
categorical_columns = ['formal', 'engage', 'type', 'sentimental', 'local']
embedding1_columns = [f'embedding1_{i}' for i in range(3840)]
embedding2_columns = [f'embedding2_{i}' for i in range(3840)]

trainer = XGBoostRegressionTrainer(csv_file, label_column, categorical_columns, embedding1_columns, embedding2_columns, test_size=0.05, random_state=42)
X_train, X_test, y_train, y_test = trainer.load_and_preprocess_data()
trainer.train_model(X_train, y_train, X_test, y_test, use_grid_search=False, early_stopping=True)
trainer.save_model(model_path='xgboost_model.pkl', preprocessor_path='preprocessor.pkl')
trainer.evaluate_model(X_test, y_test)
