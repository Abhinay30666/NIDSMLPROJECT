import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
import matplotlib.pyplot as plt
import seaborn as sns

class NIDSFeatureEngineer:
    def __init__(self):
        """Initialize the feature engineering components"""
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_selector = None
        self.selected_features = None
        
    def preprocess_data(self, train_data, test_data, target_column='attack_type'):
        """Complete preprocessing pipeline"""
        print("\n" + "="*50)
        print("FEATURE ENGINEERING PIPELINE")
        print("="*50)
        
        # Make copies to avoid modifying original data
        train_df = train_data.copy()
        test_df = test_data.copy()
        
        # Step 1: Remove unnecessary columns
        print("1. Removing difficulty_level column...")
        if 'difficulty_level' in train_df.columns:
            train_df = train_df.drop('difficulty_level', axis=1)
            test_df = test_df.drop('difficulty_level', axis=1)
        
        # Step 2: Separate features and target
        print("2. Separating features and target...")
        X_train = train_df.drop(target_column, axis=1)
        y_train = train_df[target_column]
        X_test = test_df.drop(target_column, axis=1)
        y_test = test_df[target_column]
        
        print(f"Original features: {X_train.shape[1]}")
        print(f"Training samples: {X_train.shape[0]}")
        print(f"Test samples: {X_test.shape[0]}")
        
        # Step 3: Handle categorical variables
        print("3. Encoding categorical variables...")
        X_train, X_test = self.encode_categorical_features(X_train, X_test)
        
        # Step 4: Create binary labels for attack detection
        print("4. Creating binary classification labels...")
        y_train_binary = (y_train != 'normal').astype(int)
        y_test_binary = (y_test != 'normal').astype(int)
        
        print(f"Binary class distribution in training:")
        print(f"Normal: {sum(y_train_binary == 0)}, Attack: {sum(y_train_binary == 1)}")
        
        # Step 5: Feature scaling
        print("5. Scaling features...")
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        # Step 6: Feature selection (optional)
        print("6. Selecting important features...")
        X_train_selected, X_test_selected = self.select_features(
            X_train_scaled, X_test_scaled, y_train_binary, k=30
        )
        
        print(f"Selected features: {X_train_selected.shape[1]}")
        print("Feature engineering completed!")
        
        return {
            'X_train': X_train_selected,
            'X_test': X_test_selected,
            'y_train': y_train,
            'y_test': y_test,
            'y_train_binary': y_train_binary,
            'y_test_binary': y_test_binary,
            'feature_names': X_train_selected.columns.tolist()
        }
    
    def encode_categorical_features(self, X_train, X_test):
        """Encode categorical features using Label Encoder"""
        categorical_features = X_train.select_dtypes(exclude=[np.number]).columns
        
        print(f"Categorical features found: {list(categorical_features)}")
        
        for feature in categorical_features:
            print(f"  Encoding {feature}...")
            
            # Fit encoder on training data
            le = LabelEncoder()
            X_train[feature] = le.fit_transform(X_train[feature].astype(str))
            self.label_encoders[feature] = le
            
            # Handle test data - unseen categories
            X_test_feature = X_test[feature].astype(str)
            test_categories = set(X_test_feature.unique())
            train_categories = set(le.classes_)
            
            # Map unseen categories to the most frequent training category
            unseen_categories = test_categories - train_categories
            if unseen_categories:
                print(f"    Found unseen categories in {feature}: {unseen_categories}")
                most_frequent = X_train[feature].mode()[0]
                X_test_feature = X_test_feature.apply(
                    lambda x: le.classes_[most_frequent] if x in unseen_categories else x
                )
            
            X_test[feature] = le.transform(X_test_feature)
        
        return X_train, X_test
    
    def scale_features(self, X_train, X_test):
        """Scale features using StandardScaler"""
        # Fit scaler on training data only
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrame
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
        
        return X_train_scaled, X_test_scaled
    
    def select_features(self, X_train, X_test, y_train, k=30, method='mutual_info'):
        """Select top k features using specified method"""
        if method == 'chi2':
            # Make sure all values are non-negative for chi2
            X_train_pos = X_train - X_train.min() + 1e-5
            X_test_pos = X_test - X_test.min() + 1e-5
            selector = SelectKBest(score_func=chi2, k=k)
            X_train_selected = selector.fit_transform(X_train_pos, y_train)
            X_test_selected = selector.transform(X_test_pos)
        else:
            # Use mutual information
            selector = SelectKBest(score_func=mutual_info_classif, k=k)
            X_train_selected = selector.fit_transform(X_train, y_train)
            X_test_selected = selector.transform(X_test)
        
        self.feature_selector = selector
        
        # Get selected feature names
        selected_indices = selector.get_support(indices=True)
        self.selected_features = X_train.columns[selected_indices].tolist()
        
        # Convert back to DataFrame
        X_train_selected = pd.DataFrame(X_train_selected, columns=self.selected_features, index=X_train.index)
        X_test_selected = pd.DataFrame(X_test_selected, columns=self.selected_features, index=X_test.index)
        
        print(f"Selected features: {self.selected_features}")
        
        return X_train_selected, X_test_selected
    
    def plot_feature_importance(self, X_train, y_train, model=None):
        """Plot feature importance if model supports it"""
        if model and hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': X_train.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            plt.figure(figsize=(12, 8))
            top_features = importance_df.head(15)
            plt.barh(range(len(top_features)), top_features['importance'])
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('Feature Importance')
            plt.title('Top 15 Most Important Features')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig('../results/feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            return importance_df
        else:
            print("Model doesn't support feature importance analysis")
            return None
    
    def plot_correlation_matrix(self, X_train, save_path='../results/correlation_matrix.png'):
        """Plot correlation matrix of features"""
        plt.figure(figsize=(12, 10))
        
        # Calculate correlation matrix
        corr_matrix = X_train.corr()
        
        # Create heatmap
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=False, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5)
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def get_preprocessing_summary(self):
        """Get summary of preprocessing steps applied"""
        summary = {
            'label_encoders': list(self.label_encoders.keys()),
            'scaling_applied': self.scaler is not None,
            'feature_selection_applied': self.feature_selector is not None,
            'selected_features_count': len(self.selected_features) if self.selected_features else 0,
            'selected_features': self.selected_features
        }
        
        print("\n" + "="*50)
        print("PREPROCESSING SUMMARY")
        print("="*50)
        for key, value in summary.items():
            print(f"{key}: {value}")
        
        return summary

# Test the feature engineer
if __name__ == "__main__":
    from data_loader import NIDSDataLoader
    
    # Load data
    loader = NIDSDataLoader()
    train_data, test_data = loader.load_data()
    
    # Initialize feature engineer
    fe = NIDSFeatureEngineer()
    
    # Process data
    processed_data = fe.preprocess_data(train_data, test_data)
    
    # Show summary
    fe.get_preprocessing_summary()
    
    # Plot correlation matrix
    fe.plot_correlation_matrix(processed_data['X_train'])

# """
# Feature Engineering Module for Network Intrusion Detection System (NIDS)
# Handles feature selection, transformation, and engineering for network traffic data
# """

# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
# from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
# from sklearn.decomposition import PCA
# from sklearn.ensemble import RandomForestClassifier
# import logging

# class FeatureEngineer:
#     """
#     Class for feature engineering and preprocessing
#     """
    
#     def __init__(self):
#         """
#         Initialize the feature engineer
#         """
#         self.scaler = None
#         self.selector = None
#         self.pca = None
#         self.feature_names = None
#         self.selected_features = None
        
#         # Setup logging
#         logging.basicConfig(level=logging.INFO)
#         self.logger = logging.getLogger(__name__)
    
#     def scale_features(self, X_train, X_test, method='standard'):
#         """
#         Scale features using different scaling methods
        
#         Args:
#             X_train (np.array): Training features
#             X_test (np.array): Test features
#             method (str): Scaling method ('standard', 'minmax', 'robust')
            
#         Returns:
#             tuple: (X_train_scaled, X_test_scaled)
#         """
#         if method == 'standard':
#             self.scaler = StandardScaler()
#         elif method == 'minmax':
#             self.scaler = MinMaxScaler()
#         elif method == 'robust':
#             self.scaler = RobustScaler()
#         else:
#             raise ValueError("Method must be 'standard', 'minmax', or 'robust'")
        
#         X_train_scaled = self.scaler.fit_transform(X_train)
#         X_test_scaled = self.scaler.transform(X_test)
        
#         self.logger.info(f"Features scaled using {method} scaling")
#         return X_train_scaled, X_test_scaled
    
#     def select_features_univariate(self, X_train, y_train, X_test, k=10, score_func=f_classif):
#         """
#         Select features using univariate statistical tests
        
#         Args:
#             X_train (np.array): Training features
#             y_train (np.array): Training labels
#             X_test (np.array): Test features
#             k (int): Number of features to select
#             score_func: Scoring function for feature selection
            
#         Returns:
#             tuple: (X_train_selected, X_test_selected, selected_feature_indices)
#         """
#         self.selector = SelectKBest(score_func=score_func, k=k)
        
#         X_train_selected = self.selector.fit_transform(X_train, y_train)
#         X_test_selected = self.selector.transform(X_test)
        
#         selected_indices = self.selector.get_support(indices=True)
        
#         self.logger.info(f"Selected {k} features using univariate selection")
#         self.logger.info(f"Selected feature indices: {selected_indices}")
        
#         return X_train_selected, X_test_selected, selected_indices
    
#     def select_features_rfe(self, X_train, y_train, X_test, n_features=10, estimator=None):
#         """
#         Select features using Recursive Feature Elimination (RFE)
        
#         Args:
#             X_train (np.array): Training features
#             y_train (np.array): Training labels
#             X_test (np.array): Test features
#             n_features (int): Number of features to select
#             estimator: Estimator for RFE (default: RandomForestClassifier)
            
#         Returns:
#             tuple: (X_train_selected, X_test_selected, selected_feature_indices)
#         """
#         if estimator is None:
#             estimator = RandomForestClassifier(n_estimators=100, random_state=42)
        
#         self.selector = RFE(estimator=estimator, n_features_to_select=n_features)
        
#         X_train_selected = self.selector.fit_transform(X_train, y_train)
#         X_test_selected = self.selector.transform(X_test)
        
#         selected_indices = self.selector.get_support(indices=True)
        
#         self.logger.info(f"Selected {n_features} features using RFE")
#         self.logger.info(f"Selected feature indices: {selected_indices}")
        
#         return X_train_selected, X_test_selected, selected_indices
    
#     def apply_pca(self, X_train, X_test, n_components=0.95):
#         """
#         Apply Principal Component Analysis for dimensionality reduction
        
#         Args:
#             X_train (np.array): Training features
#             X_test (np.array): Test features
#             n_components (int or float): Number of components or variance ratio
            
#         Returns:
#             tuple: (X_train_pca, X_test_pca)
#         """
#         self.pca = PCA(n_components=n_components)
        
#         X_train_pca = self.pca.fit_transform(X_train)
#         X_test_pca = self.pca.transform(X_test)
        
#         explained_variance = self.pca.explained_variance_ratio_.sum()
#         n_components_used = self.pca.n_components_
        
#         self.logger.info(f"PCA applied: {n_components_used} components explaining {explained_variance:.3f} variance")
        
#         return X_train_pca, X_test_pca
    
#     def create_network_features(self, df):
#         """
#         Create network-specific features from raw network data
        
#         Args:
#             df (pd.DataFrame): Raw network data
            
#         Returns:
#             pd.DataFrame: DataFrame with engineered features
#         """
#         engineered_df = df.copy()
        
#         # Example network feature engineering
#         # (These would be adapted based on your specific network data format)
        
#         # Flow duration-based features
#         if 'flow_duration' in df.columns:
#             engineered_df['flow_duration_log'] = np.log1p(df['flow_duration'])
#             engineered_df['is_short_flow'] = (df['flow_duration'] < 1000).astype(int)
        
#         # Packet size features
#         if 'total_fwd_packets' in df.columns and 'total_bwd_packets' in df.columns:
#             engineered_df['total_packets'] = df['total_fwd_packets'] + df['total_bwd_packets']
#             engineered_df['packet_ratio'] = df['total_fwd_packets'] / (df['total_bwd_packets'] + 1e-8)
        
#         # Byte-based features
#         if 'total_length_fwd_packets' in df.columns and 'total_length_bwd_packets' in df.columns:
#             engineered_df['total_bytes'] = df['total_length_fwd_packets'] + df['total_length_bwd_packets']
#             engineered_df['bytes_per_packet'] = engineered_df['total_bytes'] / (engineered_df['total_packets'] + 1e-8)
        
#         # Flow rate features
#         if 'flow_bytes_s' in df.columns:
#             engineered_df['flow_bytes_s_log'] = np.log1p(df['flow_bytes_s'])
#             engineered_df['is_high_rate'] = (df['flow_bytes_s'] > df['flow_bytes_s'].quantile(0.9)).astype(int)
        
#         # Inter-arrival time features
#         if 'flow_iat_mean' in df.columns:
#             engineered_df['flow_iat_mean_log'] = np.log1p(df['flow_iat_mean'])
#             engineered_df['is_regular_timing'] = (df['flow_iat_mean'] < df['flow_iat_mean'].median()).astype(int)
        
#         self.logger.info(f"Network features engineered. New shape: {engineered_df.shape}")
        
#         return engineered_df
    
#     def detect_outliers(self, X, method='iqr', threshold=1.5):
#         """
#         Detect outliers in the data
        
#         Args:
#             X (np.array): Feature matrix
#             method (str): Outlier detection method ('iqr', 'zscore')
#             threshold (float): Threshold for outlier detection
            
#         Returns:
#             np.array: Boolean mask of outliers
#         """
#         if method == 'iqr':
#             Q1 = np.percentile(X, 25, axis=0)
#             Q3 = np.percentile(X, 75, axis=0)
#             IQR = Q3 - Q1
            
#             lower_bound = Q1 - threshold * IQR
#             upper_bound = Q3 + threshold * IQR
            
#             outliers = (X < lower_bound) | (X > upper_bound)
#             outlier_mask = np.any(outliers, axis=1)
            
#         elif method == 'zscore':
#             z_scores = np.abs((X - np.mean(X, axis=0)) / np.std(X, axis=0))
#             outlier_mask = np.any(z_scores > threshold, axis=1)
        
#         else:
#             raise ValueError("Method must be 'iqr' or 'zscore'")
        
#         outlier_count = np.sum(outlier_mask)
#         self.logger.info(f"Detected {outlier_count} outliers using {method} method")
        
#         return outlier_mask
    
#     def get_feature_importance(self, X_train, y_train, feature_names=None):
#         """
#         Get feature importance using Random Forest
        
#         Args:
#             X_train (np.array): Training features
#             y_train (np.array): Training labels
#             feature_names (list): Names of features
            
#         Returns:
#             pd.DataFrame: Feature importance scores
#         """
#         rf = RandomForestClassifier(n_estimators=100, random_state=42)
#         rf.fit(X_train, y_train)
        
#         importances = rf.feature_importances_
        
#         if feature_names is None:
#             feature_names = [f'feature_{i}' for i in range(X_train.shape[1])]
        
#         importance_df = pd.DataFrame({
#             'feature': feature_names,
#             'importance': importances
#         }).sort_values('importance', ascending=False)
        
#         self.logger.info("Feature importance calculated using Random Forest")
        
#         return importance_df
    
#     def create_interaction_features(self, X, feature_pairs=None):
#         """
#         Create interaction features between selected feature pairs
        
#         Args:
#             X (np.array): Feature matrix
#             feature_pairs (list): List of tuples indicating feature pairs
            
#         Returns:
#             np.array: Extended feature matrix with interaction features
#         """
#         if feature_pairs is None:
#             # Select top features for interaction (example)
#             n_features = min(5, X.shape[1])
#             feature_pairs = [(i, j) for i in range(n_features) for j in range(i+1, n_features)]
        
#         interaction_features = []
        
#         for i, j in feature_pairs:
#             if i < X.shape[1] and j < X.shape[1]:
#                 # Multiplication interaction
#                 interaction = X[:, i] * X[:, j]
#                 interaction_features.append(interaction.reshape(-1, 1))
        
#         if interaction_features:
#             interaction_matrix = np.hstack(interaction_features)
#             extended_X = np.hstack([X, interaction_matrix])
            
#             self.logger.info(f"Created {len(interaction_features)} interaction features")
#             return extended_X
#         else:
#             return X

# if __name__ == "__main__":
#     # Example usage
#     from data_loader import NetworkDataLoader
    
#     # Load sample data
#     loader = NetworkDataLoader()
#     sample_data = loader.create_sample_dataset(n_samples=1000, n_features=20)
#     X_train, X_test, y_train, y_test = loader.preprocess_data()
    
#     # Initialize feature engineer
#     fe = FeatureEngineer()
    
#     # Scale features
#     X_train_scaled, X_test_scaled = fe.scale_features(X_train, X_test, method='standard')
#     print(f"Scaled features shape: {X_train_scaled.shape}")
    
#     # Select features using univariate selection
#     X_train_selected, X_test_selected, selected_indices = fe.select_features_univariate(
#         X_train_scaled, y_train, X_test_scaled, k=10
#     )
#     print(f"Selected features shape: {X_train_selected.shape}")
    
#     # Apply PCA
#     X_train_pca, X_test_pca = fe.apply_pca(X_train_scaled, X_test_scaled, n_components=0.95)
#     print(f"PCA features shape: {X_train_pca.shape}")
    
#     # Get feature importance
#     feature_names = [f'feature_{i}' for i in range(X_train.shape[1])]
#     importance_df = fe.get_feature_importance(X_train, y_train, feature_names)
#     print(f"\nTop 5 important features:")
#     print(importance_df.head())
