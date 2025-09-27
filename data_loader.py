import pandas as pd
import numpy as np
import os
from urllib.request import urlretrieve

class NIDSDataLoader:
    def __init__(self):
        """Initialize the data loader with NSL-KDD column names"""
        self.column_names = [
            'duration', 'protocol_type', 'service', 'flag', 'src_bytes',
            'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
            'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
            'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
            'num_access_files', 'num_outbound_cmds', 'is_host_login',
            'is_guest_login', 'count', 'srv_count', 'serror_rate',
            'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate',
            'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate',
            'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
            'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
            'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
            'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
            'dst_host_srv_rerror_rate', 'attack_type', 'difficulty_level'
        ]
        
    def download_nsl_kdd(self, data_dir='../data'):
        """Download NSL-KDD dataset if not already present"""
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
            
        train_file = os.path.join(data_dir, 'KDDTrain+.txt')
        test_file = os.path.join(data_dir, 'KDDTest+.txt')
        
        # Check if files already exist
        if os.path.exists(train_file) and os.path.exists(test_file):
            print("NSL-KDD dataset already exists!")
            return train_file, test_file
        
        print("NSL-KDD dataset not found. Creating synthetic dataset...")
        return None, None
        
    def load_data(self, train_path=None, test_path=None):
        """Load NSL-KDD dataset from files or create synthetic data"""
        # Try to download/find real dataset first
        if not train_path or not test_path:
            train_path, test_path = self.download_nsl_kdd()
        
        if train_path and test_path and os.path.exists(train_path):
            try:
                print("Loading real NSL-KDD dataset...")
                train_data = pd.read_csv(train_path, names=self.column_names)
                test_data = pd.read_csv(test_path, names=self.column_names)
                print(f"Loaded {len(train_data)} training samples and {len(test_data)} test samples")
                return train_data, test_data
            except Exception as e:
                print(f"Error loading real dataset: {e}")
                print("Creating synthetic dataset instead...")
        
        return self.create_synthetic_dataset()
    
    def create_synthetic_dataset(self):
        """Create realistic synthetic network traffic data"""
        print("Creating synthetic NSL-KDD-like dataset...")
        np.random.seed(42)
        n_train = 8000
        n_test = 2000
        
        def generate_samples(n_samples):
            """Generate synthetic network connection samples"""
            data = {}
            
            # Basic connection features
            data['duration'] = np.random.exponential(2, n_samples)
            data['protocol_type'] = np.random.choice(['tcp', 'udp', 'icmp'], n_samples, p=[0.7, 0.2, 0.1])
            data['service'] = np.random.choice(['http', 'ftp', 'smtp', 'telnet', 'ssh', 'domain', 'finger'], n_samples)
            data['flag'] = np.random.choice(['SF', 'S0', 'REJ', 'RSTR', 'SH'], n_samples, p=[0.6, 0.2, 0.1, 0.05, 0.05])
            
            # Data transfer features
            data['src_bytes'] = np.random.exponential(1000, n_samples)
            data['dst_bytes'] = np.random.exponential(500, n_samples)
            
            # Binary features
            data['land'] = np.random.choice([0, 1], n_samples, p=[0.99, 0.01])
            data['wrong_fragment'] = np.random.poisson(0.05, n_samples)
            data['urgent'] = np.random.poisson(0.02, n_samples)
            
            # Content features
            data['hot'] = np.random.poisson(0.3, n_samples)
            data['num_failed_logins'] = np.random.poisson(0.1, n_samples)
            data['logged_in'] = np.random.choice([0, 1], n_samples, p=[0.4, 0.6])
            data['num_compromised'] = np.random.poisson(0.02, n_samples)
            data['root_shell'] = np.random.choice([0, 1], n_samples, p=[0.98, 0.02])
            data['su_attempted'] = np.random.choice([0, 1], n_samples, p=[0.995, 0.005])
            
            # File access features
            data['num_root'] = np.random.poisson(0.05, n_samples)
            data['num_file_creations'] = np.random.poisson(0.1, n_samples)
            data['num_shells'] = np.random.poisson(0.05, n_samples)
            data['num_access_files'] = np.random.poisson(0.2, n_samples)
            data['num_outbound_cmds'] = np.random.poisson(0.01, n_samples)
            
            # Login features
            data['is_host_login'] = np.random.choice([0, 1], n_samples, p=[0.95, 0.05])
            data['is_guest_login'] = np.random.choice([0, 1], n_samples, p=[0.98, 0.02])
            
            # Traffic features
            data['count'] = np.random.poisson(15, n_samples)
            data['srv_count'] = np.random.poisson(10, n_samples)
            
            # Error rates
            data['serror_rate'] = np.random.beta(1, 20, n_samples)
            data['srv_serror_rate'] = np.random.beta(1, 20, n_samples)
            data['rerror_rate'] = np.random.beta(1, 25, n_samples)
            data['srv_rerror_rate'] = np.random.beta(1, 25, n_samples)
            
            # Service rates
            data['same_srv_rate'] = np.random.beta(8, 3, n_samples)
            data['diff_srv_rate'] = np.random.beta(2, 10, n_samples)
            data['srv_diff_host_rate'] = np.random.beta(1, 8, n_samples)
            
            # Host-based features
            data['dst_host_count'] = np.random.poisson(60, n_samples)
            data['dst_host_srv_count'] = np.random.poisson(25, n_samples)
            data['dst_host_same_srv_rate'] = np.random.beta(5, 2, n_samples)
            data['dst_host_diff_srv_rate'] = np.random.beta(2, 8, n_samples)
            data['dst_host_same_src_port_rate'] = np.random.beta(3, 4, n_samples)
            data['dst_host_srv_diff_host_rate'] = np.random.beta(1, 10, n_samples)
            
            # Host error rates
            data['dst_host_serror_rate'] = np.random.beta(1, 20, n_samples)
            data['dst_host_srv_serror_rate'] = np.random.beta(1, 20, n_samples)
            data['dst_host_rerror_rate'] = np.random.beta(1, 25, n_samples)
            data['dst_host_srv_rerror_rate'] = np.random.beta(1, 25, n_samples)
            
            # Create attack types with realistic distribution
            attack_types = np.random.choice(
                ['normal', 'dos', 'probe', 'r2l', 'u2r'], 
                n_samples, 
                p=[0.65, 0.18, 0.1, 0.05, 0.02]
            )
            
            data['attack_type'] = attack_types
            data['difficulty_level'] = np.random.randint(0, 22, n_samples)
            
            return pd.DataFrame(data)
        
        # Generate training and test data
        train_data = generate_samples(n_train)
        test_data = generate_samples(n_test)
        
        # Save synthetic data
        train_data.to_csv('../data/synthetic_train.csv', index=False)
        test_data.to_csv('../data/synthetic_test.csv', index=False)
        
        print(f"Generated {len(train_data)} training samples and {len(test_data)} test samples")
        print("Attack type distribution in training data:")
        print(train_data['attack_type'].value_counts())
        
        return train_data, test_data
    
    def get_data_info(self, train_data, test_data):
        """Display information about the loaded dataset"""
        print("\n" + "="*50)
        print("DATASET INFORMATION")
        print("="*50)
        
        print(f"Training samples: {len(train_data)}")
        print(f"Test samples: {len(test_data)}")
        print(f"Total features: {len(train_data.columns) - 1}")  # -1 for target column
        
        print("\nFeature types:")
        print(f"Numerical features: {train_data.select_dtypes(include=[np.number]).columns.tolist()}")
        print(f"Categorical features: {train_data.select_dtypes(exclude=[np.number]).columns.tolist()}")
        
        print("\nAttack type distribution:")
        print(train_data['attack_type'].value_counts())
        
        print("\nSample of first 5 rows:")
        print(train_data.head())
        
        return train_data.info()

# Test the data loader
if __name__ == "__main__":
    loader = NIDSDataLoader()
    train_data, test_data = loader.load_data()
    loader.get_data_info(train_data, test_data)



# """
# Data Loader Module for Network Intrusion Detection System (NIDS)
# Handles loading and preprocessing of network traffic datasets
# """

# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import LabelEncoder, StandardScaler
# from sklearn.model_selection import train_test_split
# import logging

# class NetworkDataLoader:
#     """
#     Class for loading and preprocessing network traffic data
#     """
    
#     def __init__(self, data_path=None):
#         """
#         Initialize the data loader
        
#         Args:
#             data_path (str): Path to the dataset file
#         """
#         self.data_path = data_path
#         self.data = None
#         self.X_train = None
#         self.X_test = None
#         self.y_train = None
#         self.y_test = None
#         self.scaler = StandardScaler()
#         self.label_encoder = LabelEncoder()
        
#         # Setup logging
#         logging.basicConfig(level=logging.INFO)
#         self.logger = logging.getLogger(__name__)
    
#     def load_data(self, file_path=None):
#         """
#         Load network traffic data from CSV file
        
#         Args:
#             file_path (str): Path to the dataset file
            
#         Returns:
#             pd.DataFrame: Loaded dataset
#         """
#         try:
#             if file_path:
#                 self.data_path = file_path
            
#             if not self.data_path:
#                 raise ValueError("No data path provided")
            
#             self.logger.info(f"Loading data from {self.data_path}")
#             self.data = pd.read_csv(self.data_path)
            
#             self.logger.info(f"Data loaded successfully. Shape: {self.data.shape}")
#             return self.data
            
#         except Exception as e:
#             self.logger.error(f"Error loading data: {str(e)}")
#             raise
    
#     def get_data_info(self):
#         """
#         Get basic information about the loaded dataset
        
#         Returns:
#             dict: Dataset information
#         """
#         if self.data is None:
#             raise ValueError("No data loaded. Call load_data() first.")
        
#         info = {
#             'shape': self.data.shape,
#             'columns': list(self.data.columns),
#             'dtypes': self.data.dtypes.to_dict(),
#             'missing_values': self.data.isnull().sum().to_dict(),
#             'unique_labels': self.data.iloc[:, -1].value_counts().to_dict() if self.data.shape[1] > 0 else {}
#         }
        
#         return info
    
#     def preprocess_data(self, target_column='label', test_size=0.2, random_state=42):
#         """
#         Preprocess the data for machine learning
        
#         Args:
#             target_column (str): Name of the target column
#             test_size (float): Proportion of test data
#             random_state (int): Random state for reproducibility
            
#         Returns:
#             tuple: (X_train, X_test, y_train, y_test)
#         """
#         if self.data is None:
#             raise ValueError("No data loaded. Call load_data() first.")
        
#         try:
#             # Separate features and target
#             if target_column in self.data.columns:
#                 X = self.data.drop(columns=[target_column])
#                 y = self.data[target_column]
#             else:
#                 # Assume last column is target
#                 X = self.data.iloc[:, :-1]
#                 y = self.data.iloc[:, -1]
            
#             # Handle categorical features
#             categorical_columns = X.select_dtypes(include=['object']).columns
#             for col in categorical_columns:
#                 le = LabelEncoder()
#                 X[col] = le.fit_transform(X[col].astype(str))
            
#             # Encode target labels
#             y_encoded = self.label_encoder.fit_transform(y)
            
#             # Split the data
#             self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
#                 X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
#             )
            
#             # Scale the features
#             self.X_train_scaled = self.scaler.fit_transform(self.X_train)
#             self.X_test_scaled = self.scaler.transform(self.X_test)
            
#             self.logger.info(f"Data preprocessing completed.")
#             self.logger.info(f"Training set shape: {self.X_train_scaled.shape}")
#             self.logger.info(f"Test set shape: {self.X_test_scaled.shape}")
            
#             return self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test
            
#         except Exception as e:
#             self.logger.error(f"Error preprocessing data: {str(e)}")
#             raise
    
#     def create_sample_dataset(self, n_samples=1000, n_features=10):
#         """
#         Create a sample network traffic dataset for testing
        
#         Args:
#             n_samples (int): Number of samples
#             n_features (int): Number of features
            
#         Returns:
#             pd.DataFrame: Sample dataset
#         """
#         np.random.seed(42)
        
#         # Generate sample features
#         feature_names = [f'feature_{i}' for i in range(n_features)]
#         data = np.random.randn(n_samples, n_features)
        
#         # Create some patterns for different attack types
#         labels = []
#         for i in range(n_samples):
#             if i < n_samples * 0.7:  # 70% normal traffic
#                 labels.append('normal')
#             elif i < n_samples * 0.85:  # 15% DoS attacks
#                 labels.append('dos')
#                 data[i] = data[i] * 2  # Amplify features for DoS
#             elif i < n_samples * 0.95:  # 10% probe attacks
#                 labels.append('probe')
#                 data[i] = data[i] + 1  # Shift features for probe
#             else:  # 5% other attacks
#                 labels.append('u2r')
#                 data[i] = data[i] * -1  # Invert features for u2r
        
#         # Create DataFrame
#         df = pd.DataFrame(data, columns=feature_names)
#         df['label'] = labels
        
#         self.data = df
#         self.logger.info(f"Sample dataset created with {n_samples} samples and {n_features} features")
        
#         return df
    
#     def get_class_distribution(self):
#         """
#         Get the distribution of classes in the dataset
        
#         Returns:
#             dict: Class distribution
#         """
#         if self.y_train is None:
#             raise ValueError("Data not preprocessed. Call preprocess_data() first.")
        
#         unique, counts = np.unique(self.y_train, return_counts=True)
#         class_names = self.label_encoder.inverse_transform(unique)
        
#         distribution = dict(zip(class_names, counts))
#         return distribution

# if __name__ == "__main__":
#     # Example usage
#     loader = NetworkDataLoader()
    
#     # Create sample data for testing
#     sample_data = loader.create_sample_dataset(n_samples=1000, n_features=10)
#     print("Sample data created:")
#     print(sample_data.head())
    
#     # Get data info
#     info = loader.get_data_info()
#     print(f"\nDataset info: {info}")
    
#     # Preprocess data
#     X_train, X_test, y_train, y_test = loader.preprocess_data()
#     print(f"\nTraining set shape: {X_train.shape}")
#     print(f"Test set shape: {X_test.shape}")
    
#     # Get class distribution
#     distribution = loader.get_class_distribution()
#     print(f"\nClass distribution: {distribution}")
