"""
Model Trainer Module for Network Intrusion Detection System (NIDS)
Handles training and evaluation of machine learning models for intrusion detection
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
import logging
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

class ModelTrainer:
    """
    Class for training and evaluating machine learning models
    """
    
    def __init__(self):
        """
        Initialize the model trainer
        """
        self.models = {}
        self.trained_models = {}
        self.model_scores = {}
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """
        Initialize different ML models
        """
        self.models = {
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),
            'gradient_boost': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            ),
            'svm': SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True,
                random_state=42
            ),
            'logistic_regression': LogisticRegression(
                max_iter=1000,
                random_state=42
            ),
            'knn': KNeighborsClassifier(
                n_neighbors=5,
                algorithm='auto'
            ),
            'naive_bayes': GaussianNB(),
            'decision_tree': DecisionTreeClassifier(
                max_depth=10,
                random_state=42
            )
        }
    
    def train_model(self, model_name, X_train, y_train, X_test=None, y_test=None):
        """
        Train a specific model
        
        Args:
            model_name (str): Name of the model to train
            X_train (np.array): Training features
            y_train (np.array): Training labels
            X_test (np.array): Test features (optional)
            y_test (np.array): Test labels (optional)
            
        Returns:
            dict: Training results
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not available. Choose from: {list(self.models.keys())}")
        
        self.logger.info(f"Training {model_name} model...")
        
        # Train the model
        model = self.models[model_name]
        model.fit(X_train, y_train)
        
        # Store trained model
        self.trained_models[model_name] = model
        
        # Evaluate if test data is provided
        results = {'model_name': model_name}
        
        if X_test is not None and y_test is not None:
            results.update(self.evaluate_model(model_name, X_test, y_test))
        
        self.logger.info(f"{model_name} training completed")
        
        return results
    
    def train_all_models(self, X_train, y_train, X_test=None, y_test=None):
        """
        Train all available models
        
        Args:
            X_train (np.array): Training features
            y_train (np.array): Training labels
            X_test (np.array): Test features (optional)
            y_test (np.array): Test labels (optional)
            
        Returns:
            dict: Results for all models
        """
        all_results = {}
        
        for model_name in self.models.keys():
            try:
                results = self.train_model(model_name, X_train, y_train, X_test, y_test)
                all_results[model_name] = results
            except Exception as e:
                self.logger.error(f"Error training {model_name}: {str(e)}")
                all_results[model_name] = {'error': str(e)}
        
        return all_results
    
    def evaluate_model(self, model_name, X_test, y_test):
        """
        Evaluate a trained model
        
        Args:
            model_name (str): Name of the trained model
            X_test (np.array): Test features
            y_test (np.array): Test labels
            
        Returns:
            dict: Evaluation metrics
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        model = self.trained_models[model_name]
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted')
        }
        
        # Add ROC AUC for binary classification
        if len(np.unique(y_test)) == 2 and y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba[:, 1])
        
        # Store metrics
        self.model_scores[model_name] = metrics
        
        return metrics
    
    def get_classification_report(self, model_name, X_test, y_test):
        """
        Get detailed classification report
        
        Args:
            model_name (str): Name of the trained model
            X_test (np.array): Test features
            y_test (np.array): Test labels
            
        Returns:
            str: Classification report
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        model = self.trained_models[model_name]
        y_pred = model.predict(X_test)
        
        return classification_report(y_test, y_pred)
    
    def get_confusion_matrix(self, model_name, X_test, y_test):
        """
        Get confusion matrix
        
        Args:
            model_name (str): Name of the trained model
            X_test (np.array): Test features
            y_test (np.array): Test labels
            
        Returns:
            np.array: Confusion matrix
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        model = self.trained_models[model_name]
        y_pred = model.predict(X_test)
        
        return confusion_matrix(y_test, y_pred)
    
    def cross_validate_model(self, model_name, X, y, cv=5):
        """
        Perform cross-validation on a model
        
        Args:
            model_name (str): Name of the model
            X (np.array): Features
            y (np.array): Labels
            cv (int): Number of cross-validation folds
            
        Returns:
            dict: Cross-validation scores
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not available")
        
        model = self.models[model_name]
        
        # Perform cross-validation
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
        
        results = {
            'cv_scores': cv_scores,
            'mean_cv_score': cv_scores.mean(),
            'std_cv_score': cv_scores.std()
        }
        
        self.logger.info(f"Cross-validation for {model_name}: {results['mean_cv_score']:.3f} (+/- {results['std_cv_score']:.3f})")
        
        return results
    
    def hyperparameter_tuning(self, model_name, X_train, y_train, param_grid, cv=3):
        """
        Perform hyperparameter tuning using GridSearchCV
        
        Args:
            model_name (str): Name of the model
            X_train (np.array): Training features
            y_train (np.array): Training labels
            param_grid (dict): Parameter grid for tuning
            cv (int): Number of cross-validation folds
            
        Returns:
            dict: Best parameters and score
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not available")
        
        model = self.models[model_name]
        
        self.logger.info(f"Starting hyperparameter tuning for {model_name}...")
        
        # Perform grid search
        grid_search = GridSearchCV(
            model, param_grid, cv=cv, scoring='accuracy', n_jobs=-1
        )
        grid_search.fit(X_train, y_train)
        
        # Update model with best parameters
        self.models[model_name] = grid_search.best_estimator_
        
        results = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'best_estimator': grid_search.best_estimator_
        }
        
        self.logger.info(f"Best parameters for {model_name}: {results['best_params']}")
        self.logger.info(f"Best score: {results['best_score']:.3f}")
        
        return results
    
    def create_neural_network(self, input_dim, n_classes, hidden_layers=[64, 32]):
        """
        Create a neural network using TensorFlow/Keras
        
        Args:
            input_dim (int): Input dimension
            n_classes (int): Number of classes
            hidden_layers (list): Hidden layer sizes
            
        Returns:
            keras.Model: Neural network model
        """
        model = keras.Sequential()
        
        # Input layer
        model.add(layers.Dense(hidden_layers[0], activation='relu', input_shape=(input_dim,)))
        model.add(layers.Dropout(0.3))
        
        # Hidden layers
        for hidden_size in hidden_layers[1:]:
            model.add(layers.Dense(hidden_size, activation='relu'))
            model.add(layers.Dropout(0.3))
        
        # Output layer
        if n_classes == 2:
            model.add(layers.Dense(1, activation='sigmoid'))
            model.compile(
                optimizer='adam',
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
        else:
            model.add(layers.Dense(n_classes, activation='softmax'))
            model.compile(
                optimizer='adam',
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
        
        return model
    
    def train_neural_network(self, X_train, y_train, X_test, y_test, 
                           hidden_layers=[64, 32], epochs=100, batch_size=32):
        """
        Train a neural network
        
        Args:
            X_train (np.array): Training features
            y_train (np.array): Training labels
            X_test (np.array): Test features
            y_test (np.array): Test labels
            hidden_layers (list): Hidden layer sizes
            epochs (int): Number of training epochs
            batch_size (int): Batch size
            
        Returns:
            tuple: (model, history)
        """
        n_classes = len(np.unique(y_train))
        input_dim = X_train.shape[1]
        
        # Create model
        model = self.create_neural_network(input_dim, n_classes, hidden_layers)
        
        # Add early stopping
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Train model
        self.logger.info("Training neural network...")
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            callbacks=[early_stopping],
            verbose=1
        )
        
        # Store trained model
        self.trained_models['neural_network'] = model
        
        return model, history
    
    def save_model(self, model_name, filepath):
        """
        Save a trained model
        
        Args:
            model_name (str): Name of the trained model
            filepath (str): Path to save the model
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        model = self.trained_models[model_name]
        
        if model_name == 'neural_network':
            model.save(filepath)
        else:
            joblib.dump(model, filepath)
        
        self.logger.info(f"Model {model_name} saved to {filepath}")
    
    def load_model(self, model_name, filepath):
        """
        Load a saved model
        
        Args:
            model_name (str): Name to assign to the loaded model
            filepath (str): Path to the saved model
        """
        if model_name == 'neural_network':
            model = keras.models.load_model(filepath)
        else:
            model = joblib.load(filepath)
        
        self.trained_models[model_name] = model
        self.logger.info(f"Model {model_name} loaded from {filepath}")
        
        return model
    
    def get_best_model(self):
        """
        Get the best performing model based on accuracy
        
        Returns:
            tuple: (best_model_name, best_score)
        """
        if not self.model_scores:
            raise ValueError("No models have been evaluated yet")
        
        best_model = max(self.model_scores.items(), key=lambda x: x[1]['accuracy'])
        
        return best_model[0], best_model[1]['accuracy']
    
    def compare_models(self):
        """
        Compare all trained models
        
        Returns:
            pd.DataFrame: Comparison of model performances
        """
        if not self.model_scores:
            raise ValueError("No models have been evaluated yet")
        
        comparison_data = []
        for model_name, scores in self.model_scores.items():
            row = {'Model': model_name}
            row.update(scores)
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('accuracy', ascending=False)
        
        return comparison_df

if __name__ == "__main__":
    import time
    
    # Example usage
    from data_loader import NIDSDataLoader
    from feature_engineer import NIDSFeatureEngineer
    
    # Load and preprocess data
    loader = NIDSDataLoader()
    train_data, test_data = loader.load_data()
    
    # Feature engineering
    fe = NIDSFeatureEngineer()
    processed_data = fe.preprocess_data(train_data, test_data)
    
    X_train = processed_data['X_train'].values
    X_test = processed_data['X_test'].values
    y_train = processed_data['y_train_binary']
    y_test = processed_data['y_test_binary']
    
    print("\n" + "="*50)
    print("MODEL TRAINING AND EVALUATION")
    print("="*50)
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Store training times and results
    training_results = {}
    
    # Train each model individually with timing
    for model_name in trainer.models.keys():
        print(f"\nTraining {model_name.replace('_', ' ').title()}...")
        
        start_time = time.time()
        try:
            results = trainer.train_model(model_name, X_train, y_train, X_test, y_test)
            training_time = time.time() - start_time
            
            # Get detailed metrics
            metrics = trainer.model_scores[model_name]
            
            # Add training time and AUC if available
            metrics['training_time'] = training_time
            
            # Try to get AUC score
            try:
                model = trainer.trained_models[model_name]
                if hasattr(model, 'predict_proba'):
                    from sklearn.metrics import roc_auc_score
                    y_pred_proba = model.predict_proba(X_test)
                    if len(np.unique(y_test)) == 2:
                        auc_score = roc_auc_score(y_test, y_pred_proba[:, 1])
                        metrics['auc'] = auc_score
            except:
                metrics['auc'] = 0.0
            
            training_results[model_name] = metrics
            
            print(f"  ✅ Completed in {training_time:.2f} seconds")
            print(f"  📊 Accuracy: {metrics['accuracy']:.4f}")
            print(f"  📊 F1-Score: {metrics['f1_score']:.4f}")
            
        except Exception as e:
            print(f"  ❌ Failed: {str(e)}")
            training_time = time.time() - start_time
            training_results[model_name] = {'error': str(e), 'training_time': training_time}
    
    print(f"\n🎉 All models trained successfully!")
    
    # Create comparison DataFrame
    comparison_data = []
    for model_name, metrics in training_results.items():
        if 'error' not in metrics:
            row = {
                'Model': model_name.replace('_', ' ').title(),
                'accuracy': metrics['accuracy'],
                'precision': metrics['precision'],
                'recall': metrics['recall'],
                'f1': metrics['f1_score'],
                'auc': metrics.get('auc', 0.0),
                'training_time': metrics['training_time']
            }
            comparison_data.append(row)
    
    # Sort by F1 score
    comparison_data.sort(key=lambda x: x['f1'], reverse=True)
    
    print(f"\nModel Performance Summary:")
    
    # Create formatted table
    headers = ['Model', 'accuracy', 'precision', 'recall', 'f1', 'auc', 'training_time']
    
    # Print header
    header_line = ""
    for i, header in enumerate(headers):
        if i == 0:
            header_line += f"{header:<20}"
        else:
            header_line += f"{header:>10}"
    print(header_line)
    
    # Print data rows
    for row in comparison_data:
        line = f"{row['Model']:<20}"
        line += f"{row['accuracy']:>10.4f}"
        line += f"{row['precision']:>10.4f}"
        line += f"{row['recall']:>10.4f}"
        line += f"{row['f1']:>10.4f}"
        line += f"{row['auc']:>10.4f}"
        line += f"{row['training_time']:>10.2f}"
        print(line)
    
    # Get best model
    if comparison_data:
        best_model_data = comparison_data[0]
        print(f"\n🏆 Best model based on f1: {best_model_data['Model']}")
        print(f"🎯 F1 Score: {best_model_data['f1']:.4f}")
    
    print("\nModel training and evaluation completed!")
