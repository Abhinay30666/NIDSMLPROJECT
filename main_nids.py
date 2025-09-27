"""
Main NIDS Application
Network Intrusion Detection System - Main orchestration module
"""

import argparse
import os
import sys
import logging
import json
import time
from datetime import datetime
import threading

# Import custom modules
from data_loader import NIDSDataLoader
from feature_engineer import NIDSFeatureEngineer
from model_trainer import ModelTrainer
from real_time_detector import RealTimeDetector

class NIDS:
    """
    Main Network Intrusion Detection System class
    """
    
    def __init__(self, config_file=None):
        """
        Initialize NIDS
        
        Args:
            config_file (str): Path to configuration file
        """
        self.config = self.load_config(config_file)
        self.data_loader = NIDSDataLoader()
        self.feature_engineer = NIDSFeatureEngineer()
        self.model_trainer = ModelTrainer()
        self.real_time_detector = RealTimeDetector()
        
        # Setup logging
        self.setup_logging()
        self.logger = logging.getLogger(__name__)
        
        self.logger.info("NIDS initialized successfully")
    
    def load_config(self, config_file):
        """
        Load configuration from file or use defaults
        
        Args:
            config_file (str): Path to config file
            
        Returns:
            dict: Configuration dictionary
        """
        default_config = {
            'data': {
                'dataset_path': None,
                'test_size': 0.2,
                'random_state': 42
            },
            'feature_engineering': {
                'scaling_method': 'standard',
                'feature_selection': True,
                'n_features': 20,
                'pca_components': 0.95
            },
            'models': {
                'train_all': True,
                'best_model_only': False,
                'hyperparameter_tuning': False,
                'cross_validation': True
            },
            'real_time': {
                'interface': None,
                'filter': None,
                'threshold': 0.5,
                'save_detections': True,
                'detection_file': 'detections.json'
            },
            'logging': {
                'level': 'INFO',
                'file': 'nids.log'
            }
        }
        
        if config_file and os.path.exists(config_file):
            try:
                with open(config_file, 'r') as f:
                    user_config = json.load(f)
                
                # Update default config with user config
                self.update_config(default_config, user_config)
                
            except Exception as e:
                print(f"Error loading config file: {e}")
                print("Using default configuration")
        
        return default_config
    
    def update_config(self, default_config, user_config):
        """
        Recursively update default config with user config
        
        Args:
            default_config (dict): Default configuration
            user_config (dict): User configuration
        """
        for key, value in user_config.items():
            if key in default_config:
                if isinstance(value, dict) and isinstance(default_config[key], dict):
                    self.update_config(default_config[key], value)
                else:
                    default_config[key] = value
    
    def setup_logging(self):
        """
        Setup logging configuration
        """
        log_level = getattr(logging, self.config['logging']['level'].upper())
        log_file = self.config['logging']['file']
        
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
    
    def train_models(self, dataset_path=None):
        """
        Train machine learning models
        
        Args:
            dataset_path (str): Path to training dataset
            
        Returns:
            dict: Training results
        """
        self.logger.info("Starting model training phase...")
        
        # Load data
        if dataset_path:
            train_data, test_data = self.data_loader.load_data(dataset_path, None)
        else:
            # Create sample data for demonstration
            self.logger.info("No dataset provided, creating sample data...")
            train_data, test_data = self.data_loader.create_synthetic_dataset()
        
        # Preprocess data using feature engineer
        processed_data = self.feature_engineer.preprocess_data(train_data, test_data)
        
        X_train = processed_data['X_train'].values
        X_test = processed_data['X_test'].values
        y_train = processed_data['y_train_binary']
        y_test = processed_data['y_test_binary']
        
        # Train models
        results = {}
        
        if self.config['models']['train_all']:
            # Train all models
            results = self.model_trainer.train_all_models(X_train, y_train, X_test, y_test)
            
            # Cross-validation
            if self.config['models']['cross_validation']:
                for model_name in self.model_trainer.models.keys():
                    try:
                        cv_results = self.model_trainer.cross_validate_model(
                            model_name, X_train, y_train
                        )
                        results[model_name]['cv_results'] = cv_results
                    except Exception as e:
                        self.logger.warning(f"Cross-validation failed for {model_name}: {e}")
            
            # Train neural network
            try:
                nn_model, history = self.model_trainer.train_neural_network(
                    X_train, y_train, X_test, y_test, epochs=50
                )
                
                # Evaluate neural network
                nn_loss, nn_accuracy = nn_model.evaluate(X_test, y_test, verbose=0)
                results['neural_network'] = {
                    'accuracy': nn_accuracy,
                    'loss': nn_loss
                }
                
            except Exception as e:
                self.logger.warning(f"Neural network training failed: {e}")
        
        # Save best model
        try:
            best_model_name, best_score = self.model_trainer.get_best_model()
            self.logger.info(f"Best model: {best_model_name} with accuracy: {best_score:.3f}")
            
            # Save the best model
            model_filename = f"best_model_{best_model_name}.pkl"
            self.model_trainer.save_model(best_model_name, model_filename)
            results['best_model'] = {
                'name': best_model_name,
                'score': best_score,
                'filename': model_filename
            }
            
        except Exception as e:
            self.logger.error(f"Error saving best model: {e}")
        
        self.logger.info("Model training completed")
        return results
    
    def start_real_time_detection(self, model_path=None, interface=None, duration=None):
        """
        Start real-time intrusion detection
        
        Args:
            model_path (str): Path to trained model
            interface (str): Network interface to monitor
            duration (int): Monitoring duration in seconds
        """
        self.logger.info("Starting real-time detection...")
        
        # Load model
        if model_path and os.path.exists(model_path):
            self.real_time_detector.load_model(model_path)
        else:
            self.logger.warning("No valid model path provided, using mock model for demonstration")
            # Create a simple mock model
            self._create_mock_model()
        
        # Set detection threshold
        self.real_time_detector.threshold = self.config['real_time']['threshold']
        
        # Start monitoring
        if interface is None:
            interface = self.config['real_time']['interface']
        
        try:
            if duration:
                # Run for specified duration
                monitor_thread = threading.Thread(
                    target=self.real_time_detector.start_monitoring,
                    args=(interface, self.config['real_time']['filter'])
                )
                monitor_thread.daemon = True
                monitor_thread.start()
                
                # Simulate traffic for demonstration
                self.real_time_detector.simulate_network_traffic(
                    duration=duration, packets_per_second=10
                )
                
                self.real_time_detector.stop_monitoring()
                
            else:
                # Run indefinitely
                self.real_time_detector.start_monitoring(
                    interface, self.config['real_time']['filter']
                )
        
        except KeyboardInterrupt:
            self.logger.info("Stopping real-time detection...")
            self.real_time_detector.stop_monitoring()
        
        # Save detections
        if self.config['real_time']['save_detections']:
            detection_file = self.config['real_time']['detection_file']
            self.real_time_detector.save_detections_to_file(detection_file)
        
        # Print statistics
        stats = self.real_time_detector.get_statistics()
        self.logger.info(f"Detection statistics: {stats}")
        
        return stats
    
    def _create_mock_model(self):
        """
        Create a mock model for demonstration purposes
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.datasets import make_classification
        import joblib
        
        # Generate sample data
        X, y = make_classification(n_samples=1000, n_features=14, n_classes=2, random_state=42)
        
        # Train mock model
        mock_model = RandomForestClassifier(n_estimators=50, random_state=42)
        mock_model.fit(X, y)
        
        # Save mock model
        mock_model_path = 'mock_nids_model.pkl'
        joblib.dump(mock_model, mock_model_path)
        
        # Load in detector
        self.real_time_detector.load_model(mock_model_path)
        
        self.logger.info("Mock model created and loaded for demonstration")
    
    def run_full_pipeline(self, dataset_path=None, model_output_dir='models'):
        """
        Run the complete NIDS pipeline: training + real-time detection
        
        Args:
            dataset_path (str): Path to training dataset
            model_output_dir (str): Directory to save models
            
        Returns:
            dict: Complete pipeline results
        """
        self.logger.info("Starting full NIDS pipeline...")
        
        # Create model output directory
        os.makedirs(model_output_dir, exist_ok=True)
        
        # Phase 1: Train models
        training_results = self.train_models(dataset_path)
        
        # Phase 2: Run real-time detection with best model
        best_model_info = training_results.get('best_model', {})
        model_path = best_model_info.get('filename')
        
        if model_path and os.path.exists(model_path):
            # Move model to output directory
            new_model_path = os.path.join(model_output_dir, os.path.basename(model_path))
            os.rename(model_path, new_model_path)
            model_path = new_model_path
        
        # Run real-time detection for 60 seconds as demonstration
        detection_stats = self.start_real_time_detection(
            model_path=model_path, 
            duration=60
        )
        
        # Combine results
        pipeline_results = {
            'training_results': training_results,
            'detection_stats': detection_stats,
            'model_path': model_path,
            'timestamp': datetime.now().isoformat()
        }
        
        # Save pipeline results
        results_file = os.path.join(model_output_dir, 'pipeline_results.json')
        with open(results_file, 'w') as f:
            json.dump(pipeline_results, f, indent=2, default=str)
        
        self.logger.info("Full NIDS pipeline completed successfully")
        return pipeline_results
    
    def generate_report(self, results):
        """
        Generate a summary report of NIDS performance
        
        Args:
            results (dict): Pipeline results
            
        Returns:
            str: Formatted report
        """
        report = []
        report.append("=" * 60)
        report.append("NETWORK INTRUSION DETECTION SYSTEM - REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Training results
        if 'training_results' in results:
            report.append("TRAINING RESULTS:")
            report.append("-" * 20)
            
            training_results = results['training_results']
            
            if 'best_model' in training_results:
                best = training_results['best_model']
                report.append(f"Best Model: {best['name']}")
                report.append(f"Best Accuracy: {best['score']:.3f}")
                report.append("")
            
            # Model comparison
            if hasattr(self.model_trainer, 'model_scores') and self.model_trainer.model_scores:
                report.append("Model Performance Comparison:")
                for model_name, scores in self.model_trainer.model_scores.items():
                    report.append(f"  {model_name}:")
                    for metric, value in scores.items():
                        report.append(f"    {metric}: {value:.3f}")
                report.append("")
        
        # Detection statistics
        if 'detection_stats' in results:
            report.append("REAL-TIME DETECTION STATISTICS:")
            report.append("-" * 35)
            
            stats = results['detection_stats']
            for key, value in stats.items():
                if isinstance(value, float):
                    report.append(f"{key}: {value:.3f}")
                else:
                    report.append(f"{key}: {value}")
            report.append("")
        
        report.append("=" * 60)
        
        return "\n".join(report)

def main():
    """
    Main function for command-line interface
    """
    parser = argparse.ArgumentParser(description='Network Intrusion Detection System')
    parser.add_argument('--config', type=str, help='Configuration file path')
    parser.add_argument('--dataset', type=str, help='Dataset file path for training')
    parser.add_argument('--mode', type=str, choices=['train', 'detect', 'full'], 
                       default='full', help='Operation mode')
    parser.add_argument('--model', type=str, help='Trained model path for detection')
    parser.add_argument('--interface', type=str, help='Network interface for monitoring')
    parser.add_argument('--duration', type=int, help='Monitoring duration in seconds')
    parser.add_argument('--output-dir', type=str, default='models', 
                       help='Output directory for models and results')
    
    args = parser.parse_args()
    
    # Initialize NIDS
    nids = NIDS(config_file=args.config)
    
    try:
        if args.mode == 'train':
            # Training mode
            results = nids.train_models(args.dataset)
            print("Training completed. Results saved.")
            
        elif args.mode == 'detect':
            # Detection mode
            if not args.model:
                print("Error: Model path required for detection mode")
                sys.exit(1)
            
            stats = nids.start_real_time_detection(
                model_path=args.model,
                interface=args.interface,
                duration=args.duration
            )
            print(f"Detection completed. Statistics: {stats}")
            
        elif args.mode == 'full':
            # Full pipeline mode
            results = nids.run_full_pipeline(
                dataset_path=args.dataset,
                model_output_dir=args.output_dir
            )
            
            # Generate and print report
            report = nids.generate_report(results)
            print(report)
            
            # Save report
            report_file = os.path.join(args.output_dir, 'nids_report.txt')
            with open(report_file, 'w') as f:
                f.write(report)
            
            print(f"\nFull report saved to: {report_file}")
    
    except Exception as e:
        nids.logger.error(f"Error in main execution: {e}")
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
