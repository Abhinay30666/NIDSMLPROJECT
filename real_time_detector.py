"""
Real-time Network Intrusion Detection Module
Handles real-time monitoring and detection of network intrusions
"""

import numpy as np
import pandas as pd
import time
import threading
import queue
import logging
from datetime import datetime
import joblib
import json
import socket
import struct
from collections import deque
import tensorflow as tf
from scapy.all import sniff, IP, TCP, UDP, ICMP
import warnings
warnings.filterwarnings('ignore')

class RealTimeDetector:
    """
    Real-time network intrusion detection system
    """
    
    def __init__(self, model_path=None, threshold=0.5):
        """
        Initialize the real-time detector
        
        Args:
            model_path (str): Path to the trained model
            threshold (float): Detection threshold
        """
        self.model = None
        self.model_path = model_path
        self.threshold = threshold
        self.is_monitoring = False
        self.packet_queue = queue.Queue(maxsize=1000)
        self.detection_queue = queue.Queue(maxsize=100)
        self.feature_buffer = deque(maxlen=100)
        self.stats = {
            'total_packets': 0,
            'processed_packets': 0,
            'detected_intrusions': 0,
            'start_time': None
        }
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Load model if provided
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """
        Load a trained model for detection
        
        Args:
            model_path (str): Path to the model file
        """
        try:
            # Try loading as TensorFlow model first
            if model_path.endswith('.h5') or model_path.endswith('.keras'):
                self.model = tf.keras.models.load_model(model_path)
                self.model_type = 'neural_network'
            else:
                # Load scikit-learn model
                self.model = joblib.load(model_path)
                self.model_type = 'sklearn'
            
            self.logger.info(f"Model loaded successfully from {model_path}")
            
        except Exception as e:
            self.logger.error(f"Error loading model: {str(e)}")
            raise
    
    def extract_packet_features(self, packet):
        """
        Extract features from a network packet
        
        Args:
            packet: Scapy packet object
            
        Returns:
            dict: Extracted features
        """
        features = {
            'timestamp': time.time(),
            'packet_size': len(packet),
            'protocol': 0,
            'src_port': 0,
            'dst_port': 0,
            'flags': 0,
            'ttl': 0,
            'header_length': 0,
            'window_size': 0
        }
        
        try:
            # Extract IP layer features
            if IP in packet:
                ip_layer = packet[IP]
                features.update({
                    'protocol': ip_layer.proto,
                    'ttl': ip_layer.ttl,
                    'header_length': ip_layer.ihl * 4,
                    'packet_size': ip_layer.len,
                    'src_ip': str(ip_layer.src),
                    'dst_ip': str(ip_layer.dst)
                })
            
            # Extract TCP layer features
            if TCP in packet:
                tcp_layer = packet[TCP]
                features.update({
                    'src_port': tcp_layer.sport,
                    'dst_port': tcp_layer.dport,
                    'flags': tcp_layer.flags,
                    'window_size': tcp_layer.window,
                    'seq_num': tcp_layer.seq,
                    'ack_num': tcp_layer.ack
                })
            
            # Extract UDP layer features
            elif UDP in packet:
                udp_layer = packet[UDP]
                features.update({
                    'src_port': udp_layer.sport,
                    'dst_port': udp_layer.dport,
                    'udp_length': udp_layer.len
                })
            
            # Extract ICMP layer features
            elif ICMP in packet:
                icmp_layer = packet[ICMP]
                features.update({
                    'icmp_type': icmp_layer.type,
                    'icmp_code': icmp_layer.code
                })
        
        except Exception as e:
            self.logger.warning(f"Error extracting packet features: {str(e)}")
        
        return features
    
    def create_flow_features(self, packet_features, window_size=10):
        """
        Create flow-based features from packet features
        
        Args:
            packet_features (dict): Individual packet features
            window_size (int): Number of packets to consider for flow
            
        Returns:
            np.array: Flow features vector
        """
        # Add packet features to buffer
        self.feature_buffer.append(packet_features)
        
        if len(self.feature_buffer) < window_size:
            return None
        
        # Extract recent packets for flow analysis
        recent_packets = list(self.feature_buffer)[-window_size:]
        
        # Calculate flow features
        flow_features = []
        
        # Basic statistics
        packet_sizes = [p['packet_size'] for p in recent_packets]
        inter_arrival_times = []
        
        for i in range(1, len(recent_packets)):
            iat = recent_packets[i]['timestamp'] - recent_packets[i-1]['timestamp']
            inter_arrival_times.append(iat)
        
        # Flow duration
        if len(recent_packets) > 1:
            flow_duration = recent_packets[-1]['timestamp'] - recent_packets[0]['timestamp']
        else:
            flow_duration = 0
        
        # Statistical features
        flow_features.extend([
            np.mean(packet_sizes),              # Average packet size
            np.std(packet_sizes),               # Packet size std dev
            np.min(packet_sizes),               # Min packet size
            np.max(packet_sizes),               # Max packet size
            len(recent_packets),                # Packet count
            flow_duration,                      # Flow duration
            np.mean(inter_arrival_times) if inter_arrival_times else 0,  # Avg IAT
            np.std(inter_arrival_times) if inter_arrival_times else 0,   # IAT std dev
        ])
        
        # Protocol distribution
        protocols = [p['protocol'] for p in recent_packets]
        protocol_counts = {1: 0, 6: 0, 17: 0}  # ICMP, TCP, UDP
        for proto in protocols:
            if proto in protocol_counts:
                protocol_counts[proto] += 1
        
        flow_features.extend(list(protocol_counts.values()))
        
        # Port analysis
        src_ports = [p['src_port'] for p in recent_packets if p['src_port'] > 0]
        dst_ports = [p['dst_port'] for p in recent_packets if p['dst_port'] > 0]
        
        flow_features.extend([
            len(set(src_ports)),                # Unique source ports
            len(set(dst_ports)),                # Unique destination ports
            sum(1 for p in dst_ports if p < 1024),  # Well-known port connections
        ])
        
        return np.array(flow_features)
    
    def packet_handler(self, packet):
        """
        Handle captured packets
        
        Args:
            packet: Scapy packet object
        """
        try:
            self.stats['total_packets'] += 1
            
            # Extract features
            packet_features = self.extract_packet_features(packet)
            
            # Add to processing queue
            if not self.packet_queue.full():
                self.packet_queue.put(packet_features)
            else:
                self.logger.warning("Packet queue full, dropping packet")
        
        except Exception as e:
            self.logger.error(f"Error handling packet: {str(e)}")
    
    def process_packets(self):
        """
        Process packets from the queue and perform detection
        """
        while self.is_monitoring:
            try:
                # Get packet features from queue
                packet_features = self.packet_queue.get(timeout=1)
                
                # Create flow features
                flow_features = self.create_flow_features(packet_features)
                
                if flow_features is not None and self.model is not None:
                    # Perform detection
                    prediction = self.detect_intrusion(flow_features)
                    
                    if prediction['is_intrusion']:
                        # Add to detection queue
                        detection_result = {
                            'timestamp': datetime.now(),
                            'packet_info': packet_features,
                            'prediction': prediction,
                            'flow_features': flow_features.tolist()
                        }
                        
                        if not self.detection_queue.full():
                            self.detection_queue.put(detection_result)
                            self.stats['detected_intrusions'] += 1
                            
                            self.logger.warning(f"INTRUSION DETECTED: {prediction}")
                
                self.stats['processed_packets'] += 1
                
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"Error processing packet: {str(e)}")
    
    def detect_intrusion(self, features):
        """
        Detect intrusion using the loaded model
        
        Args:
            features (np.array): Feature vector
            
        Returns:
            dict: Detection result
        """
        if self.model is None:
            raise ValueError("No model loaded for detection")
        
        try:
            # Ensure features are in the right shape
            if len(features.shape) == 1:
                features = features.reshape(1, -1)
            
            # Make prediction
            if self.model_type == 'neural_network':
                prediction_proba = self.model.predict(features, verbose=0)[0]
                if len(prediction_proba) > 1:
                    # Multi-class
                    predicted_class = np.argmax(prediction_proba)
                    confidence = np.max(prediction_proba)
                else:
                    # Binary
                    confidence = prediction_proba[0]
                    predicted_class = 1 if confidence > self.threshold else 0
            else:
                # Scikit-learn model
                prediction_proba = self.model.predict_proba(features)[0]
                predicted_class = self.model.predict(features)[0]
                confidence = np.max(prediction_proba)
            
            result = {
                'is_intrusion': predicted_class != 0,  # Assuming 0 is normal traffic
                'predicted_class': int(predicted_class),
                'confidence': float(confidence),
                'all_probabilities': prediction_proba.tolist() if hasattr(prediction_proba, 'tolist') else [float(prediction_proba)]
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error in intrusion detection: {str(e)}")
            return {
                'is_intrusion': False,
                'predicted_class': 0,
                'confidence': 0.0,
                'error': str(e)
            }
    
    def start_monitoring(self, interface=None, filter_str=None):
        """
        Start real-time network monitoring
        
        Args:
            interface (str): Network interface to monitor
            filter_str (str): BPF filter string
        """
        if self.is_monitoring:
            self.logger.warning("Monitoring already started")
            return
        
        self.is_monitoring = True
        self.stats['start_time'] = datetime.now()
        
        # Start packet processing thread
        process_thread = threading.Thread(target=self.process_packets)
        process_thread.daemon = True
        process_thread.start()
        
        self.logger.info(f"Starting network monitoring on interface: {interface}")
        
        try:
            # Start packet capture
            sniff(
                iface=interface,
                prn=self.packet_handler,
                filter=filter_str,
                stop_filter=lambda x: not self.is_monitoring
            )
        except Exception as e:
            self.logger.error(f"Error during packet capture: {str(e)}")
            self.stop_monitoring()
    
    def stop_monitoring(self):
        """
        Stop network monitoring
        """
        self.is_monitoring = False
        self.logger.info("Network monitoring stopped")
    
    def get_detections(self, count=None):
        """
        Get recent detections
        
        Args:
            count (int): Number of detections to retrieve
            
        Returns:
            list: Recent detections
        """
        detections = []
        retrieved = 0
        
        while not self.detection_queue.empty() and (count is None or retrieved < count):
            try:
                detection = self.detection_queue.get_nowait()
                detections.append(detection)
                retrieved += 1
            except queue.Empty:
                break
        
        return detections
    
    def get_statistics(self):
        """
        Get monitoring statistics
        
        Returns:
            dict: Monitoring statistics
        """
        current_time = datetime.now()
        if self.stats['start_time']:
            runtime = (current_time - self.stats['start_time']).total_seconds()
            packets_per_second = self.stats['total_packets'] / runtime if runtime > 0 else 0
        else:
            runtime = 0
            packets_per_second = 0
        
        stats = self.stats.copy()
        stats.update({
            'runtime_seconds': runtime,
            'packets_per_second': packets_per_second,
            'detection_rate': self.stats['detected_intrusions'] / max(1, self.stats['processed_packets']),
            'queue_size': self.packet_queue.qsize(),
            'detection_queue_size': self.detection_queue.qsize()
        })
        
        return stats
    
    def simulate_network_traffic(self, duration=60, packets_per_second=10):
        """
        Simulate network traffic for testing purposes
        
        Args:
            duration (int): Simulation duration in seconds
            packets_per_second (int): Rate of packet generation
        """
        self.logger.info(f"Starting traffic simulation for {duration} seconds")
        
        start_time = time.time()
        packet_count = 0
        
        while time.time() - start_time < duration and self.is_monitoring:
            # Generate synthetic packet features
            synthetic_packet = {
                'timestamp': time.time(),
                'packet_size': np.random.randint(64, 1500),
                'protocol': np.random.choice([1, 6, 17]),  # ICMP, TCP, UDP
                'src_port': np.random.randint(1024, 65535),
                'dst_port': np.random.randint(1, 1024),
                'flags': np.random.randint(0, 255),
                'ttl': np.random.randint(30, 255),
                'header_length': 20,
                'window_size': np.random.randint(1024, 8192)
            }
            
            # Add to queue
            if not self.packet_queue.full():
                self.packet_queue.put(synthetic_packet)
                packet_count += 1
                self.stats['total_packets'] += 1
            
            # Control packet rate
            time.sleep(1.0 / packets_per_second)
        
        self.logger.info(f"Traffic simulation completed. Generated {packet_count} packets")
    
    def save_detections_to_file(self, filepath, format='json'):
        """
        Save detections to file
        
        Args:
            filepath (str): Output file path
            format (str): Output format ('json' or 'csv')
        """
        detections = self.get_detections()
        
        if format == 'json':
            # Convert datetime objects to strings for JSON serialization
            for detection in detections:
                detection['timestamp'] = detection['timestamp'].isoformat()
            
            with open(filepath, 'w') as f:
                json.dump(detections, f, indent=2)
        
        elif format == 'csv':
            if detections:
                df_data = []
                for detection in detections:
                    row = {
                        'timestamp': detection['timestamp'],
                        'is_intrusion': detection['prediction']['is_intrusion'],
                        'predicted_class': detection['prediction']['predicted_class'],
                        'confidence': detection['prediction']['confidence'],
                        'packet_size': detection['packet_info']['packet_size'],
                        'protocol': detection['packet_info']['protocol']
                    }
                    df_data.append(row)
                
                df = pd.DataFrame(df_data)
                df.to_csv(filepath, index=False)
        
        self.logger.info(f"Saved {len(detections)} detections to {filepath}")

if __name__ == "__main__":
    # Example usage
    detector = RealTimeDetector()
    
    # Create a simple mock model for testing
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    
    # Generate sample data and train a simple model
    X, y = make_classification(n_samples=1000, n_features=14, n_classes=2, random_state=42)
    mock_model = RandomForestClassifier(n_estimators=10, random_state=42)
    mock_model.fit(X, y)
    
    # Save and load the mock model
    import joblib
    joblib.dump(mock_model, 'mock_model.pkl')
    detector.load_model('mock_model.pkl')
    
    print("Starting real-time detection simulation...")
    
    # Start monitoring in a separate thread
    monitor_thread = threading.Thread(
        target=detector.start_monitoring, 
        args=(None, None)
    )
    monitor_thread.daemon = True
    monitor_thread.start()
    
    # Simulate traffic
    detector.simulate_network_traffic(duration=30, packets_per_second=5)
    
    # Stop monitoring
    detector.stop_monitoring()
    
    # Get results
    stats = detector.get_statistics()
    detections = detector.get_detections()
    
    print(f"\nMonitoring Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    print(f"\nDetections: {len(detections)}")
    for i, detection in enumerate(detections[:5]):  # Show first 5
        print(f"  Detection {i+1}: {detection['prediction']}")
    
    # Clean up
    import os
    if os.path.exists('mock_model.pkl'):
        os.remove('mock_model.pkl')
