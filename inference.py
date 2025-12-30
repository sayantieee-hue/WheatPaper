"""
Inference Script for FULL ST-GNN
Make predictions on new data and generate forecasts
"""

import torch
import numpy as np
import pandas as pd
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

from model import FULL_ST_GNN
from data_preprocessing import SpatialGraphConstructor


class DiseasePredictor:
    """
    Predictor class for making disease forecasts
    """
    def __init__(self, model_path, config_path, device='auto'):
        """
        Args:
            model_path: Path to trained model checkpoint
            config_path: Path to model configuration file
            device: Device to use for inference
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        # Setup device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Load model
        self.model = FULL_ST_GNN(
            input_dim=self.config.get('input_dim', 25),
            spatial_hidden_dims=self.config.get('spatial_hidden_dims', [64, 128]),
            temporal_hidden_dim=self.config.get('temporal_hidden_dim', 64),
            num_classes=self.config.get('num_classes', 4),
            seq_length=self.config.get('seq_length', 21)
        )
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        self.class_names = ['Healthy', 'Leaf Rust', 'Termites', 'Karnal Bunt']
        
        print(f"Model loaded successfully on {self.device}")
    
    def predict(self, sequences, edge_index, edge_weights):
        """
        Make predictions for input sequences
        Args:
            sequences: [batch_size, seq_len, num_nodes, num_features]
            edge_index: Graph connectivity
            edge_weights: Edge weights
        Returns:
            Predictions dictionary
        """
        with torch.no_grad():
            sequences = torch.FloatTensor(sequences).to(self.device)
            edge_index = torch.LongTensor(edge_index).to(self.device)
            edge_weights = torch.FloatTensor(edge_weights).to(self.device)
            
            outputs = self.model(sequences, edge_index, edge_weights)
            
            # Get predictions
            class_probs = outputs['class_probs'].cpu().numpy()
            class_preds = np.argmax(class_probs, axis=-1)
            severity = outputs['severity'].cpu().numpy()
            outbreak_prob = outputs['outbreak_prob'].cpu().numpy()
            
            predictions = {
                'class_predictions': class_preds,
                'class_probabilities': class_probs,
                'severity_scores': severity,
                'outbreak_probabilities': outbreak_prob
            }
            
            return predictions
    
    def forecast_multi_step(self, initial_sequence, edge_index, edge_weights, forecast_days=14):
        """
        Generate multi-step forecast
        Args:
            initial_sequence: Initial temporal sequence [1, seq_len, num_nodes, num_features]
            edge_index: Graph connectivity
            edge_weights: Edge weights
            forecast_days: Number of days to forecast ahead
        Returns:
            List of predictions for each forecast day
        """
        forecasts = []
        current_sequence = initial_sequence.copy()
        
        with torch.no_grad():
            for day in range(forecast_days):
                # Predict next day
                predictions = self.predict(current_sequence, edge_index, edge_weights)
                forecasts.append(predictions)
                
                # Update sequence (simplified - use predicted probabilities as features)
                # In practice, you would need to properly update environmental features
                new_features = predictions['class_probabilities']
                new_features = np.expand_dims(new_features, axis=1)  # Add time dimension
                
                # Roll sequence and append new prediction
                current_sequence = np.concatenate([
                    current_sequence[:, 1:, :, :],
                    new_features
                ], axis=1)
        
        return forecasts
    
    def generate_risk_map(self, predictions, plot_coordinates, save_path=None):
        """
        Generate spatial risk map
        Args:
            predictions: Prediction dictionary from predict()
            plot_coordinates: [num_plots, 2] array of plot coordinates
            save_path: Optional path to save figure
        """
        class_preds = predictions['class_predictions'].flatten()
        severity = predictions['severity_scores'].flatten()
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Disease class map
        scatter1 = axes[0].scatter(
            plot_coordinates[:, 0],
            plot_coordinates[:, 1],
            c=class_preds,
            s=100,
            cmap='RdYlGn_r',
            alpha=0.7,
            edgecolors='black',
            linewidth=0.5
        )
        axes[0].set_title('Disease Classification Map', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('X Coordinate (m)')
        axes[0].set_ylabel('Y Coordinate (m)')
        cbar1 = plt.colorbar(scatter1, ax=axes[0], ticks=[0, 1, 2, 3])
        cbar1.set_ticklabels(self.class_names)
        
        # Severity map
        scatter2 = axes[1].scatter(
            plot_coordinates[:, 0],
            plot_coordinates[:, 1],
            c=severity,
            s=100,
            cmap='Reds',
            alpha=0.7,
            edgecolors='black',
            linewidth=0.5,
            vmin=0,
            vmax=1
        )
        axes[1].set_title('Disease Severity Map', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('X Coordinate (m)')
        axes[1].set_ylabel('Y Coordinate (m)')
        cbar2 = plt.colorbar(scatter2, ax=axes[1])
        cbar2.set_label('Severity Score')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Risk map saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def generate_forecast_report(self, forecasts, plot_idx=0, start_date=None, save_path=None):
        """
        Generate forecast report for a specific plot
        Args:
            forecasts: List of prediction dictionaries from forecast_multi_step()
            plot_idx: Index of plot to visualize
            start_date: Starting date for forecast (datetime object)
            save_path: Optional path to save figure
        """
        if start_date is None:
            start_date = datetime.now()
        
        forecast_days = len(forecasts)
        dates = [start_date + timedelta(days=i) for i in range(forecast_days)]
        
        # Extract data for specific plot
        class_probs_over_time = np.array([f['class_probabilities'][0, plot_idx, :] 
                                          for f in forecasts])
        severity_over_time = np.array([f['severity_scores'][0, plot_idx, 0] 
                                       for f in forecasts])
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Disease probability over time
        for i, class_name in enumerate(self.class_names):
            axes[0].plot(dates, class_probs_over_time[:, i], 
                        marker='o', label=class_name, linewidth=2)
        
        axes[0].set_title(f'Disease Probability Forecast - Plot {plot_idx}', 
                         fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Date')
        axes[0].set_ylabel('Probability')
        axes[0].legend(loc='best')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim([0, 1])
        
        # Severity over time
        axes[1].plot(dates, severity_over_time, marker='s', 
                    color='red', linewidth=2, label='Severity Score')
        axes[1].fill_between(dates, 0, severity_over_time, alpha=0.3, color='red')
        
        # Add risk threshold
        axes[1].axhline(y=0.5, color='orange', linestyle='--', 
                       linewidth=2, label='High Risk Threshold')
        
        axes[1].set_title(f'Disease Severity Forecast - Plot {plot_idx}', 
                         fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Date')
        axes[1].set_ylabel('Severity Score')
        axes[1].legend(loc='best')
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim([0, 1])
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Forecast report saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def generate_alert_summary(self, predictions, threshold=0.7):
        """
        Generate alert summary for high-risk plots
        Args:
            predictions: Prediction dictionary
            threshold: Risk threshold for alerts
        Returns:
            DataFrame with alert information
        """
        class_preds = predictions['class_predictions'].flatten()
        class_probs = predictions['class_probabilities'].reshape(-1, 4)
        severity = predictions['severity_scores'].flatten()
        
        alerts = []
        
        for plot_idx in range(len(class_preds)):
            pred_class = class_preds[plot_idx]
            
            # Check if diseased and above threshold
            if pred_class > 0:  # Not healthy
                confidence = class_probs[plot_idx, pred_class]
                sev = severity[plot_idx]
                
                if confidence >= threshold or sev >= threshold:
                    alerts.append({
                        'plot_id': plot_idx,
                        'disease': self.class_names[pred_class],
                        'confidence': confidence,
                        'severity': sev,
                        'risk_level': 'High' if sev >= 0.7 else 'Medium'
                    })
        
        if alerts:
            alert_df = pd.DataFrame(alerts)
            alert_df = alert_df.sort_values('severity', ascending=False)
            return alert_df
        else:
            return pd.DataFrame()  # Empty dataframe
    
    def export_predictions_csv(self, predictions, plot_ids, save_path):
        """
        Export predictions to CSV file
        Args:
            predictions: Prediction dictionary
            plot_ids: List of plot identifiers
            save_path: Path to save CSV
        """
        class_preds = predictions['class_predictions'].flatten()
        class_probs = predictions['class_probabilities'].reshape(-1, 4)
        severity = predictions['severity_scores'].flatten()
        
        results = []
        for i, plot_id in enumerate(plot_ids):
            row = {
                'plot_id': plot_id,
                'predicted_disease': self.class_names[class_preds[i]],
                'severity_score': severity[i]
            }
            # Add probability for each class
            for j, class_name in enumerate(self.class_names):
                row[f'prob_{class_name.lower().replace(" ", "_")}'] = class_probs[i, j]
            
            results.append(row)
        
        df = pd.DataFrame(results)
        df.to_csv(save_path, index=False)
        print(f"Predictions exported to {save_path}")


def main():
    """Example usage of the predictor"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Make predictions using trained FULL ST-GNN model')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--config_path', type=str, required=True,
                       help='Path to config file')
    parser.add_argument('--output_dir', type=str, default='./predictions',
                       help='Output directory')
    parser.add_argument('--forecast_days', type=int, default=14,
                       help='Number of days to forecast')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*70)
    print("FULL ST-GNN Disease Prediction System")
    print("="*70)
    
    # Initialize predictor
    predictor = DiseasePredictor(args.model_path, args.config_path)
    
    # Generate synthetic test data (replace with real data)
    print("\nGenerating sample prediction data...")
    num_plots = 248
    seq_length = 21
    num_features = 25
    
    # Sample input sequence
    test_sequence = np.random.randn(1, seq_length, num_plots, num_features)
    
    # Sample coordinates
    grid_size = int(np.ceil(np.sqrt(num_plots)))
    x_coords = np.tile(np.arange(grid_size), grid_size)[:num_plots] * 100
    y_coords = np.repeat(np.arange(grid_size), grid_size)[:num_plots] * 100
    coordinates = np.column_stack([x_coords, y_coords])
    
    # Build graph
    spatial = SpatialGraphConstructor()
    edge_weights = spatial.compute_edge_weights(coordinates, sigma=500)
    edge_index, edge_attr = spatial.construct_adjacency_from_weights(edge_weights, threshold=0.01)
    
    # Make prediction
    print("\nMaking predictions...")
    predictions = predictor.predict(test_sequence, edge_index, edge_attr)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    predictor.generate_risk_map(predictions, coordinates, 
                               save_path=str(output_dir / 'risk_map.png'))
    
    # Generate forecast
    print(f"\nGenerating {args.forecast_days}-day forecast...")
    forecasts = predictor.forecast_multi_step(test_sequence, edge_index, edge_attr, 
                                             forecast_days=args.forecast_days)
    
    predictor.generate_forecast_report(forecasts, plot_idx=0,
                                      save_path=str(output_dir / 'forecast_report.png'))
    
    # Generate alerts
    print("\nGenerating alert summary...")
    alerts = predictor.generate_alert_summary(predictions, threshold=0.7)
    
    if not alerts.empty:
        print(f"\n⚠ {len(alerts)} high-risk plots detected!")
        print(alerts.to_string(index=False))
        alerts.to_csv(output_dir / 'alerts.csv', index=False)
    else:
        print("\n✓ No high-risk plots detected")
    
    # Export predictions
    plot_ids = [f"Plot_{i:03d}" for i in range(num_plots)]
    predictor.export_predictions_csv(predictions, plot_ids,
                                    save_path=str(output_dir / 'predictions.csv'))
    
    print(f"\n✓ Prediction completed! Results saved to {output_dir}")


if __name__ == "__main__":
    main()
