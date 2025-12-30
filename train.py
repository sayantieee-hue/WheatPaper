"""
Main Training Script
Example usage of the FULL ST-GNN model for wheat disease prediction
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
import json
import argparse
from sklearn.model_selection import train_test_split

from model import FULL_ST_GNN, create_model
from data_preprocessing import (FeatureEngineering, SpatialGraphConstructor,
                                 create_temporal_sequences)
from training import Trainer, Evaluator, WheatDiseaseDataset, plot_training_history


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train FULL ST-GNN for wheat disease prediction')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='./data', 
                       help='Directory containing input data')
    parser.add_argument('--output_dir', type=str, default='./output',
                       help='Directory for saving outputs')
    
    # Model parameters
    parser.add_argument('--input_dim', type=int, default=25,
                       help='Input feature dimension')
    parser.add_argument('--spatial_hidden_dims', type=int, nargs='+', default=[64, 128],
                       help='Hidden dimensions for spatial encoder')
    parser.add_argument('--temporal_hidden_dim', type=int, default=64,
                       help='Hidden dimension for temporal encoder')
    parser.add_argument('--num_classes', type=int, default=4,
                       help='Number of disease classes')
    parser.add_argument('--seq_length', type=int, default=21,
                       help='Length of temporal sequence (days)')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=200,
                       help='Maximum number of epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='L2 regularization weight')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                       help='Gamma parameter for focal loss')
    parser.add_argument('--early_stop_patience', type=int, default=20,
                       help='Early stopping patience')
    
    # Class weights for imbalanced data
    parser.add_argument('--class_weights', type=float, nargs='+', 
                       default=[1.0, 3.2, 5.1, 8.7],
                       help='Class weights for focal loss')
    
    # Graph construction
    parser.add_argument('--sigma', type=float, default=500,
                       help='Distance threshold for edge weights (meters)')
    
    # Other
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (cuda/cpu/auto)')
    
    return parser.parse_args()


def set_seed(seed):
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def load_sample_data(num_plots=248, num_days=100):
    """
    Generate synthetic sample data for demonstration
    In practice, load your actual data here
    
    Returns:
        features: [num_days, num_plots, num_features]
        labels: [num_days, num_plots]
        coordinates: [num_plots, 2]
    """
    print("Generating synthetic sample data...")
    print("Replace this with your actual data loading function")
    
    # Synthetic features
    features = np.random.randn(num_days, num_plots, 25)
    
    # Synthetic labels (disease classes)
    # Class distribution: Healthy (68.2%), Leaf Rust (18.1%), Termites (9.7%), Karnal Bunt (3.7%)
    class_probs = [0.682, 0.181, 0.097, 0.037]
    labels = np.random.choice(4, size=(num_days, num_plots), p=class_probs)
    
    # Synthetic plot coordinates (in a grid)
    grid_size = int(np.ceil(np.sqrt(num_plots)))
    x_coords = np.tile(np.arange(grid_size), grid_size)[:num_plots] * 100
    y_coords = np.repeat(np.arange(grid_size), grid_size)[:num_plots] * 100
    coordinates = np.column_stack([x_coords, y_coords])
    
    return features, labels, coordinates


def prepare_data(features, labels, coordinates, seq_length, sigma):
    """
    Prepare data for training
    Args:
        features: [num_days, num_plots, num_features]
        labels: [num_days, num_plots]
        coordinates: [num_plots, 2]
        seq_length: Temporal sequence length
        sigma: Distance threshold for graph construction
    Returns:
        train_loader, val_loader, test_loader
    """
    print("\nPreparing data...")
    
    # Construct spatial graph
    spatial = SpatialGraphConstructor()
    edge_weights = spatial.compute_edge_weights(coordinates, sigma=sigma)
    edge_index, edge_attr = spatial.construct_adjacency_from_weights(edge_weights, threshold=0.01)
    
    print(f"Graph: {len(coordinates)} nodes, {edge_index.shape[1]} edges")
    
    # Create temporal sequences
    sequences, sequence_labels = create_temporal_sequences(features, labels, seq_length)
    print(f"Created {len(sequences)} temporal sequences")
    
    # Split data temporally (as described in paper)
    # 60% train, 20% validation, 20% test
    num_samples = len(sequences)
    train_end = int(0.6 * num_samples)
    val_end = int(0.8 * num_samples)
    
    train_sequences = sequences[:train_end]
    train_labels = sequence_labels[:train_end]
    
    val_sequences = sequences[train_end:val_end]
    val_labels = sequence_labels[train_end:val_end]
    
    test_sequences = sequences[val_end:]
    test_labels = sequence_labels[val_end:]
    
    print(f"Split: Train={len(train_sequences)}, Val={len(val_sequences)}, Test={len(test_sequences)}")
    
    # Create datasets
    train_dataset = WheatDiseaseDataset(train_sequences, train_labels, edge_index, edge_attr)
    val_dataset = WheatDiseaseDataset(val_sequences, val_labels, edge_index, edge_attr)
    test_dataset = WheatDiseaseDataset(test_sequences, test_labels, edge_index, edge_attr)
    
    return train_dataset, val_dataset, test_dataset


def main():
    """Main training pipeline"""
    args = parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    config = vars(args)
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print("="*70)
    print("FULL ST-GNN Training for Wheat Disease Prediction")
    print("="*70)
    print(f"\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()
    
    # Load data
    features, labels, coordinates = load_sample_data()
    
    # Prepare datasets
    train_dataset, val_dataset, test_dataset = prepare_data(
        features, labels, coordinates, args.seq_length, args.sigma
    )
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    
    # Create model
    model_config = {
        'input_dim': args.input_dim,
        'spatial_hidden_dims': args.spatial_hidden_dims,
        'temporal_hidden_dim': args.temporal_hidden_dim,
        'num_classes': args.num_classes,
        'seq_length': args.seq_length
    }
    model = create_model(model_config)
    
    print(f"\nModel created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create trainer
    training_config = {
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'focal_gamma': args.focal_gamma,
        'class_weights': args.class_weights,
        'early_stop_patience': args.early_stop_patience
    }
    
    trainer = Trainer(model, train_loader, val_loader, training_config)
    
    # Train model
    print("\n" + "="*70)
    print("Starting Training")
    print("="*70 + "\n")
    
    history = trainer.train(args.num_epochs)
    
    # Plot training history
    plot_training_history(history, str(output_dir / 'training_history.png'))
    
    # Save final model
    trainer.save_checkpoint(str(output_dir / 'final_model.pt'))
    
    # Load best model for evaluation
    print("\n" + "="*70)
    print("Evaluating Best Model on Test Set")
    print("="*70 + "\n")
    
    trainer.load_checkpoint(str(output_dir / 'best_model.pt'))
    
    # Evaluate on test set
    device = 'cuda' if torch.cuda.is_available() and args.device != 'cpu' else 'cpu'
    evaluator = Evaluator(model, test_loader, device)
    
    test_metrics = evaluator.evaluate()
    
    # Print results
    print("\nTest Set Results:")
    print("-" * 50)
    for key, value in test_metrics['overall'].items():
        print(f"  {key}: {value:.4f}")
    
    print("\nPer-Class Results:")
    print("-" * 50)
    for class_metrics in test_metrics['per_class']:
        print(f"\n  {class_metrics['class']}:")
        print(f"    Precision: {class_metrics['precision']:.4f}")
        print(f"    Recall: {class_metrics['recall']:.4f}")
        print(f"    F1-Score: {class_metrics['f1_score']:.4f}")
        print(f"    Support: {class_metrics['support']}")
        print(f"    AUC-ROC: {class_metrics['auc_roc']:.4f}")
    
    # Save metrics
    with open(output_dir / 'test_metrics.json', 'w') as f:
        json.dump(test_metrics, f, indent=2)
    
    print(f"\n✓ Training completed! Results saved to {output_dir}")
    print("\nFiles generated:")
    print(f"  - config.json: Configuration used")
    print(f"  - best_model.pt: Best model checkpoint")
    print(f"  - final_model.pt: Final model checkpoint")
    print(f"  - training_history.png: Training curves")
    print(f"  - confusion_matrix.png: Confusion matrix")
    print(f"  - per_class_metrics.png: Per-class performance")
    print(f"  - test_metrics.json: Detailed test metrics")


if __name__ == "__main__":
    main()
