"""
Complete End-to-End Pipeline for Wheat Disease Prediction
This script demonstrates the full workflow from data loading to prediction
"""

import numpy as np
import pandas as pd
import torch
from pathlib import Path
import json

# Import our modules
from model import create_model, FocalLoss
from data_preprocessing import (
    DiseaseFavorabilityIndex,
    SpatialGraphConstructor,
    FeatureEngineering,
    create_temporal_sequences
)
from training import Trainer, Evaluator, WheatDiseaseDataset, plot_training_history
from inference import DiseasePredictor


def generate_sample_data():
    """
    Generate sample data for demonstration
    Replace this with your actual data loading function
    """
    print("Generating sample data...")
    
    # Time parameters
    num_days = 150
    num_plots = 248
    
    # Spatial coordinates
    grid_size = int(np.ceil(np.sqrt(num_plots)))
    x_coords = np.tile(np.arange(grid_size), grid_size)[:num_plots] * 100
    y_coords = np.repeat(np.arange(grid_size), grid_size)[:num_plots] * 100
    coordinates = np.column_stack([x_coords, y_coords])
    
    # Generate synthetic weather data
    dates = pd.date_range('2023-01-01', periods=num_days, freq='D')
    weather_data = []
    
    for day in range(num_days):
        # Simulate seasonal variation
        season_factor = np.sin(2 * np.pi * day / 365)
        
        for plot in range(num_plots):
            weather_data.append({
                'date': dates[day],
                'plot_id': plot,
                'temperature': 20 + 10 * season_factor + np.random.randn() * 2,
                'humidity': 70 + 15 * season_factor + np.random.randn() * 5,
                'leaf_wetness': max(0, 6 + 4 * season_factor + np.random.randn() * 2),
                'rainfall': max(0, np.random.exponential(2) if np.random.rand() > 0.7 else 0)
            })
    
    weather_df = pd.DataFrame(weather_data)
    
    # Generate synthetic soil data
    soil_data = []
    for plot in range(num_plots):
        soil_data.append({
            'plot_id': plot,
            'pH': 6.5 + np.random.randn() * 0.5,
            'organic_carbon': 1.2 + np.random.randn() * 0.3,
            'nitrogen': 200 + np.random.randn() * 30,
            'phosphorus': 25 + np.random.randn() * 5,
            'potassium': 150 + np.random.randn() * 20,
            'soil_moisture': 15 + np.random.randn() * 3
        })
    
    soil_df = pd.DataFrame(soil_data)
    
    # Generate phenological data
    pheno_data = []
    for day in range(num_days):
        for plot in range(num_plots):
            pheno_data.append({
                'date': dates[day],
                'plot_id': plot,
                'growth_stage': min(day / 150, 1.0),
                'accumulated_gdd': day * 15
            })
    
    pheno_df = pd.DataFrame(pheno_data)
    
    # Generate disease labels using DFI
    dfi = DiseaseFavorabilityIndex()
    labels_data = []
    
    for idx, row in weather_df.iterrows():
        plot = row['plot_id']
        
        # Calculate DFIs
        lr_dfi = dfi.leaf_rust_dfi(row['temperature'], row['humidity'], row['leaf_wetness'])
        
        soil_row = soil_df[soil_df['plot_id'] == plot].iloc[0]
        termite_dfi = dfi.termite_dfi(soil_row['soil_moisture'], row['temperature'], 
                                      soil_row['organic_carbon'])
        
        pheno_row = pheno_df[(pheno_df['date'] == row['date']) & 
                             (pheno_df['plot_id'] == plot)].iloc[0]
        kb_dfi = dfi.karnal_bunt_dfi(row['temperature'], row['humidity'], 
                                     pheno_row['growth_stage'])
        
        # Determine disease based on DFI thresholds with some randomness
        if np.random.rand() < lr_dfi * 0.3:
            disease = 1  # Leaf Rust
        elif np.random.rand() < termite_dfi * 0.15:
            disease = 2  # Termites
        elif np.random.rand() < kb_dfi * 0.05:
            disease = 3  # Karnal Bunt
        else:
            disease = 0  # Healthy
        
        labels_data.append({
            'date': row['date'],
            'plot_id': plot,
            'disease': disease
        })
    
    labels_df = pd.DataFrame(labels_data)
    
    print(f"Generated {len(weather_df)} weather records")
    print(f"Generated {len(soil_df)} soil records")
    print(f"Generated {len(labels_df)} disease labels")
    
    return weather_df, soil_df, pheno_df, labels_df, coordinates


def prepare_features(weather_df, soil_df, pheno_df, labels_df, num_plots, num_days):
    """
    Prepare feature matrix from raw data
    """
    print("\nPreparing features...")
    
    feature_engineering = FeatureEngineering()
    
    # Create feature matrix
    features = np.zeros((num_days, num_plots, 25))
    labels = np.zeros((num_days, num_plots), dtype=int)
    
    dates = sorted(weather_df['date'].unique())
    
    for day_idx, date in enumerate(dates):
        day_weather = weather_df[weather_df['date'] == date]
        day_pheno = pheno_df[pheno_df['date'] == date]
        day_labels = labels_df[labels_df['date'] == date]
        
        for plot_idx in range(num_plots):
            plot_weather = day_weather[day_weather['plot_id'] == plot_idx].iloc[0]
            plot_soil = soil_df[soil_df['plot_id'] == plot_idx].iloc[0]
            plot_pheno = day_pheno[day_pheno['plot_id'] == plot_idx].iloc[0]
            plot_label = day_labels[day_labels['plot_id'] == plot_idx].iloc[0]
            
            # Create feature vector
            feature_vec = [
                plot_weather['temperature'],
                plot_weather['humidity'],
                plot_weather['leaf_wetness'],
                plot_weather['rainfall'],
                plot_soil['pH'],
                plot_soil['organic_carbon'],
                plot_soil['nitrogen'],
                plot_soil['phosphorus'],
                plot_soil['potassium'],
                plot_soil['soil_moisture'],
                plot_pheno['growth_stage'],
                plot_pheno['accumulated_gdd'] / 2000,  # Normalize
            ]
            
            # Add DFI features
            dfi = DiseaseFavorabilityIndex()
            feature_vec.extend([
                dfi.leaf_rust_dfi(plot_weather['temperature'], plot_weather['humidity'], 
                                 plot_weather['leaf_wetness']),
                dfi.termite_dfi(plot_soil['soil_moisture'], plot_weather['temperature'],
                               plot_soil['organic_carbon']),
                dfi.karnal_bunt_dfi(plot_weather['temperature'], plot_weather['humidity'],
                                   plot_pheno['growth_stage'])
            ])
            
            # Pad to 25 features
            while len(feature_vec) < 25:
                feature_vec.append(0.0)
            
            features[day_idx, plot_idx, :] = feature_vec[:25]
            labels[day_idx, plot_idx] = plot_label['disease']
    
    print(f"Feature matrix shape: {features.shape}")
    print(f"Labels shape: {labels.shape}")
    
    return features, labels


def main():
    """
    Main pipeline execution
    """
    print("="*70)
    print("Wheat Disease Prediction - Complete Pipeline")
    print("="*70)
    
    # Set random seed
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Step 1: Generate/Load Data
    print("\n[Step 1] Loading Data")
    print("-" * 70)
    weather_df, soil_df, pheno_df, labels_df, coordinates = generate_sample_data()
    
    # Check class distribution
    class_counts = labels_df['disease'].value_counts().sort_index()
    print("\nDisease Distribution:")
    class_names = ['Healthy', 'Leaf Rust', 'Termites', 'Karnal Bunt']
    for disease_id, count in class_counts.items():
        print(f"  {class_names[disease_id]}: {count} ({count/len(labels_df)*100:.1f}%)")
    
    # Step 2: Prepare Features
    print("\n[Step 2] Feature Engineering")
    print("-" * 70)
    num_days = len(weather_df['date'].unique())
    num_plots = len(coordinates)
    
    features, labels = prepare_features(weather_df, soil_df, pheno_df, labels_df, 
                                       num_plots, num_days)
    
    # Step 3: Construct Spatial Graph
    print("\n[Step 3] Constructing Spatial Graph")
    print("-" * 70)
    spatial = SpatialGraphConstructor()
    edge_weights = spatial.compute_edge_weights(coordinates, sigma=500)
    edge_index, edge_attr = spatial.construct_adjacency_from_weights(edge_weights, threshold=0.01)
    print(f"Graph: {num_plots} nodes, {edge_index.shape[1]} edges")
    
    # Step 4: Create Temporal Sequences
    print("\n[Step 4] Creating Temporal Sequences")
    print("-" * 70)
    seq_length = 21
    sequences, sequence_labels = create_temporal_sequences(features, labels, seq_length)
    print(f"Created {len(sequences)} sequences of length {seq_length}")
    
    # Step 5: Split Data
    print("\n[Step 5] Splitting Data")
    print("-" * 70)
    train_size = int(0.6 * len(sequences))
    val_size = int(0.2 * len(sequences))
    
    train_sequences = sequences[:train_size]
    train_labels = sequence_labels[:train_size]
    
    val_sequences = sequences[train_size:train_size+val_size]
    val_labels = sequence_labels[train_size:train_size+val_size]
    
    test_sequences = sequences[train_size+val_size:]
    test_labels = sequence_labels[train_size+val_size:]
    
    print(f"Train: {len(train_sequences)} sequences")
    print(f"Val: {len(val_sequences)} sequences")
    print(f"Test: {len(test_sequences)} sequences")
    
    # Step 6: Create Datasets and Loaders
    print("\n[Step 6] Creating Data Loaders")
    print("-" * 70)
    train_dataset = WheatDiseaseDataset(train_sequences, train_labels, edge_index, edge_attr)
    val_dataset = WheatDiseaseDataset(val_sequences, val_labels, edge_index, edge_attr)
    test_dataset = WheatDiseaseDataset(test_sequences, test_labels, edge_index, edge_attr)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=16, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Step 7: Create Model
    print("\n[Step 7] Creating Model")
    print("-" * 70)
    model_config = {
        'input_dim': 25,
        'spatial_hidden_dims': [64, 128],
        'temporal_hidden_dim': 64,
        'num_classes': 4,
        'seq_length': seq_length
    }
    model = create_model(model_config)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Step 8: Train Model
    print("\n[Step 8] Training Model")
    print("-" * 70)
    training_config = {
        'learning_rate': 0.001,
        'weight_decay': 1e-5,
        'focal_gamma': 2.0,
        'class_weights': [1.0, 3.2, 5.1, 8.7],
        'early_stop_patience': 10
    }
    
    trainer = Trainer(model, train_loader, val_loader, training_config)
    history = trainer.train(num_epochs=20)  # Quick demo with 20 epochs
    
    # Save model
    output_dir = Path('./output')
    output_dir.mkdir(exist_ok=True)
    trainer.save_checkpoint(str(output_dir / 'model_checkpoint.pt'))
    
    with open(output_dir / 'config.json', 'w') as f:
        json.dump({**model_config, **training_config}, f, indent=2)
    
    # Plot training history
    plot_training_history(history, str(output_dir / 'training_history.png'))
    
    # Step 9: Evaluate Model
    print("\n[Step 9] Evaluating Model")
    print("-" * 70)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    evaluator = Evaluator(model, test_loader, device)
    test_metrics = evaluator.evaluate()
    
    print("\nTest Results:")
    print("-" * 70)
    for key, value in test_metrics['overall'].items():
        print(f"  {key:25s}: {value:.4f}")
    
    print("\nPer-Class Results:")
    for class_metrics in test_metrics['per_class']:
        print(f"\n  {class_metrics['class']}:")
        print(f"    Precision: {class_metrics['precision']:.4f}")
        print(f"    Recall:    {class_metrics['recall']:.4f}")
        print(f"    F1-Score:  {class_metrics['f1_score']:.4f}")
    
    # Save metrics
    with open(output_dir / 'test_metrics.json', 'w') as f:
        json.dump(test_metrics, f, indent=2)
    
    # Step 10: Make Predictions
    print("\n[Step 10] Making Sample Predictions")
    print("-" * 70)
    
    # Initialize predictor
    predictor = DiseasePredictor(
        str(output_dir / 'model_checkpoint.pt'),
        str(output_dir / 'config.json'),
        device='auto'
    )
    
    # Make prediction on a sample
    sample_sequence = test_sequences[0:1]
    predictions = predictor.predict(sample_sequence, edge_index, edge_attr)
    
    # Generate risk map
    predictor.generate_risk_map(predictions, coordinates, 
                               str(output_dir / 'risk_map.png'))
    
    # Generate 14-day forecast
    forecasts = predictor.forecast_multi_step(sample_sequence, edge_index, edge_attr, 
                                             forecast_days=14)
    predictor.generate_forecast_report(forecasts, plot_idx=0,
                                      save_path=str(output_dir / 'forecast.png'))
    
    # Generate alerts
    alerts = predictor.generate_alert_summary(predictions, threshold=0.7)
    if not alerts.empty:
        print(f"\n⚠ {len(alerts)} high-risk plots detected!")
        print(alerts.head(10).to_string(index=False))
        alerts.to_csv(output_dir / 'alerts.csv', index=False)
    else:
        print("\n✓ No high-risk plots detected")
    
    print("\n" + "="*70)
    print("Pipeline Completed Successfully!")
    print("="*70)
    print(f"\nOutputs saved to: {output_dir.absolute()}")
    print("\nGenerated files:")
    print("  - model_checkpoint.pt: Trained model")
    print("  - config.json: Model configuration")
    print("  - training_history.png: Training curves")
    print("  - confusion_matrix.png: Confusion matrix")
    print("  - per_class_metrics.png: Per-class performance")
    print("  - test_metrics.json: Detailed metrics")
    print("  - risk_map.png: Spatial disease risk map")
    print("  - forecast.png: 14-day forecast visualization")
    print("  - alerts.csv: High-risk plot alerts")


if __name__ == "__main__":
    main()
