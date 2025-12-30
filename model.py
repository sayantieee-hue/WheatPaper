"""
FULL ST-GNN Model for Wheat Disease Prediction
Implements the Spatio-Temporal Graph Neural Network as described in the paper
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import math


class GraphConvolutionLayer(nn.Module):
    """
    Graph Convolutional Layer for spatial dependency modeling
    Implements Equation 2 from the paper
    """
    def __init__(self, in_features, out_features):
        super(GraphConvolutionLayer, self).__init__()
        self.gcn = GCNConv(in_features, out_features)
        self.batch_norm = nn.BatchNorm1d(out_features)
        
    def forward(self, x, edge_index, edge_weight=None):
        """
        Args:
            x: Node features [num_nodes, in_features]
            edge_index: Graph connectivity [2, num_edges]
            edge_weight: Edge weights [num_edges]
        Returns:
            Updated node features [num_nodes, out_features]
        """
        x = self.gcn(x, edge_index, edge_weight)
        x = self.batch_norm(x)
        x = F.relu(x)
        return x


class SpatialEncoder(nn.Module):
    """
    Spatial encoder using stacked GCN layers
    """
    def __init__(self, input_dim, hidden_dims=[64, 128]):
        super(SpatialEncoder, self).__init__()
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(GraphConvolutionLayer(input_dim, hidden_dims[0]))
        
        # Additional layers
        for i in range(len(hidden_dims) - 1):
            self.layers.append(GraphConvolutionLayer(hidden_dims[i], hidden_dims[i+1]))
        
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x, edge_index, edge_weight=None):
        """
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Graph connectivity
            edge_weight: Edge weights
        Returns:
            Encoded spatial features [num_nodes, hidden_dims[-1]]
        """
        for layer in self.layers:
            x = layer(x, edge_index, edge_weight)
            x = self.dropout(x)
        return x


class TemporalEncoder(nn.Module):
    """
    Bidirectional LSTM for temporal dependency modeling
    Implements Equation 3 from the paper
    """
    def __init__(self, input_dim, hidden_dim=64):
        super(TemporalEncoder, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )
        self.hidden_dim = hidden_dim
        
    def forward(self, x):
        """
        Args:
            x: Temporal sequence [batch_size, seq_len, input_dim]
        Returns:
            Final hidden states [batch_size, 2*hidden_dim]
        """
        # x shape: [batch_size, seq_len, input_dim]
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Concatenate forward and backward final hidden states
        # h_n shape: [2*num_layers, batch_size, hidden_dim]
        forward_h = h_n[-2, :, :]  # Last layer forward
        backward_h = h_n[-1, :, :]  # Last layer backward
        
        final_hidden = torch.cat([forward_h, backward_h], dim=1)
        return final_hidden


class SpatioTemporalAttention(nn.Module):
    """
    Attention mechanism for spatio-temporal features
    Implements Equations 9 and 10 from the paper
    """
    def __init__(self, feature_dim):
        super(SpatioTemporalAttention, self).__init__()
        self.attention_weights = nn.Linear(feature_dim, 1)
        
    def forward(self, spatial_features, temporal_features):
        """
        Args:
            spatial_features: [batch_size, spatial_dim]
            temporal_features: [batch_size, temporal_dim]
        Returns:
            Attended features [batch_size, spatial_dim + temporal_dim]
        """
        # Concatenate spatial and temporal features
        combined = torch.cat([spatial_features, temporal_features], dim=1)
        
        # Compute attention scores
        attention_scores = self.attention_weights(combined)
        attention_weights = torch.softmax(attention_scores, dim=0)
        
        # Apply attention
        attended_features = combined * attention_weights
        
        return attended_features


class MultiTaskPredictionHead(nn.Module):
    """
    Multi-task prediction head for disease classification, severity, and outbreak probability
    """
    def __init__(self, input_dim, num_classes=4):
        super(MultiTaskPredictionHead, self).__init__()
        
        # Disease classification head (4 classes)
        self.classification_head = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
        # Disease severity regression head
        self.severity_head = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Output in [0, 1]
        )
        
        # Outbreak probability head (per disease)
        self.outbreak_head = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes - 1),  # Exclude "Healthy" class
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        Args:
            x: Features [batch_size, input_dim]
        Returns:
            Dictionary containing classification, severity, and outbreak predictions
        """
        class_logits = self.classification_head(x)
        severity = self.severity_head(x)
        outbreak_prob = self.outbreak_head(x)
        
        return {
            'class_logits': class_logits,
            'class_probs': F.softmax(class_logits, dim=1),
            'severity': severity,
            'outbreak_prob': outbreak_prob
        }


class FULL_ST_GNN(nn.Module):
    """
    Complete Spatio-Temporal Graph Neural Network for disease prediction
    Integrates spatial encoding (GCN), temporal encoding (LSTM), attention, and multi-task prediction
    """
    def __init__(self, 
                 input_dim=25, 
                 spatial_hidden_dims=[64, 128],
                 temporal_hidden_dim=64,
                 num_classes=4,
                 seq_length=21):
        super(FULL_ST_GNN, self).__init__()
        
        self.input_dim = input_dim
        self.seq_length = seq_length
        self.spatial_output_dim = spatial_hidden_dims[-1]
        self.temporal_output_dim = temporal_hidden_dim * 2  # Bidirectional
        
        # Spatial encoder (GCN layers)
        self.spatial_encoder = SpatialEncoder(input_dim, spatial_hidden_dims)
        
        # Temporal encoder (Bidirectional LSTM)
        self.temporal_encoder = TemporalEncoder(
            self.spatial_output_dim, 
            temporal_hidden_dim
        )
        
        # Spatio-temporal attention
        combined_dim = self.spatial_output_dim + self.temporal_output_dim
        self.attention = SpatioTemporalAttention(combined_dim)
        
        # Multi-task prediction head
        self.prediction_head = MultiTaskPredictionHead(combined_dim, num_classes)
        
    def forward(self, x_seq, edge_index, edge_weight=None, batch_idx=None):
        """
        Args:
            x_seq: Temporal sequence of node features [batch_size, seq_len, num_nodes, input_dim]
            edge_index: Graph connectivity [2, num_edges]
            edge_weight: Edge weights [num_edges]
            batch_idx: Batch assignment for nodes [num_nodes]
        Returns:
            Dictionary with predictions
        """
        batch_size, seq_len, num_nodes, feat_dim = x_seq.shape
        
        # Process each time step through spatial encoder
        spatial_features_seq = []
        for t in range(seq_len):
            x_t = x_seq[:, t, :, :].reshape(-1, feat_dim)  # [batch_size * num_nodes, feat_dim]
            spatial_t = self.spatial_encoder(x_t, edge_index, edge_weight)
            spatial_features_seq.append(spatial_t)
        
        # Stack temporal sequence: [batch_size * num_nodes, seq_len, spatial_dim]
        spatial_features_seq = torch.stack(spatial_features_seq, dim=1)
        
        # Reshape for LSTM: [batch_size * num_nodes, seq_len, spatial_dim]
        temporal_input = spatial_features_seq
        
        # Process through temporal encoder
        temporal_features = self.temporal_encoder(temporal_input)
        
        # Get final spatial features (last time step)
        final_spatial = spatial_features_seq[:, -1, :]
        
        # Apply attention
        attended_features = self.attention(final_spatial, temporal_features)
        
        # Multi-task prediction
        predictions = self.prediction_head(attended_features)
        
        return predictions
    
    def predict_forecast(self, x_seq, edge_index, edge_weight=None, forecast_steps=14):
        """
        Generate multi-step forecasts
        Args:
            x_seq: Historical sequence
            edge_index: Graph structure
            edge_weight: Edge weights
            forecast_steps: Number of days to forecast (default: 14)
        Returns:
            Forecasts for each future time step
        """
        self.eval()
        forecasts = []
        
        with torch.no_grad():
            current_seq = x_seq.clone()
            
            for step in range(forecast_steps):
                # Predict next step
                pred = self.forward(current_seq, edge_index, edge_weight)
                forecasts.append(pred)
                
                # Update sequence (simple approach - use predictions as new features)
                # In practice, you might want a more sophisticated approach
                new_features = pred['class_probs'].unsqueeze(1)  # Add time dimension
                current_seq = torch.cat([current_seq[:, 1:, :, :], new_features], dim=1)
        
        return forecasts


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance
    Implements weighted multi-class cross-entropy with focusing parameter
    """
    def __init__(self, class_weights=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.class_weights = class_weights
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, logits, targets):
        """
        Args:
            logits: Predicted logits [batch_size, num_classes]
            targets: Ground truth labels [batch_size]
        Returns:
            Focal loss value
        """
        # Compute cross entropy
        ce_loss = F.cross_entropy(logits, targets, weight=self.class_weights, reduction='none')
        
        # Compute focal term
        probs = F.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=logits.shape[1]).float()
        pt = (probs * targets_one_hot).sum(dim=1)
        focal_term = (1 - pt) ** self.gamma
        
        # Apply focal term
        focal_loss = focal_term * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def create_model(config):
    """
    Factory function to create FULL ST-GNN model with configuration
    """
    model = FULL_ST_GNN(
        input_dim=config.get('input_dim', 25),
        spatial_hidden_dims=config.get('spatial_hidden_dims', [64, 128]),
        temporal_hidden_dim=config.get('temporal_hidden_dim', 64),
        num_classes=config.get('num_classes', 4),
        seq_length=config.get('seq_length', 21)
    )
    return model


if __name__ == "__main__":
    # Test model architecture
    print("Testing FULL ST-GNN Model Architecture...")
    
    # Model configuration
    config = {
        'input_dim': 25,
        'spatial_hidden_dims': [64, 128],
        'temporal_hidden_dim': 64,
        'num_classes': 4,
        'seq_length': 21
    }
    
    # Create model
    model = create_model(config)
    print(f"\nModel created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Create dummy data
    batch_size = 8
    num_nodes = 248
    seq_len = 21
    input_dim = 25
    num_edges = 1000
    
    x_seq = torch.randn(batch_size, seq_len, num_nodes, input_dim)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_weight = torch.rand(num_edges)
    
    # Forward pass
    print("\nTesting forward pass...")
    predictions = model(x_seq, edge_index, edge_weight)
    
    print(f"Classification logits shape: {predictions['class_logits'].shape}")
    print(f"Classification probs shape: {predictions['class_probs'].shape}")
    print(f"Severity predictions shape: {predictions['severity'].shape}")
    print(f"Outbreak probability shape: {predictions['outbreak_prob'].shape}")
    
    print("\n✓ Model architecture test completed successfully!")
