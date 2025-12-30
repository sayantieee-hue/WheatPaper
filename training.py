"""
Training and Evaluation Script for FULL ST-GNN Model
Implements the training procedure from Section 5 of the paper
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, 
                             roc_auc_score, confusion_matrix, classification_report)
import time
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from model import FULL_ST_GNN, FocalLoss


class WheatDiseaseDataset(Dataset):
    """
    PyTorch Dataset for wheat disease prediction
    """
    def __init__(self, sequences, labels, edge_index, edge_weights):
        """
        Args:
            sequences: Temporal sequences [num_samples, seq_len, num_nodes, num_features]
            labels: Disease labels [num_samples, num_nodes]
            edge_index: Graph connectivity [2, num_edges]
            edge_weights: Edge weights [num_edges]
        """
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.LongTensor(labels)
        self.edge_index = torch.LongTensor(edge_index)
        self.edge_weights = torch.FloatTensor(edge_weights)
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return {
            'sequence': self.sequences[idx],
            'label': self.labels[idx],
            'edge_index': self.edge_index,
            'edge_weights': self.edge_weights
        }


class Trainer:
    """
    Training manager for FULL ST-GNN model
    """
    def __init__(self, model, train_loader, val_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # Setup device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Setup loss function with class weights
        class_weights = torch.FloatTensor(config.get('class_weights', [1.0, 3.2, 5.1, 8.7]))
        self.criterion = FocalLoss(
            class_weights=class_weights.to(self.device),
            gamma=config.get('focal_gamma', 2.0)
        )
        
        # Setup optimizer
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.get('learning_rate', 0.001),
            weight_decay=config.get('weight_decay', 1e-5)
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            verbose=True
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rates': []
        }
        
        # Early stopping
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.early_stop_patience = config.get('early_stop_patience', 20)
        
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        for batch_idx, batch in enumerate(self.train_loader):
            # Move data to device
            sequences = batch['sequence'].to(self.device)
            labels = batch['label'].to(self.device)
            edge_index = batch['edge_index'].to(self.device)
            edge_weights = batch['edge_weights'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(sequences, edge_index, edge_weights)
            
            # Compute loss (classification task)
            batch_size, num_nodes = labels.shape
            labels_flat = labels.view(-1)
            logits_flat = outputs['class_logits'].view(-1, outputs['class_logits'].shape[-1])
            
            loss = self.criterion(logits_flat, labels_flat)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            preds = torch.argmax(outputs['class_probs'], dim=-1)
            all_preds.extend(preds.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        
        return avg_loss, accuracy
    
    def validate(self):
        """Validate model"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in self.val_loader:
                sequences = batch['sequence'].to(self.device)
                labels = batch['label'].to(self.device)
                edge_index = batch['edge_index'].to(self.device)
                edge_weights = batch['edge_weights'].to(self.device)
                
                outputs = self.model(sequences, edge_index, edge_weights)
                
                # Compute loss
                batch_size, num_nodes = labels.shape
                labels_flat = labels.view(-1)
                logits_flat = outputs['class_logits'].view(-1, outputs['class_logits'].shape[-1])
                
                loss = self.criterion(logits_flat, labels_flat)
                total_loss += loss.item()
                
                # Track predictions
                preds = torch.argmax(outputs['class_probs'], dim=-1)
                all_preds.extend(preds.cpu().numpy().flatten())
                all_labels.extend(labels.cpu().numpy().flatten())
                all_probs.extend(outputs['class_probs'].cpu().numpy().reshape(-1, 4))
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        
        # Compute additional metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='macro', zero_division=0
        )
        
        metrics = {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
        return metrics, all_preds, all_labels, all_probs
    
    def train(self, num_epochs):
        """
        Complete training loop
        Args:
            num_epochs: Maximum number of epochs
        """
        print(f"Training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(num_epochs):
            start_time = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_metrics, _, _, _ = self.validate()
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['learning_rates'].append(self.optimizer.param_groups[0]['lr'])
            
            # Learning rate scheduling
            self.scheduler.step(val_metrics['loss'])
            
            epoch_time = time.time() - start_time
            
            # Print progress
            print(f"Epoch {epoch+1}/{num_epochs} ({epoch_time:.2f}s)")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}")
            print(f"  Val F1: {val_metrics['f1_score']:.4f} | LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save best model
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.patience_counter = 0
                self.save_checkpoint('best_model.pt')
                print("  → Saved best model")
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= self.early_stop_patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
        
        print("\nTraining completed!")
        return self.history
    
    def save_checkpoint(self, filename):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'config': self.config
        }
        torch.save(checkpoint, filename)
    
    def load_checkpoint(self, filename):
        """Load model checkpoint"""
        checkpoint = torch.load(filename, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']


class Evaluator:
    """
    Comprehensive model evaluation
    """
    def __init__(self, model, test_loader, device='cpu'):
        self.model = model
        self.test_loader = test_loader
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        
        self.class_names = ['Healthy', 'Leaf Rust', 'Termites', 'Karnal Bunt']
    
    def evaluate(self):
        """
        Comprehensive evaluation on test set
        Returns:
            Dictionary with all evaluation metrics
        """
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in self.test_loader:
                sequences = batch['sequence'].to(self.device)
                labels = batch['label'].to(self.device)
                edge_index = batch['edge_index'].to(self.device)
                edge_weights = batch['edge_weights'].to(self.device)
                
                outputs = self.model(sequences, edge_index, edge_weights)
                
                preds = torch.argmax(outputs['class_probs'], dim=-1)
                all_preds.extend(preds.cpu().numpy().flatten())
                all_labels.extend(labels.cpu().numpy().flatten())
                all_probs.extend(outputs['class_probs'].cpu().numpy().reshape(-1, 4))
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        # Compute metrics
        metrics = self.compute_metrics(all_labels, all_preds, all_probs)
        
        # Generate visualizations
        self.plot_confusion_matrix(all_labels, all_preds)
        self.plot_per_class_metrics(metrics['per_class'])
        
        return metrics
    
    def compute_metrics(self, labels, preds, probs):
        """Compute all evaluation metrics"""
        # Overall metrics
        accuracy = accuracy_score(labels, preds)
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, preds, average=None, zero_division=0
        )
        
        # Macro averages
        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
            labels, preds, average='macro', zero_division=0
        )
        
        # Weighted averages
        weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
            labels, preds, average='weighted', zero_division=0
        )
        
        # AUC-ROC (one-vs-rest)
        try:
            auc_scores = []
            for i in range(len(self.class_names)):
                binary_labels = (labels == i).astype(int)
                auc = roc_auc_score(binary_labels, probs[:, i])
                auc_scores.append(auc)
            macro_auc = np.mean(auc_scores)
        except:
            auc_scores = [0.0] * len(self.class_names)
            macro_auc = 0.0
        
        # Confusion matrix
        cm = confusion_matrix(labels, preds)
        
        # Per-class metrics
        per_class_metrics = []
        for i, class_name in enumerate(self.class_names):
            per_class_metrics.append({
                'class': class_name,
                'precision': precision[i],
                'recall': recall[i],
                'f1_score': f1[i],
                'support': support[i],
                'auc_roc': auc_scores[i]
            })
        
        metrics = {
            'overall': {
                'accuracy': accuracy,
                'macro_precision': macro_precision,
                'macro_recall': macro_recall,
                'macro_f1': macro_f1,
                'weighted_precision': weighted_precision,
                'weighted_recall': weighted_recall,
                'weighted_f1': weighted_f1,
                'macro_auc_roc': macro_auc
            },
            'per_class': per_class_metrics,
            'confusion_matrix': cm.tolist()
        }
        
        return metrics
    
    def plot_confusion_matrix(self, labels, preds, save_path='confusion_matrix.png'):
        """Plot confusion matrix"""
        cm = confusion_matrix(labels, preds)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                   xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title('Normalized Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Confusion matrix saved to {save_path}")
    
    def plot_per_class_metrics(self, per_class_metrics, save_path='per_class_metrics.png'):
        """Plot per-class performance metrics"""
        classes = [m['class'] for m in per_class_metrics]
        precision = [m['precision'] for m in per_class_metrics]
        recall = [m['recall'] for m in per_class_metrics]
        f1 = [m['f1_score'] for m in per_class_metrics]
        
        x = np.arange(len(classes))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
        ax.bar(x, recall, width, label='Recall', alpha=0.8)
        ax.bar(x + width, f1, width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Disease Class')
        ax.set_ylabel('Score')
        ax.set_title('Per-Class Performance Metrics')
        ax.set_xticks(x)
        ax.set_xticklabels(classes)
        ax.legend()
        ax.set_ylim([0, 1.1])
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Per-class metrics plot saved to {save_path}")
    
    def print_classification_report(self, labels, preds):
        """Print detailed classification report"""
        report = classification_report(labels, preds, target_names=self.class_names)
        print("\nClassification Report:")
        print(report)


def plot_training_history(history, save_path='training_history.png'):
    """Plot training and validation metrics over epochs"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss', marker='o')
    axes[0, 0].plot(history['val_loss'], label='Val Loss', marker='s')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(history['train_acc'], label='Train Accuracy', marker='o')
    axes[0, 1].plot(history['val_acc'], label='Val Accuracy', marker='s')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Learning Rate
    axes[1, 0].plot(history['learning_rates'], marker='o', color='green')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].set_title('Learning Rate Schedule')
    axes[1, 0].set_yscale('log')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Val Accuracy Improvement
    val_acc_improvement = np.diff([0] + history['val_acc'])
    axes[1, 1].bar(range(len(val_acc_improvement)), val_acc_improvement, alpha=0.7)
    axes[1, 1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Val Accuracy Change')
    axes[1, 1].set_title('Validation Accuracy Improvement per Epoch')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Training history plot saved to {save_path}")


if __name__ == "__main__":
    print("Training and Evaluation Module")
    print("="*50)
    
    # This is a template - actual training requires prepared datasets
    print("\nTo use this module:")
    print("1. Prepare your dataset using data_preprocessing.py")
    print("2. Create DataLoader objects")
    print("3. Initialize and train the model")
    print("\nExample usage in train.py or jupyter notebook")
