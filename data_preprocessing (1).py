"""
Data Preprocessing and Feature Engineering
Implements the data processing pipeline from Section 3.1 of the paper
"""

import numpy as np
import pandas as pd
from scipy.spatial import distance_matrix, Voronoi
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import torch
from torch_geometric.data import Data
import warnings
warnings.filterwarnings('ignore')


class DiseaseFavorabilityIndex:
    """
    Computes Disease Favorability Indices (DFI) for different diseases
    Implements Equation 5 for Leaf Rust from the paper
    """
    
    @staticmethod
    def leaf_rust_dfi(temperature, humidity, leaf_wetness):
        """
        Compute Leaf Rust Disease Favorability Index
        Args:
            temperature: Mean temperature (°C)
            humidity: Mean relative humidity (%)
            leaf_wetness: Leaf wetness duration (hours)
        Returns:
            DFI score [0, 1]
        """
        # Optimal conditions: T=15-25°C, RH>80%, LWD>6hrs
        temp_factor = np.exp(-((temperature - 20) ** 2) / (2 * 25))
        humidity_factor = 1 / (1 + np.exp(-0.1 * (humidity - 80)))
        wetness_factor = 1 / (1 + np.exp(-0.5 * (leaf_wetness - 6)))
        
        dfi = temp_factor * humidity_factor * wetness_factor
        return np.clip(dfi, 0, 1)
    
    @staticmethod
    def termite_dfi(soil_moisture, temperature, organic_carbon):
        """
        Compute Termite Infestation Favorability Index
        Args:
            soil_moisture: Soil moisture content (%)
            temperature: Soil temperature (°C)
            organic_carbon: Soil organic carbon (%)
        Returns:
            DFI score [0, 1]
        """
        # Termites favor warm, moist soil with organic matter
        moisture_factor = 1 / (1 + np.exp(-0.1 * (soil_moisture - 15)))
        temp_factor = 1 / (1 + np.exp(-0.2 * (temperature - 25)))
        carbon_factor = np.minimum(organic_carbon / 2.0, 1.0)
        
        dfi = moisture_factor * temp_factor * carbon_factor
        return np.clip(dfi, 0, 1)
    
    @staticmethod
    def karnal_bunt_dfi(temperature, humidity, growth_stage):
        """
        Compute Karnal Bunt Disease Favorability Index
        Args:
            temperature: Air temperature (°C)
            humidity: Relative humidity (%)
            growth_stage: Phenological stage (0-1, flowering=0.6-0.7)
        Returns:
            DFI score [0, 1]
        """
        # Karnal bunt infects during flowering stage with cool, humid conditions
        temp_factor = np.exp(-((temperature - 18) ** 2) / (2 * 16))
        humidity_factor = 1 / (1 + np.exp(-0.15 * (humidity - 70)))
        
        # High risk during flowering (stage 0.6-0.7)
        stage_factor = np.exp(-((growth_stage - 0.65) ** 2) / (2 * 0.01))
        
        dfi = temp_factor * humidity_factor * stage_factor
        return np.clip(dfi, 0, 1)


class PhenologicalProcessor:
    """
    Processes phenological data and computes growth stage indices
    """
    
    @staticmethod
    def compute_gdd(temp_min, temp_max, base_temp=0, max_temp=30):
        """
        Compute Growing Degree Days (GDD)
        Implements Equation 6 from the paper
        Args:
            temp_min: Daily minimum temperature (°C)
            temp_max: Daily maximum temperature (°C)
            base_temp: Base temperature for wheat (default: 0°C)
            max_temp: Maximum temperature threshold (default: 30°C)
        Returns:
            GDD value
        """
        temp_avg = (temp_min + temp_max) / 2
        temp_avg = np.clip(temp_avg, base_temp, max_temp)
        gdd = max(0, temp_avg - base_temp)
        return gdd
    
    @staticmethod
    def compute_phenological_index(accumulated_gdd, total_gdd_required=2000):
        """
        Compute normalized phenological progress index (0-1 scale)
        Args:
            accumulated_gdd: Accumulated GDD from planting
            total_gdd_required: Total GDD for crop maturity (default: 2000 for wheat)
        Returns:
            Phenological index [0, 1]
        """
        return min(accumulated_gdd / total_gdd_required, 1.0)
    
    @staticmethod
    def encode_growth_stage(stage_name):
        """
        Encode growth stage as numerical value
        Args:
            stage_name: Growth stage name
        Returns:
            Encoded value [0, 1]
        """
        stage_mapping = {
            'germination': 0.1,
            'tillering': 0.2,
            'stem_elongation': 0.3,
            'booting': 0.4,
            'heading': 0.5,
            'flowering': 0.65,
            'milk_stage': 0.75,
            'dough_stage': 0.85,
            'ripening': 0.95,
            'maturity': 1.0
        }
        return stage_mapping.get(stage_name.lower(), 0.5)


class SpatialGraphConstructor:
    """
    Constructs spatial graph structure from field plot coordinates
    """
    
    @staticmethod
    def compute_edge_weights(coordinates, sigma=500):
        """
        Compute edge weights using Gaussian kernel
        Args:
            coordinates: Plot coordinates [num_plots, 2]
            sigma: Distance threshold (meters) for spore dispersal
        Returns:
            Edge weights matrix [num_plots, num_plots]
        """
        # Compute pairwise distances
        distances = distance_matrix(coordinates, coordinates)
        
        # Apply Gaussian kernel: w_ij = exp(-d_ij^2 / sigma^2)
        edge_weights = np.exp(-(distances ** 2) / (sigma ** 2))
        
        # Set diagonal to 0 (no self-loops initially)
        np.fill_diagonal(edge_weights, 0)
        
        return edge_weights
    
    @staticmethod
    def construct_adjacency_from_weights(edge_weights, threshold=0.01):
        """
        Construct sparse adjacency structure from edge weights
        Args:
            edge_weights: Weight matrix [num_plots, num_plots]
            threshold: Minimum weight to keep edge
        Returns:
            edge_index: [2, num_edges]
            edge_attr: [num_edges]
        """
        # Find edges above threshold
        edge_mask = edge_weights > threshold
        edge_index = np.array(np.where(edge_mask))
        edge_attr = edge_weights[edge_mask]
        
        return edge_index, edge_attr
    
    @staticmethod
    def voronoi_adjacency(coordinates):
        """
        Construct adjacency based on Voronoi tessellation
        Args:
            coordinates: Plot coordinates [num_plots, 2]
        Returns:
            Adjacency list
        """
        vor = Voronoi(coordinates)
        adjacency = {}
        
        for ridge in vor.ridge_points:
            p1, p2 = ridge
            if p1 not in adjacency:
                adjacency[p1] = []
            if p2 not in adjacency:
                adjacency[p2] = []
            adjacency[p1].append(p2)
            adjacency[p2].append(p1)
        
        return adjacency


class WeatherDataProcessor:
    """
    Processes weather station data and computes derived features
    """
    
    @staticmethod
    def resample_to_daily(df, timestamp_col='timestamp'):
        """
        Resample 15-minute sensor data to daily aggregates
        Args:
            df: DataFrame with timestamp and sensor readings
            timestamp_col: Name of timestamp column
        Returns:
            Daily aggregated DataFrame
        """
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        df = df.set_index(timestamp_col)
        
        # Define aggregation functions
        agg_dict = {
            'temperature': ['mean', 'min', 'max'],
            'humidity': ['mean', 'min', 'max'],
            'leaf_wetness': 'sum',  # Total hours
            'rainfall': 'sum',  # Total mm
            'soil_moisture': 'mean'
        }
        
        daily_df = df.resample('D').agg(agg_dict)
        daily_df.columns = ['_'.join(col).strip() for col in daily_df.columns.values]
        
        return daily_df
    
    @staticmethod
    def impute_missing_data(df, method='spatio_temporal_kriging'):
        """
        Impute missing sensor data
        Args:
            df: DataFrame with missing values
            method: Imputation method
        Returns:
            DataFrame with imputed values
        """
        if method == 'spatio_temporal_kriging':
            # Simplified kriging: use temporal interpolation + spatial averaging
            df = df.interpolate(method='time', limit=3)
            df = df.fillna(df.mean())
        elif method == 'forward_fill':
            df = df.fillna(method='ffill', limit=2)
            df = df.fillna(method='bfill', limit=2)
        else:
            df = df.fillna(df.mean())
        
        return df


class FeatureEngineering:
    """
    Complete feature engineering pipeline
    """
    
    def __init__(self):
        self.scalers = {}
        self.dfi_calculator = DiseaseFavorabilityIndex()
        self.pheno_processor = PhenologicalProcessor()
        
    def create_temporal_features(self, weather_df):
        """
        Create temporal features from weather data
        """
        features = {}
        
        # Rolling statistics (7-day windows)
        for col in ['temperature', 'humidity', 'rainfall']:
            if col in weather_df.columns:
                features[f'{col}_rolling_mean_7d'] = weather_df[col].rolling(7, min_periods=1).mean()
                features[f'{col}_rolling_std_7d'] = weather_df[col].rolling(7, min_periods=1).std()
        
        # Cumulative features
        if 'rainfall' in weather_df.columns:
            features['rainfall_cumulative_14d'] = weather_df['rainfall'].rolling(14, min_periods=1).sum()
        
        return pd.DataFrame(features, index=weather_df.index)
    
    def create_disease_features(self, weather_df, soil_df, pheno_df):
        """
        Create disease-specific features including DFI scores
        """
        features = {}
        
        # Leaf Rust DFI
        if all(col in weather_df.columns for col in ['temperature', 'humidity', 'leaf_wetness']):
            features['leaf_rust_dfi'] = self.dfi_calculator.leaf_rust_dfi(
                weather_df['temperature'].values,
                weather_df['humidity'].values,
                weather_df['leaf_wetness'].values
            )
        
        # Termite DFI (requires soil data)
        if all(col in soil_df.columns for col in ['soil_moisture', 'organic_carbon']):
            features['termite_dfi'] = self.dfi_calculator.termite_dfi(
                soil_df['soil_moisture'].values,
                weather_df['temperature'].values if 'temperature' in weather_df else np.ones(len(soil_df)) * 25,
                soil_df['organic_carbon'].values
            )
        
        # Karnal Bunt DFI (requires phenology)
        if 'growth_stage' in pheno_df.columns:
            features['karnal_bunt_dfi'] = self.dfi_calculator.karnal_bunt_dfi(
                weather_df['temperature'].values,
                weather_df['humidity'].values,
                pheno_df['growth_stage'].values
            )
        
        return pd.DataFrame(features, index=weather_df.index)
    
    def normalize_features(self, features_df, fit=True):
        """
        Normalize features using Min-Max scaling
        Args:
            features_df: DataFrame of features
            fit: Whether to fit scaler (True for training, False for test)
        Returns:
            Normalized features
        """
        if fit:
            self.scalers['feature_scaler'] = MinMaxScaler()
            normalized = self.scalers['feature_scaler'].fit_transform(features_df)
        else:
            if 'feature_scaler' not in self.scalers:
                raise ValueError("Scaler not fitted. Call with fit=True first.")
            normalized = self.scalers['feature_scaler'].transform(features_df)
        
        return pd.DataFrame(normalized, columns=features_df.columns, index=features_df.index)
    
    def create_feature_matrix(self, weather_df, soil_df, pheno_df, management_df=None):
        """
        Create complete 25-dimensional feature matrix for each plot
        Args:
            weather_df: Weather data
            soil_df: Soil properties
            pheno_df: Phenological data
            management_df: Management practices (optional)
        Returns:
            Feature matrix [num_samples, 25]
        """
        feature_list = []
        
        # Weather features (10 features)
        if 'temperature' in weather_df.columns:
            feature_list.extend([
                weather_df['temperature'],
                weather_df.get('temperature_rolling_mean_7d', weather_df['temperature']),
            ])
        
        if 'humidity' in weather_df.columns:
            feature_list.extend([
                weather_df['humidity'],
                weather_df.get('humidity_rolling_mean_7d', weather_df['humidity']),
            ])
        
        if 'leaf_wetness' in weather_df.columns:
            feature_list.append(weather_df['leaf_wetness'])
        
        if 'rainfall' in weather_df.columns:
            feature_list.extend([
                weather_df['rainfall'],
                weather_df.get('rainfall_cumulative_14d', weather_df['rainfall']),
            ])
        
        # Soil features (5 features)
        soil_features = ['pH', 'organic_carbon', 'nitrogen', 'phosphorus', 'potassium']
        for feat in soil_features:
            if feat in soil_df.columns:
                feature_list.append(soil_df[feat])
        
        # Phenological features (3 features)
        if 'growth_stage' in pheno_df.columns:
            feature_list.append(pheno_df['growth_stage'])
        if 'accumulated_gdd' in pheno_df.columns:
            feature_list.append(pheno_df['accumulated_gdd'])
        
        # DFI features (3 features)
        dfi_features = self.create_disease_features(weather_df, soil_df, pheno_df)
        for col in dfi_features.columns:
            feature_list.append(dfi_features[col])
        
        # Management features (4 features) - if available
        if management_df is not None:
            if 'irrigation_status' in management_df.columns:
                feature_list.append(management_df['irrigation_status'])
            if 'days_since_pesticide' in management_df.columns:
                feature_list.append(management_df['days_since_pesticide'])
        
        # Combine all features
        feature_matrix = pd.concat(feature_list, axis=1)
        
        # Pad to 25 features if necessary
        current_features = feature_matrix.shape[1]
        if current_features < 25:
            padding = pd.DataFrame(
                np.zeros((len(feature_matrix), 25 - current_features)),
                index=feature_matrix.index
            )
            feature_matrix = pd.concat([feature_matrix, padding], axis=1)
        
        feature_matrix.columns = [f'feature_{i}' for i in range(25)]
        
        return feature_matrix


def create_temporal_sequences(feature_matrix, labels, seq_length=21):
    """
    Create temporal sequences for training
    Args:
        feature_matrix: Feature matrix [num_days, num_plots, num_features]
        labels: Disease labels [num_days, num_plots]
        seq_length: Length of historical window (default: 21 days)
    Returns:
        Sequences and corresponding labels
    """
    sequences = []
    sequence_labels = []
    
    num_days = feature_matrix.shape[0]
    
    for i in range(seq_length, num_days):
        # Extract sequence
        seq = feature_matrix[i - seq_length:i]
        label = labels[i]
        
        sequences.append(seq)
        sequence_labels.append(label)
    
    return np.array(sequences), np.array(sequence_labels)


if __name__ == "__main__":
    print("Testing Data Preprocessing Module...")
    
    # Test Disease Favorability Index
    dfi = DiseaseFavorabilityIndex()
    
    temp = np.array([20, 22, 18, 25])
    humidity = np.array([85, 90, 75, 88])
    wetness = np.array([8, 10, 4, 7])
    
    leaf_rust_scores = dfi.leaf_rust_dfi(temp, humidity, wetness)
    print(f"\nLeaf Rust DFI scores: {leaf_rust_scores}")
    
    # Test GDD computation
    pheno = PhenologicalProcessor()
    gdd = pheno.compute_gdd(10, 25)
    print(f"Growing Degree Days: {gdd}")
    
    # Test spatial graph construction
    spatial = SpatialGraphConstructor()
    coords = np.random.rand(10, 2) * 1000  # 10 plots in 1km x 1km area
    edge_weights = spatial.compute_edge_weights(coords, sigma=500)
    print(f"\nEdge weights matrix shape: {edge_weights.shape}")
    
    edge_index, edge_attr = spatial.construct_adjacency_from_weights(edge_weights)
    print(f"Number of edges: {edge_index.shape[1]}")
    
    print("\n✓ Data preprocessing module test completed successfully!")
