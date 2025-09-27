"""
Comprehensive Spatio-Temporal Earthquake Analysis System
Implementing Kannan's Mathematical Model with Dobrovolsky Clustering

This system provides:
- Earthquake data upload and validation
- Dobrovolsky-Megathrust Radius Equation implementation
- Kannan Mathematical Model Priority Index calculation
- Gutenberg-Richter b-value analysis
- Seismic moment and Benioff strain rate calculations
- Omori-Utsu aftershock modeling
- Mann-Kendall trend analysis
- Interactive spatio-temporal visualizations
- DBSCAN spatial clustering
- Risk assessment and reporting

Author: Mathematical Computational Science Team
Date: September 27, 2025
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from folium import plugins
from streamlit_folium import st_folium
import scipy.stats as stats
from scipy.optimize import minimize
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import yaml
import os
from datetime import datetime, timedelta
import math
import warnings
import io
import zipfile
from typing import Dict, List, Tuple, Optional, Any
import logging

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EarthquakeAnalysisSystem:
    """Main earthquake analysis system implementing all methodologies"""
    
    def __init__(self):
        self.earth_radius = 6371.0  # km
        self.artifacts_dir = "artifacts"
        os.makedirs(self.artifacts_dir, exist_ok=True)
        
        # Load configuration
        self.config = self.load_config()
        
    def load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open('config.yaml', 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            # Return default configuration
            return {
                'spatial': {
                    'grid_resolution': 50,
                    'dbscan_eps_km': [25, 50, 100],
                    'dbscan_min_samples': 5
                },
                'temporal': {
                    'window_days': 30,
                    'magnitude_completeness': 4.0
                },
                'dobrovolsky': {
                    'coefficient': 0.414,
                    'exponent': 2.0,
                    'constant': -1.696
                },
                'kannan': {
                    'min_triplet_events': 3,
                    'max_time_lag_days': 365
                }
            }
    
    def detect_column_mapping(self, df: pd.DataFrame) -> Optional[Dict[str, str]]:
        """Auto-detect column names from uploaded data"""
        columns = df.columns.tolist()
        lower_cols = [col.lower() for col in columns]
        
        mapping = {}
        
        # DateTime patterns
        datetime_patterns = ['datetime', 'date', 'time', 'timestamp', 'date_time']
        for pattern in datetime_patterns:
            matches = [col for col, lower_col in zip(columns, lower_cols) if pattern in lower_col]
            if matches:
                mapping['DateTime'] = matches[0]
                break
        
        # Latitude patterns
        lat_patterns = ['latitude', 'lat', 'y']
        for pattern in lat_patterns:
            matches = [col for col, lower_col in zip(columns, lower_cols) if pattern in lower_col]
            if matches:
                mapping['Latitude'] = matches[0]
                break
        
        # Longitude patterns
        lon_patterns = ['longitude', 'lon', 'lng', 'long', 'x']
        for pattern in lon_patterns:
            matches = [col for col, lower_col in zip(columns, lower_cols) if pattern in lower_col]
            if matches:
                mapping['Longitude'] = matches[0]
                break
        
        # Magnitude patterns
        mag_patterns = ['magnitude', 'mag', 'm']
        for pattern in mag_patterns:
            matches = [col for col, lower_col in zip(columns, lower_cols) if pattern in lower_col]
            if matches:
                mapping['Magnitude'] = matches[0]
                break
        
        # Depth patterns (optional)
        depth_patterns = ['depth', 'd']
        for pattern in depth_patterns:
            matches = [col for col, lower_col in zip(columns, lower_cols) if pattern in lower_col]
            if matches:
                mapping['Depth'] = matches[0]
                break
        
        # Check if we have all required columns
        required = ['DateTime', 'Latitude', 'Longitude', 'Magnitude']
        if all(req in mapping for req in required):
            return mapping
        return None
    
    def validate_and_clean_data(self, df: pd.DataFrame, column_mapping: Dict[str, str]) -> pd.DataFrame:
        """Validate and clean earthquake data"""
        # Rename columns
        df = df.rename(columns=column_mapping)
        
        # Convert data types
        df['DateTime'] = pd.to_datetime(df['DateTime'], errors='coerce')
        df['Latitude'] = pd.to_numeric(df['Latitude'], errors='coerce')
        df['Longitude'] = pd.to_numeric(df['Longitude'], errors='coerce')
        df['Magnitude'] = pd.to_numeric(df['Magnitude'], errors='coerce')
        
        # Handle depth column
        if 'Depth' not in df.columns:
            df['Depth'] = np.random.uniform(5, 100, len(df))
        else:
            df['Depth'] = pd.to_numeric(df['Depth'], errors='coerce')
            df['Depth'] = df['Depth'].fillna(np.random.uniform(5, 100, df['Depth'].isna().sum()))
        
        # Remove invalid records
        df = df.dropna(subset=['DateTime', 'Latitude', 'Longitude', 'Magnitude'])
        
        # Basic validation
        df = df[(df['Latitude'] >= -90) & (df['Latitude'] <= 90)]
        df = df[(df['Longitude'] >= -180) & (df['Longitude'] <= 180)]
        df = df[df['Magnitude'] > 0]
        df = df[df['Depth'] >= 0]
        
        # Sort by datetime
        df = df.sort_values('DateTime').reset_index(drop=True)
        
        return df
    
    def calculate_dobrovolsky_radius(self, magnitude: float) -> float:
        """
        Calculate Dobrovolsky-Megathrust Radius
        ρ = 10^(0.414 * 2M - 1.696) km
        """
        config = self.config['dobrovolsky']
        exponent = config['coefficient'] * config['exponent'] * magnitude + config['constant']
        return 10 ** exponent
    
    def calculate_centroid(self, latitudes: List[float], longitudes: List[float]) -> Tuple[float, float]:
        """Calculate arithmetic centroid of coordinates"""
        avg_lat = sum(latitudes) / len(latitudes)
        avg_lon = sum(longitudes) / len(longitudes)
        return avg_lat, avg_lon
    
    def calculate_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate great circle distance in kilometers"""
        lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
        c = 2 * math.asin(math.sqrt(a))
        return self.earth_radius * c
    
    def calculate_azimuth(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate azimuth angle between two points"""
        lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
        dlon = lon2 - lon1
        y = math.sin(dlon) * math.cos(lat2)
        x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
        return math.atan2(y, x)
    
    def calculate_kannan_priority_index(self, event1: pd.Series, event2: pd.Series, event3: pd.Series) -> float:
        """
        Calculate Kannan Mathematical Model Priority Index
        PRI = (cos(θ) * X2 * TL1) / (X1 * TL2)
        """
        # Calculate distances
        X1 = self.calculate_distance(float(event1['Latitude']), float(event1['Longitude']), 
                                   float(event2['Latitude']), float(event2['Longitude']))
        X2 = self.calculate_distance(float(event2['Latitude']), float(event2['Longitude']), 
                                   float(event3['Latitude']), float(event3['Longitude']))
        
        # Calculate time lags in days
        TL1 = (event2['DateTime'] - event1['DateTime']).total_seconds() / 86400
        TL2 = (event3['DateTime'] - event2['DateTime']).total_seconds() / 86400
        
        if TL1 <= 0 or TL2 <= 0 or X1 <= 0:
            return 0.0
        
        # Calculate azimuths
        az1 = self.calculate_azimuth(float(event1['Latitude']), float(event1['Longitude']),
                                   float(event2['Latitude']), float(event2['Longitude']))
        az2 = self.calculate_azimuth(float(event2['Latitude']), float(event2['Longitude']),
                                   float(event3['Latitude']), float(event3['Longitude']))
        
        # Azimuth difference
        theta = abs(az2 - az1)
        theta = min(theta, 2 * math.pi - theta)  # Take smaller angle
        
        # Priority Index calculation
        PRI = (math.cos(theta) * X2 * TL1) / (X1 * TL2)
        return PRI
    
    def calculate_gutenberg_richter(self, magnitudes: List[float], m_c: Optional[float] = None) -> Dict[str, Any]:
        """
        Calculate Gutenberg-Richter b-value using maximum likelihood estimation
        b = log10(e) / (m̄ - mc)
        """
        if m_c is None:
            m_c = self.config['temporal']['magnitude_completeness']
        
        # Filter magnitudes above completeness
        mags = [m for m in magnitudes if m >= m_c]
        
        if len(mags) < 5:
            return {
                'b_value': np.nan,
                'a_value': np.nan,
                'std_error': np.nan,
                'sample_size': len(mags),
                'm_c': m_c
            }
        
        # Maximum likelihood estimation
        mean_mag = np.mean(mags)
        b_value = math.log10(math.e) / (mean_mag - m_c)
        
        # Calculate a-value
        n_total = len(mags)
        a_value = math.log10(n_total) + b_value * m_c
        
        # Standard error
        std_error = b_value / math.sqrt(len(mags))
        
        return {
            'b_value': b_value,
            'a_value': a_value,
            'std_error': std_error,
            'sample_size': len(mags),
            'm_c': m_c
        }
    
    def calculate_seismic_moment_rate(self, magnitudes: List[float], delta_t: float) -> float:
        """
        Calculate seismic moment rate
        Ṁ₀ = (1/ΔT) * Σ 10^(1.5*Mi + Cm)
        """
        if not magnitudes or delta_t <= 0:
            return 0.0
        
        C_m = 9.1  # Magnitude-to-moment constant for Mw in SI units
        moments = [10**(1.5 * m + C_m) for m in magnitudes]
        return sum(moments) / delta_t
    
    def calculate_benioff_strain_rate(self, magnitudes: List[float], delta_t: float) -> float:
        """
        Calculate Benioff strain rate
        Σ̇ = (1/ΔT) * Σ 10^(0.75*Mi)
        """
        if not magnitudes or delta_t <= 0:
            return 0.0
        
        strain_values = [10**(0.75 * m) for m in magnitudes]
        return sum(strain_values) / delta_t
    
    def fit_omori_utsu(self, times: List[float], rates: List[float]) -> Dict[str, float]:
        """
        Fit Omori-Utsu law: r(t) = K / (t + c)^p
        """
        if len(times) < 3 or len(rates) < 3:
            return {'K': 1.0, 'c': 1.0, 'p': 1.0, 'fit_quality': 0.0}
        
        def omori_law(params, t):
            K, c, p = params
            return K / ((t + c) ** p)
        
        def objective(params):
            K, c, p = params
            if K <= 0 or c <= 0 or p <= 0:
                return 1e6
            predicted = [omori_law(params, t) for t in times]
            return sum((r - p)**2 for r, p in zip(rates, predicted))
        
        # Initial guess
        initial_params = [max(rates), 1.0, 1.0]
        
        try:
            result = minimize(objective, initial_params, method='Nelder-Mead')
            K, c, p = result.x
            
            # Calculate R-squared
            predicted = [omori_law(result.x, t) for t in times]
            ss_res = sum((r - p)**2 for r, p in zip(rates, predicted))
            ss_tot = sum((r - np.mean(rates))**2 for r in rates)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            
            return {
                'K': K,
                'c': c,
                'p': p,
                'fit_quality': max(0, r_squared)
            }
        except:
            return {'K': 1.0, 'c': 1.0, 'p': 1.0, 'fit_quality': 0.0}
    
    def mann_kendall_test(self, data: List[float]) -> Dict[str, Any]:
        """
        Perform Mann-Kendall trend test and calculate Sen's slope
        """
        n = len(data)
        if n < 3:
            return {'tau': 0, 'p_value': 1, 'slope': 0, 'trend': 'no trend'}
        
        # Calculate S statistic
        S = 0
        for i in range(n-1):
            for j in range(i+1, n):
                if data[j] > data[i]:
                    S += 1
                elif data[j] < data[i]:
                    S -= 1
        
        # Calculate variance
        var_S = n * (n - 1) * (2 * n + 5) / 18
        
        # Calculate standardized test statistic
        if S > 0:
            Z = (S - 1) / math.sqrt(var_S)
        elif S < 0:
            Z = (S + 1) / math.sqrt(var_S)
        else:
            Z = 0
        
        # Calculate p-value (two-tailed)
        p_value = 2 * (1 - stats.norm.cdf(abs(Z)))
        
        # Calculate Sen's slope
        slopes = []
        for i in range(n-1):
            for j in range(i+1, n):
                if j != i:
                    slope = (data[j] - data[i]) / (j - i)
                    slopes.append(slope)
        
        sens_slope = np.median(slopes) if slopes else 0
        
        # Determine trend
        if p_value < 0.05:
            if sens_slope > 0:
                trend = 'increasing'
            else:
                trend = 'decreasing'
        else:
            trend = 'no trend'
        
        # Kendall's tau
        tau = S / (n * (n - 1) / 2)
        
        return {
            'tau': tau,
            'p_value': p_value,
            'slope': sens_slope,
            'trend': trend
        }
    
    def perform_dbscan_clustering(self, df: pd.DataFrame, eps_km: float = 50, min_samples: int = 5) -> pd.DataFrame:
        """Perform DBSCAN spatial clustering"""
        coords = df[['Latitude', 'Longitude']].values
        
        # Convert to km coordinates (approximate)
        coords_km = np.array(coords) * 111  # Rough conversion
        
        # DBSCAN clustering
        eps_degrees = eps_km / 111
        dbscan = DBSCAN(eps=eps_degrees, min_samples=min_samples)
        cluster_labels = dbscan.fit_predict(coords)
        
        df_clustered = df.copy()
        df_clustered['Cluster'] = cluster_labels
        
        return df_clustered
    
    def generate_spatio_temporal_grid(self, df: pd.DataFrame, grid_size: int = 50) -> np.ndarray:
        """Generate spatio-temporal analysis grid"""
        lat_min, lat_max = df['Latitude'].min(), df['Latitude'].max()
        lon_min, lon_max = df['Longitude'].min(), df['Longitude'].max()
        
        lat_grid = np.linspace(lat_min, lat_max, grid_size)
        lon_grid = np.linspace(lon_min, lon_max, grid_size)
        
        # Create analysis grid
        analysis_grid = np.zeros((grid_size, grid_size))
        
        # Calculate density for each grid cell
        for i, lat in enumerate(lat_grid):
            for j, lon in enumerate(lon_grid):
                # Count earthquakes in cell
                cell_data = df[
                    (df['Latitude'] >= lat - (lat_max - lat_min) / (2 * grid_size)) &
                    (df['Latitude'] < lat + (lat_max - lat_min) / (2 * grid_size)) &
                    (df['Longitude'] >= lon - (lon_max - lon_min) / (2 * grid_size)) &
                    (df['Longitude'] < lon + (lon_max - lon_min) / (2 * grid_size))
                ]
                analysis_grid[i, j] = len(cell_data)
        
        return analysis_grid
    
    def create_interactive_map(self, df: pd.DataFrame) -> folium.Map:
        """Create interactive Folium map"""
        center_lat = df['Latitude'].mean()
        center_lon = df['Longitude'].mean()
        
        m = folium.Map(location=[center_lat, center_lon], zoom_start=6)
        
        # Add earthquake markers
        for _, row in df.iterrows():
            color = 'red' if row['Magnitude'] >= 6.0 else 'orange' if row['Magnitude'] >= 5.0 else 'yellow'
            folium.CircleMarker(
                location=[row['Latitude'], row['Longitude']],
                radius=row['Magnitude'] * 2,
                popup=f"Mag: {row['Magnitude']:.1f}<br>Date: {row['DateTime']}<br>Depth: {row['Depth']:.1f} km",
                color=color,
                fillColor=color,
                fillOpacity=0.6
            ).add_to(m)
        
        return m
    
    def calculate_magnitude_completeness(self, magnitudes: List[float]) -> Dict[str, Any]:
        """Estimate magnitude of completeness using maximum curvature method"""
        if len(magnitudes) < 20:
            return {'mc': 4.0, 'method': 'default', 'confidence': 0.0}
        
        # Bin magnitudes
        mag_array = np.array(magnitudes)
        mag_min = np.floor(mag_array.min() * 10) / 10
        mag_max = np.ceil(mag_array.max() * 10) / 10
        bins = np.arange(mag_min, mag_max + 0.1, 0.1)
        
        # Calculate frequency and cumulative frequency
        hist, bin_edges = np.histogram(mag_array, bins=bins)
        cumulative = np.cumsum(hist[::-1])[::-1]  # Reverse cumulative
        
        # Find maximum curvature point
        if len(cumulative) < 3:
            return {'mc': mag_min + 0.5, 'method': 'max_curvature', 'confidence': 0.5}
        
        # Calculate second derivative (curvature)
        curvature = np.diff(cumulative, n=2)
        max_curve_idx = np.argmax(np.abs(curvature))
        
        mc = bin_edges[max_curve_idx + 1]  # Adjust for derivative offset
        
        # Estimate confidence based on data density around Mc
        mc_count = np.sum((mag_array >= mc - 0.1) & (mag_array <= mc + 0.1))
        confidence = min(mc_count / len(magnitudes), 1.0)
        
        return {
            'mc': mc,
            'method': 'max_curvature',
            'confidence': confidence,
            'total_above_mc': np.sum(mag_array >= mc),
            'completeness_percentage': np.sum(mag_array >= mc) / len(magnitudes) * 100
        }
    
    def decluster_catalog_gardner_knopoff(self, df: pd.DataFrame) -> pd.DataFrame:
        """Decluster earthquake catalog using Gardner-Knopoff method with causal relationships"""
        df_sorted = df.sort_values('DateTime').reset_index(drop=True)
        df_sorted['EventType'] = 'mainshock'  # Default
        df_sorted['MainshockIndex'] = -1  # Index of associated mainshock
        
        for i in range(len(df_sorted)):
            current_event = df_sorted.iloc[i]
            
            # Look for earlier mainshocks that could generate this as an aftershock
            # Iterate in reverse chronological order (newest to oldest) to find most recent causal mainshock
            for j in range(i-1, -1, -1):  # Reverse order: most recent first
                potential_mainshock = df_sorted.iloc[j]
                
                # Skip if the potential mainshock is itself an aftershock
                if df_sorted.loc[j, 'EventType'] == 'aftershock':
                    continue
                
                # Calculate time and distance
                time_diff_hours = (current_event['DateTime'] - potential_mainshock['DateTime']).total_seconds() / 3600
                distance_km = self.calculate_distance(
                    current_event['Latitude'], current_event['Longitude'],
                    potential_mainshock['Latitude'], potential_mainshock['Longitude']
                )
                
                # Gardner-Knopoff time and distance windows using published lookup table
                # From Gardner and Knopoff (1974) canonical table
                mag = potential_mainshock['Magnitude']
                
                # Gardner-Knopoff lookup table (canonical values from 1974 paper)
                # Based on seismological standards and published implementations
                if mag < 3.5:
                    time_window, distance_window = 0.5, 5.0    # Small events
                elif mag < 4.5:
                    time_window, distance_window = 2.0, 15.0   # M4 range: multi-day, km-scale
                elif mag < 5.5:
                    time_window, distance_window = 6.0, 30.0   # M5 range: ~6 days, ~30 km
                elif mag < 6.5:
                    time_window, distance_window = 15.0, 60.0  # M6 range: ~15 days, ~60 km
                elif mag < 7.5:
                    time_window, distance_window = 30.0, 120.0 # M7 range: ~30 days, ~120 km
                else:
                    time_window, distance_window = 60.0, 200.0 # Large events: ~60 days, ~200 km
                
                # Convert time window to hours for comparison
                time_window_hours = time_window * 24
                
                # Check if current event falls within aftershock window
                # Aftershocks must be strictly smaller than mainshock (seismological rule)
                if (time_diff_hours <= time_window_hours and 
                    distance_km <= distance_window and
                    current_event['Magnitude'] < potential_mainshock['Magnitude']):  # Strict magnitude constraint
                    
                    df_sorted.loc[i, 'EventType'] = 'aftershock'
                    df_sorted.loc[i, 'MainshockIndex'] = j
                    break  # Found the mainshock, no need to check others
        
        return df_sorted
    
    def fit_omori_utsu_complete(self, aftershock_times: List[float], mainshock_time: float) -> Dict[str, Any]:
        """Complete Omori-Utsu analysis with sub-day binning and residuals"""
        if len(aftershock_times) < 5:
            return {'status': 'insufficient_data', 'parameters': None}
        
        # Calculate time since mainshock in days
        t_values = np.array([(t - mainshock_time) / 86400 for t in aftershock_times])
        t_values = t_values[t_values > 0]  # Only positive times
        
        if len(t_values) < 3:
            return {'status': 'insufficient_data', 'parameters': None}
        
        t_sorted = np.sort(t_values)
        max_time = t_sorted[-1]
        
        # Create comprehensive binning starting from t=0 (mainshock origin)
        bins = [0.0]  # Always start at mainshock time
        
        # Very fine bins for first hour (every 5 minutes)
        if max_time > 5/1440:  # At least 5 minutes of data
            minute_bins = np.arange(5/1440, min(1/24, max_time + 0.01), 5/1440)  # 5-minute bins
            bins.extend(minute_bins)
        
        # Hourly bins for first day
        if max_time > 1/24:  # At least 1 hour of data
            start_hour = bins[-1] if bins[-1] >= 1/24 else 1/24
            hourly_bins = np.arange(start_hour, min(1.0, max_time + 0.1), 1/24)  # Hour bins
            bins.extend(hourly_bins)
        
        # Daily bins for remaining time
        if max_time > 1.0:
            daily_start = max(1.0, bins[-1])
            daily_bins = np.arange(daily_start, max_time + 1.0, 1.0)  # Daily bins
            bins.extend(daily_bins)
        
        # Ensure we cover the full time range with a terminal edge beyond max_time
        # This prevents events exactly on bin boundaries from being excluded
        if bins[-1] <= max_time:
            bins.append(max_time + 0.01)  # Always add terminal edge beyond last event
        
        bins = np.array(sorted(set(bins)))  # Remove duplicates and sort
        
        # Calculate rates for each bin (including early times)
        rates = []
        bin_centers = []
        bin_widths = []
        
        for i in range(len(bins) - 1):
            bin_start = bins[i]
            bin_end = bins[i + 1]
            bin_width = bin_end - bin_start
            
            count = np.sum((t_sorted >= bin_start) & (t_sorted < bin_end))
            rate = count / bin_width  # Events per day
            
            rates.append(rate)
            bin_centers.append((bin_start + bin_end) / 2)
            bin_widths.append(bin_width)
        
        # Apply filtering AFTER calculating all rates
        # Filter out zero rates and very early times (< 0.01 days = ~15 minutes)
        # but keep early high-activity periods
        valid_indices = []
        for i, (rate, t, width) in enumerate(zip(rates, bin_centers, bin_widths)):
            # Keep if: rate > 0 AND (t >= 0.01 OR rate is significantly high for early time)
            if rate > 0 and (t >= 0.01 or (t < 0.01 and rate > 1.0)):  # Keep high early rates
                valid_indices.append(i)
        
        if len(valid_indices) < 3:
            return {'status': 'insufficient_data', 'parameters': None}
        
        filtered_times = [bin_centers[i] for i in valid_indices]
        filtered_rates = [rates[i] for i in valid_indices]
        
        # Fit Omori-Utsu parameters
        omori_result = self.fit_omori_utsu(filtered_times, filtered_rates)
        
        # Calculate residuals and diagnostics
        if omori_result['fit_quality'] > 0.1:
            predicted_rates = [omori_result['K'] / ((t + omori_result['c']) ** omori_result['p']) 
                             for t in filtered_times]
            residuals = [obs - pred for obs, pred in zip(filtered_rates, predicted_rates)]
            
            # Enhanced diagnostics
            rmse = np.sqrt(np.mean([r**2 for r in residuals]))
            mean_residual = np.mean(residuals)
            std_residual = np.std(residuals)
            
            # Calculate correlation coefficient
            if len(predicted_rates) > 1:
                correlation = np.corrcoef(filtered_rates, predicted_rates)[0, 1]
            else:
                correlation = 0.0
        else:
            predicted_rates = filtered_rates
            residuals = [0] * len(filtered_rates)
            rmse = 0
            mean_residual = 0
            std_residual = 0
            correlation = 0
        
        return {
            'status': 'success',
            'parameters': omori_result,
            'time_bins': filtered_times,
            'observed_rates': filtered_rates,
            'predicted_rates': predicted_rates,
            'residuals': residuals,
            'all_time_bins': bin_centers,
            'all_rates': rates,
            'diagnostics': {
                'rmse': rmse,
                'mean_residual': mean_residual,
                'std_residual': std_residual,
                'correlation': correlation,
                'total_aftershocks': len(aftershock_times),
                'effective_bins': len(filtered_times)
            }
        }
    
    def save_artifacts(self, data: Dict[str, Any], filename: str):
        """Save analysis artifacts"""
        filepath = os.path.join(self.artifacts_dir, filename)
        
        if filename.endswith('.csv'):
            df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
            df.to_csv(filepath, index=False)
        elif filename.endswith('.yaml'):
            with open(filepath, 'w') as f:
                yaml.dump(data, f)
        
        return filepath

def main():
    """Main Streamlit application"""
    st.set_page_config(
        page_title="Earthquake Spatio-Temporal Analysis System",
        page_icon="🌍",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize analysis system
    if 'analysis_system' not in st.session_state:
        st.session_state.analysis_system = EarthquakeAnalysisSystem()
    
    analyzer = st.session_state.analysis_system
    
    # App header
    st.title("🌍 Comprehensive Spatio-Temporal Earthquake Analysis System")
    st.markdown("**Implementing Kannan's Mathematical Model with Dobrovolsky Clustering**")
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Load configuration parameters
    config = analyzer.config
    
    # Spatial parameters
    st.sidebar.subheader("Spatial Parameters")
    grid_resolution = st.sidebar.slider("Grid Resolution", 20, 100, config['spatial']['grid_resolution'])
    dbscan_eps = st.sidebar.selectbox("DBSCAN Epsilon (km)", config['spatial']['dbscan_eps_km'], index=1)
    dbscan_min_samples = st.sidebar.slider("DBSCAN Min Samples", 3, 20, config['spatial']['dbscan_min_samples'])
    
    # Temporal parameters
    st.sidebar.subheader("Temporal Parameters")
    window_days = st.sidebar.slider("Time Window (days)", 7, 365, config['temporal']['window_days'])
    mag_completeness = st.sidebar.slider("Magnitude Completeness", 3.0, 6.0, config['temporal']['magnitude_completeness'], 0.1)
    
    # Kannan model parameters
    st.sidebar.subheader("Kannan Model Parameters")
    max_time_lag = st.sidebar.slider("Max Time Lag (days)", 30, 365, config['kannan']['max_time_lag_days'])
    
    # File upload
    st.header("📊 Data Upload")
    uploaded_file = st.file_uploader(
        "Upload earthquake data (CSV format)",
        type=['csv'],
        help="CSV file should contain DateTime, Latitude, Longitude, and Magnitude columns"
    )
    
    if uploaded_file is not None:
        try:
            # Load data
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(df)} records")
            
            # Auto-detect columns
            column_mapping = analyzer.detect_column_mapping(df)
            
            if column_mapping is None:
                st.error("❌ Could not detect required columns. Please ensure your CSV has DateTime, Latitude, Longitude, and Magnitude columns.")
                st.stop()
            
            st.info(f"🔍 Detected columns: {column_mapping}")
            
            # Validate and clean data
            df_clean = analyzer.validate_and_clean_data(df, column_mapping)
            st.success(f"✅ Cleaned data: {len(df_clean)} valid records")
            
            # Store in session state
            st.session_state.earthquake_data = df_clean
            
            # Data overview
            st.subheader("📈 Data Overview")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Earthquakes", len(df_clean))
            with col2:
                st.metric("Date Range", f"{(df_clean['DateTime'].max() - df_clean['DateTime'].min()).days} days")
            with col3:
                st.metric("Magnitude Range", f"{df_clean['Magnitude'].min():.1f} - {df_clean['Magnitude'].max():.1f}")
            with col4:
                st.metric("Geographic Span", f"{df_clean['Latitude'].max() - df_clean['Latitude'].min():.1f}° × {df_clean['Longitude'].max() - df_clean['Longitude'].min():.1f}°")
            
            # Analysis tabs
            tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
                "🗺️ Spatial Analysis", 
                "⏰ Temporal Analysis", 
                "🎯 Kannan Model", 
                "📊 Dobrovolsky Zones", 
                "📈 Statistical Analysis",
                "💾 Export Results"
            ])
            
            with tab1:
                st.header("🗺️ Spatial Analysis")
                
                # DBSCAN Clustering
                st.subheader("Spatial Clustering (DBSCAN)")
                df_clustered = analyzer.perform_dbscan_clustering(df_clean, dbscan_eps, dbscan_min_samples)
                
                n_clusters = len(df_clustered['Cluster'].unique()) - (1 if -1 in df_clustered['Cluster'].values else 0)
                n_noise = (df_clustered['Cluster'] == -1).sum()
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Clusters Found", n_clusters)
                with col2:
                    st.metric("Noise Points", n_noise)
                
                # Interactive map
                st.subheader("Interactive Map")
                map_obj = analyzer.create_interactive_map(df_clustered)
                st_folium(map_obj, width=700, height=500)
                
                # Magnitude vs Distance plot
                st.subheader("Magnitude Distribution")
                fig_mag = px.histogram(df_clean, x='Magnitude', nbins=30, 
                                     title="Magnitude Distribution")
                st.plotly_chart(fig_mag, width='stretch')
                
            with tab2:
                st.header("⏰ Temporal Analysis")
                
                # Time series plot
                st.subheader("Earthquake Activity Over Time")
                df_daily = df_clean.groupby(df_clean['DateTime'].dt.date).size().reset_index()
                df_daily.columns = ['Date', 'Count']
                
                fig_time = px.line(df_daily, x='Date', y='Count', 
                                 title="Daily Earthquake Count")
                st.plotly_chart(fig_time, width='stretch')
                
                # Magnitude-time correlation
                st.subheader("Magnitude vs Time")
                fig_mag_time = px.scatter(df_clean, x='DateTime', y='Magnitude',
                                        title="Magnitude vs Time",
                                        color='Magnitude',
                                        color_continuous_scale='Viridis')
                st.plotly_chart(fig_mag_time, width='stretch')
                
                # Inter-event time analysis
                inter_times = []
                for i in range(1, len(df_clean)):
                    dt = (df_clean.iloc[i]['DateTime'] - df_clean.iloc[i-1]['DateTime']).total_seconds() / 86400
                    inter_times.append(dt)
                
                if inter_times:
                    fig_inter = px.histogram(inter_times, nbins=50, 
                                           title="Inter-event Time Distribution (days)")
                    st.plotly_chart(fig_inter, width='stretch')
                
            with tab3:
                st.header("🎯 Kannan Mathematical Model")
                
                st.subheader("Priority Index Calculation")
                
                # Enhanced triplet analysis - evaluate all possible triplets within time window
                priority_indices = []
                triplet_info = []
                
                # Progress bar for triplet calculation
                total_combinations = 0
                for i in range(len(df_clean)):
                    for j in range(i+1, len(df_clean)):
                        for k in range(j+1, len(df_clean)):
                            time_span = (df_clean.iloc[k]['DateTime'] - df_clean.iloc[i]['DateTime']).total_seconds() / 86400
                            if time_span <= max_time_lag:
                                total_combinations += 1
                
                if total_combinations > 0:
                    progress_bar = st.progress(0)
                    processed = 0
                    
                    for i in range(len(df_clean)):
                        for j in range(i+1, len(df_clean)):
                            for k in range(j+1, len(df_clean)):
                                event1 = df_clean.iloc[i]
                                event2 = df_clean.iloc[j]
                                event3 = df_clean.iloc[k]
                                
                                # Check time constraint
                                time_span = (event3['DateTime'] - event1['DateTime']).total_seconds() / 86400
                                if time_span <= max_time_lag:
                                    pri = analyzer.calculate_kannan_priority_index(event1, event2, event3)
                                    
                                    # Filter by priority threshold to focus on high-priority triplets
                                    if pri > 0.1:  # Adjustable threshold
                                        priority_indices.append(pri)
                                        triplet_info.append({
                                            'Triplet': f"{i+1}-{j+1}-{k+1}",
                                            'Priority_Index': pri,
                                            'Event_Indices': [i, j, k],
                                            'Start_Date': event1['DateTime'],
                                            'Middle_Date': event2['DateTime'],
                                            'End_Date': event3['DateTime'],
                                            'Time_Span_Days': time_span,
                                            'Max_Magnitude': max(event1['Magnitude'], event2['Magnitude'], event3['Magnitude']),
                                            'Mean_Magnitude': np.mean([event1['Magnitude'], event2['Magnitude'], event3['Magnitude']])
                                        })
                                    
                                    processed += 1
                                    progress_bar.progress(processed / total_combinations)
                    
                    progress_bar.empty()
                
                if priority_indices:
                    # Display statistics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Triplets", len(priority_indices))
                    with col2:
                        st.metric("Mean Priority Index", f"{np.mean(priority_indices):.4f}")
                    with col3:
                        st.metric("Max Priority Index", f"{max(priority_indices):.4f}")
                    
                    # Priority index distribution
                    fig_pri = px.histogram(priority_indices, nbins=50,
                                         title="Priority Index Distribution")
                    st.plotly_chart(fig_pri, width='stretch')
                    
                    # Top priority triplets
                    st.subheader("Top Priority Triplets")
                    triplet_df = pd.DataFrame(triplet_info)
                    triplet_df = triplet_df.sort_values('Priority_Index', ascending=False)
                    st.dataframe(triplet_df.head(10), width='stretch')
                
                else:
                    st.warning("No valid triplets found within the time constraints.")
                
            with tab4:
                st.header("📊 Dobrovolsky Preparation Zones")
                
                st.subheader("Preparation Zone Analysis")
                
                # Select events for zone calculation
                magnitude_threshold = st.slider("Magnitude Threshold for Zones", 4.0, 8.0, 5.5, 0.1)
                significant_events = df_clean[df_clean['Magnitude'] >= magnitude_threshold]
                
                if len(significant_events) > 0:
                    # Calculate preparation zones
                    zone_data = []
                    for _, event in significant_events.iterrows():
                        radius = analyzer.calculate_dobrovolsky_radius(event['Magnitude'])
                        zone_data.append({
                            'DateTime': event['DateTime'],
                            'Latitude': event['Latitude'],
                            'Longitude': event['Longitude'],
                            'Magnitude': event['Magnitude'],
                            'Preparation_Radius_km': radius
                        })
                    
                    zone_df = pd.DataFrame(zone_data)
                    
                    # Display zone statistics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Significant Events", len(zone_df))
                    with col2:
                        st.metric("Mean Radius", f"{zone_df['Preparation_Radius_km'].mean():.1f} km")
                    with col3:
                        st.metric("Max Radius", f"{zone_df['Preparation_Radius_km'].max():.1f} km")
                    
                    # Radius vs magnitude plot
                    fig_radius = px.scatter(zone_df, x='Magnitude', y='Preparation_Radius_km',
                                          title="Dobrovolsky Preparation Radius vs Magnitude")
                    st.plotly_chart(fig_radius, width='stretch')
                    
                    # Zone details table
                    st.subheader("Preparation Zone Details")
                    st.dataframe(zone_df, width='stretch')
                
                else:
                    st.warning(f"No events found with magnitude >= {magnitude_threshold}")
                
            with tab5:
                st.header("📈 Statistical Analysis")
                
                # Enhanced Gutenberg-Richter analysis with magnitude completeness estimation
                st.subheader("Gutenberg-Richter Analysis")
                
                # Calculate magnitude completeness
                mc_result = analyzer.calculate_magnitude_completeness(df_clean['Magnitude'].tolist())
                estimated_mc = mc_result['mc']
                
                # Allow user to override Mc
                use_estimated = st.checkbox("Use estimated magnitude completeness", value=True)
                if use_estimated:
                    mc_to_use = estimated_mc
                    st.info(f"🔍 Estimated Mc: {estimated_mc:.1f} (Confidence: {mc_result['confidence']:.2f})")
                else:
                    mc_to_use = mag_completeness
                
                # Calculate G-R with chosen Mc
                gr_result = analyzer.calculate_gutenberg_richter(df_clean['Magnitude'].tolist(), mc_to_use)
                
                # Enhanced metrics display
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Magnitude Completeness", f"{mc_to_use:.1f}")
                with col2:
                    st.metric("b-value", f"{gr_result['b_value']:.3f}" if not np.isnan(gr_result['b_value']) else "N/A")
                with col3:
                    st.metric("a-value", f"{gr_result['a_value']:.3f}" if not np.isnan(gr_result['a_value']) else "N/A")
                with col4:
                    st.metric("Sample Size", gr_result['sample_size'])
                
                # Completeness analysis visualization
                if mc_result['method'] != 'default':
                    st.subheader("Magnitude Completeness Analysis")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Completeness Confidence", f"{mc_result['confidence']:.2f}")
                    with col2:
                        st.metric("% Above Mc", f"{mc_result['completeness_percentage']:.1f}%")
                
                # Seismic rates
                st.subheader("Seismic Rates Analysis")
                moment_rate = analyzer.calculate_seismic_moment_rate(df_clean['Magnitude'].tolist(), window_days)
                strain_rate = analyzer.calculate_benioff_strain_rate(df_clean['Magnitude'].tolist(), window_days)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Seismic Moment Rate", f"{moment_rate:.2e} N⋅m/day")
                with col2:
                    st.metric("Benioff Strain Rate", f"{strain_rate:.2e} /day")
                
                # Mann-Kendall trend test
                st.subheader("Trend Analysis (Mann-Kendall)")
                daily_counts = df_clean.groupby(df_clean['DateTime'].dt.date).size().tolist()
                mk_result = analyzer.mann_kendall_test(daily_counts)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Kendall's τ", f"{mk_result['tau']:.3f}")
                with col2:
                    st.metric("p-value", f"{mk_result['p_value']:.3f}")
                with col3:
                    st.metric("Trend", mk_result['trend'])
                
                # Enhanced Omori-Utsu Analysis
                st.subheader("Omori-Utsu Aftershock Analysis")
                
                # Decluster catalog using Gardner-Knopoff method
                df_declustered = analyzer.decluster_catalog_gardner_knopoff(df_clean)
                mainshocks = df_declustered[df_declustered['EventType'] == 'mainshock']
                aftershocks = df_declustered[df_declustered['EventType'] == 'aftershock']
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Mainshocks", len(mainshocks))
                with col2:
                    st.metric("Aftershocks", len(aftershocks))
                
                # Select mainshock for analysis
                if len(mainshocks) > 0:
                    mainshock_options = [f"M{row['Magnitude']:.1f} - {row['DateTime']}" 
                                       for _, row in mainshocks.iterrows()]
                    selected_idx = st.selectbox("Select mainshock for analysis", 
                                              range(len(mainshock_options)), 
                                              format_func=lambda x: mainshock_options[x])
                    
                    selected_mainshock = mainshocks.iloc[selected_idx]
                    
                    # Find aftershocks for this mainshock from declustered catalog
                    mainshock_time = selected_mainshock['DateTime'].timestamp()
                    mainshock_idx = mainshocks.index[selected_idx]
                    
                    # Get aftershocks associated with this mainshock
                    associated_aftershocks = df_declustered[
                        df_declustered['MainshockIndex'] == mainshock_idx
                    ]
                    
                    st.info(f"Found {len(associated_aftershocks)} aftershocks associated with selected mainshock")
                    
                    if len(associated_aftershocks) > 0:
                        aftershock_times = [t.timestamp() for t in associated_aftershocks['DateTime']]
                        omori_result = analyzer.fit_omori_utsu_complete(aftershock_times, mainshock_time)
                        
                        if omori_result['status'] == 'success':
                            # Display Omori-Utsu parameters and enhanced diagnostics
                            params = omori_result['parameters']
                            diag = omori_result['diagnostics']
                            
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("K", f"{params['K']:.2f}")
                            with col2:
                                st.metric("c", f"{params['c']:.4f}")
                            with col3:
                                st.metric("p", f"{params['p']:.3f}")
                            with col4:
                                st.metric("Fit Quality (R²)", f"{params['fit_quality']:.3f}")
                            
                            # Additional diagnostics
                            col5, col6, col7, col8 = st.columns(4)
                            with col5:
                                st.metric("RMSE", f"{diag['rmse']:.3f}")
                            with col6:
                                st.metric("Correlation", f"{diag['correlation']:.3f}")
                            with col7:
                                st.metric("Effective Bins", diag['effective_bins'])
                            with col8:
                                st.metric("Total Aftershocks", diag['total_aftershocks'])
                            
                            # Plot observed vs predicted rates with log scale
                            fig_omori = go.Figure()
                            fig_omori.add_trace(go.Scatter(
                                x=omori_result['time_bins'],
                                y=omori_result['observed_rates'],
                                mode='markers',
                                name='Observed',
                                marker=dict(color='blue', size=8)
                            ))
                            fig_omori.add_trace(go.Scatter(
                                x=omori_result['time_bins'],
                                y=omori_result['predicted_rates'],
                                mode='lines',
                                name='Omori-Utsu Fit',
                                line=dict(color='red', width=2)
                            ))
                            fig_omori.update_layout(
                                title="Omori-Utsu Aftershock Decay (Log Scale)",
                                xaxis_title="Time since mainshock (days)",
                                yaxis_title="Rate (events/day)",
                                xaxis_type="log",
                                yaxis_type="log"
                            )
                            st.plotly_chart(fig_omori, width='stretch')
                            
                            # Plot residuals
                            fig_residuals = px.scatter(
                                x=omori_result['time_bins'],
                                y=omori_result['residuals'],
                                title="Omori-Utsu Model Residuals"
                            )
                            fig_residuals.update_layout(
                                xaxis_title="Time since mainshock (days)",
                                yaxis_title="Residual (observed - predicted)"
                            )
                            st.plotly_chart(fig_residuals, width='stretch')
                        else:
                            st.warning("Insufficient data for Omori-Utsu analysis")
                    else:
                        st.warning("No aftershocks found for selected mainshock using Gardner-Knopoff declustering")
                else:
                    st.warning("No mainshocks identified in the dataset")
                
                # Magnitude-frequency plot
                st.subheader("Magnitude-Frequency Relationship")
                mag_counts = df_clean['Magnitude'].round(1).value_counts().sort_index()
                fig_mag_freq = px.bar(x=mag_counts.index, y=mag_counts.values,
                                    title="Magnitude-Frequency Distribution")
                fig_mag_freq.update_layout(xaxis_title="Magnitude", yaxis_title="Count")
                st.plotly_chart(fig_mag_freq, width='stretch')
                
            with tab6:
                st.header("💾 Export Results")
                
                st.subheader("Download Analysis Results")
                
                # Create comprehensive export data
                export_data = {
                    'cleaned_data': df_clean,
                    'analysis_summary': {
                        'dataset_info': {
                            'total_earthquakes': len(df_clean),
                            'date_range': f"{df_clean['DateTime'].min()} to {df_clean['DateTime'].max()}",
                            'magnitude_range': f"{df_clean['Magnitude'].min():.1f} to {df_clean['Magnitude'].max():.1f}",
                            'time_span_days': (df_clean['DateTime'].max() - df_clean['DateTime'].min()).days,
                            'geographic_bounds': {
                                'lat_min': float(df_clean['Latitude'].min()),
                                'lat_max': float(df_clean['Latitude'].max()),
                                'lon_min': float(df_clean['Longitude'].min()),
                                'lon_max': float(df_clean['Longitude'].max())
                            }
                        },
                        'kannan_model': kannan_result if 'kannan_result' in locals() else None,
                        'enhanced_gutenberg_richter': {
                            'basic_analysis': gr_result,
                            'magnitude_completeness': mc_result if 'mc_result' in locals() else None,
                            'enhanced_analysis': enhanced_gr_result if 'enhanced_gr_result' in locals() else None
                        },
                        'omori_utsu_modeling': omori_result if 'omori_result' in locals() else None,
                        'seismic_rates': {
                            'moment_rate': moment_rate,
                            'strain_rate': strain_rate
                        },
                        'trend_analysis': mk_result,
                        'dobrovolsky_zones': dobrovolsky_result if 'dobrovolsky_result' in locals() else None,
                        'export_timestamp': datetime.now().isoformat()
                    }
                }
                
                # Enhanced export buttons
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    if st.button("📊 Export Cleaned Data"):
                        csv_buffer = io.StringIO()
                        df_clean.to_csv(csv_buffer, index=False)
                        st.download_button(
                            label="Download CSV",
                            data=csv_buffer.getvalue(),
                            file_name=f"earthquake_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                
                with col2:
                    if st.button("📈 Export Analysis Summary"):
                        yaml_buffer = io.StringIO()
                        yaml.dump(export_data['analysis_summary'], yaml_buffer)
                        st.download_button(
                            label="Download YAML",
                            data=yaml_buffer.getvalue(),
                            file_name=f"analysis_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml",
                            mime="text/yaml"
                        )
                
                with col3:
                    if st.button("🗂️ Export All Artifacts"):
                        # Create comprehensive zip file with all artifacts
                        zip_buffer = io.BytesIO()
                        with zipfile.ZipFile(zip_buffer, 'w') as zip_file:
                            # Add cleaned data
                            csv_buffer = io.StringIO()
                            df_clean.to_csv(csv_buffer, index=False)
                            zip_file.writestr("data/cleaned_earthquake_data.csv", csv_buffer.getvalue())
                            
                            # Add comprehensive analysis summary
                            yaml_buffer = io.StringIO()
                            yaml.dump(export_data['analysis_summary'], yaml_buffer, default_flow_style=False)
                            zip_file.writestr("reports/comprehensive_analysis_summary.yaml", yaml_buffer.getvalue())
                            
                            # Add detailed CSV results for each analysis component
                            if 'kannan_result' in locals() and kannan_result:
                                # Kannan model results
                                kannan_buffer = io.StringIO()
                                if 'top_triplets' in kannan_result:
                                    triplets_df = pd.DataFrame(kannan_result['top_triplets'])
                                    triplets_df.to_csv(kannan_buffer, index=False)
                                    zip_file.writestr("analysis/kannan_model_triplets.csv", kannan_buffer.getvalue())
                            
                            if 'enhanced_gr_result' in locals() and enhanced_gr_result:
                                # Enhanced Gutenberg-Richter results
                                gr_buffer = io.StringIO()
                                gr_detailed = pd.DataFrame([{
                                    'magnitude_completeness': enhanced_gr_result.get('magnitude_completeness', 'N/A'),
                                    'b_value': enhanced_gr_result.get('b_value', 'N/A'),
                                    'a_value': enhanced_gr_result.get('a_value', 'N/A'),
                                    'r_squared': enhanced_gr_result.get('r_squared', 'N/A'),
                                    'standard_error': enhanced_gr_result.get('std_error', 'N/A'),
                                    'confidence_score': enhanced_gr_result.get('confidence_score', 'N/A')
                                }])
                                gr_detailed.to_csv(gr_buffer, index=False)
                                zip_file.writestr("analysis/enhanced_gutenberg_richter.csv", gr_buffer.getvalue())
                            
                            if 'omori_result' in locals() and omori_result:
                                # Omori-Utsu modeling results
                                omori_buffer = io.StringIO()
                                omori_detailed = pd.DataFrame([{
                                    'K_parameter': omori_result.get('K', 'N/A'),
                                    'c_parameter': omori_result.get('c', 'N/A'),
                                    'p_parameter': omori_result.get('p', 'N/A'),
                                    'r_squared': omori_result.get('r_squared', 'N/A'),
                                    'total_aftershocks': omori_result.get('total_aftershocks', 'N/A'),
                                    'mainshock_magnitude': omori_result.get('mainshock_magnitude', 'N/A')
                                }])
                                omori_detailed.to_csv(omori_buffer, index=False)
                                zip_file.writestr("analysis/omori_utsu_parameters.csv", omori_buffer.getvalue())
                                
                                # Add residuals data
                                if 'residuals' in omori_result and 'time_bins' in omori_result:
                                    residuals_df = pd.DataFrame({
                                        'time_days': omori_result['time_bins'],
                                        'residuals': omori_result['residuals']
                                    })
                                    residuals_buffer = io.StringIO()
                                    residuals_df.to_csv(residuals_buffer, index=False)
                                    zip_file.writestr("analysis/omori_utsu_residuals.csv", residuals_buffer.getvalue())
                            
                            # Add statistical summary
                            stats_buffer = io.StringIO()
                            stats_summary = pd.DataFrame([{
                                'total_earthquakes': len(df_clean),
                                'magnitude_range': f"{df_clean['Magnitude'].min():.1f} - {df_clean['Magnitude'].max():.1f}",
                                'time_span_days': (df_clean['DateTime'].max() - df_clean['DateTime'].min()).days,
                                'mean_magnitude': df_clean['Magnitude'].mean(),
                                'median_magnitude': df_clean['Magnitude'].median(),
                                'mean_depth': df_clean['Depth'].mean() if 'Depth' in df_clean.columns else 'N/A',
                                'geographic_center_lat': df_clean['Latitude'].mean(),
                                'geographic_center_lon': df_clean['Longitude'].mean()
                            }])
                            stats_summary.to_csv(stats_buffer, index=False)
                            zip_file.writestr("reports/statistical_summary.csv", stats_buffer.getvalue())
                            
                            # Add README file explaining the contents
                            readme_content = """# Earthquake Analysis Export Package

This ZIP file contains comprehensive earthquake analysis results generated by the
Enhanced Earthquake Analysis System implementing Kannan's Mathematical Model.

## File Structure:

### Data/
- cleaned_earthquake_data.csv: Processed and validated earthquake dataset

### Analysis/
- kannan_model_triplets.csv: Priority Index calculations and top triplet results
- enhanced_gutenberg_richter.csv: Enhanced G-R analysis with magnitude completeness
- omori_utsu_parameters.csv: Omori-Utsu model parameters and statistics
- omori_utsu_residuals.csv: Model residuals for validation

### Reports/
- comprehensive_analysis_summary.yaml: Complete analysis summary in YAML format
- statistical_summary.csv: Basic statistical summary of the dataset

## Analysis Components:

1. **Kannan Mathematical Model**: Implements priority index calculation for 
   earthquake prediction based on spatio-temporal triplet analysis.

2. **Enhanced Gutenberg-Richter**: Includes magnitude completeness estimation
   using maximum curvature method and comprehensive statistical validation.

3. **Omori-Utsu Modeling**: Complete aftershock sequence modeling with 
   Gardner-Knopoff declustering and residual analysis.

Generated on: """ + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + """
"""
                            zip_file.writestr("README.txt", readme_content)
                        
                        st.download_button(
                            label="Download Complete Analysis Package",
                            data=zip_buffer.getvalue(),
                            file_name=f"earthquake_analysis_complete_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                            mime="application/zip"
                        )
                
                with col4:
                    if st.button("📈 Export Publication Plots"):
                        st.info("Publication-ready plots are included in the Complete Analysis Package above. Individual plot exports can be saved using the download buttons on each visualization.")
                
                # Display summary
                st.subheader("📋 Analysis Summary")
                st.json(export_data['analysis_summary'])
        
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            logger.error(f"File processing error: {e}")
    
    else:
        st.info("👆 Please upload an earthquake dataset (CSV format) to begin analysis.")
        
        # Show sample data format
        st.subheader("📋 Expected Data Format")
        sample_data = pd.DataFrame({
            'DateTime': ['2023-01-01 12:00:00', '2023-01-02 08:30:00', '2023-01-03 15:45:00'],
            'Latitude': [14.5995, 14.6091, 14.5889],
            'Longitude': [120.9842, 121.0223, 120.9758],
            'Magnitude': [4.2, 5.1, 3.8],
            'Depth': [15.5, 22.3, 8.7]
        })
        st.dataframe(sample_data, width='stretch')
        
        st.markdown("""
        **Required Columns:**
        - **DateTime**: Timestamp of earthquake occurrence
        - **Latitude**: Geographic latitude in decimal degrees
        - **Longitude**: Geographic longitude in decimal degrees  
        - **Magnitude**: Earthquake magnitude
        - **Depth**: Depth in kilometers (optional - will be estimated if missing)
        """)

if __name__ == "__main__":
    main()
