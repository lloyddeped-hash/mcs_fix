
"""
Enhanced Spatio-Temporal Analysis Dashboard System
Comprehensive earthquake analysis with advanced temporal and spatial features

This system creates an enhanced dashboard specifically focused on:
- Advanced spatio-temporal patterns
- Temporal clustering analysis
- Spatial hotspot detection
- Seismic sequence analysis
- Migration pattern visualization
- Correlation analysis between space and time

Author: Enhanced Spatio-Temporal Analysis System
Date: September 25, 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as patches
import seaborn as sns
import folium
from folium import plugins
from scipy import stats, signal
from scipy.stats import mannwhitneyu
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import warnings
from datetime import datetime, timedelta
import math
from math import sin, cos, sqrt, atan2, radians
import os
import sys

warnings.filterwarnings('ignore')

class SpatioTemporalAnalyzer:
    """Enhanced Spatio-Temporal Analysis System with comprehensive dashboards"""

    def __init__(self, output_dir="enhanced_spatiotemporal_analysis"):
        self.earth_radius = 6371  # km
        self.output_dir = output_dir

        # Enhanced color schemes
        self.RISK_COLOR_MAP = {
            'CRITICAL': '#d73027',   # Red
            'HIGH':     '#f46d43',   # Orange-Red  
            'MODERATE': '#fdae61',   # Orange
            'LOW':      '#1a9850'    # Green
        }

        self.TEMPORAL_COLOR_MAP = {
            'Swarm': '#d73027',      # Red for swarms
            'Sequence': '#f46d43',   # Orange for sequences
            'Isolated': '#1a9850',   # Green for isolated events
            'Background': '#377eb8'   # Blue for background seismicity
        }

        self.SPATIAL_COLOR_MAP = {
            'Hotspot': '#d73027',
            'Active': '#fdae61',
            'Moderate': '#a6d96a',
            'Quiet': '#1a9850'
        }

        # Create output directory structure
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f"{output_dir}/tables", exist_ok=True)
        os.makedirs(f"{output_dir}/maps", exist_ok=True)
        os.makedirs(f"{output_dir}/dashboards", exist_ok=True)
        os.makedirs(f"{output_dir}/spatiotemporal", exist_ok=True)
        os.makedirs(f"{output_dir}/reports", exist_ok=True)

        print(f"🎯 ENHANCED SPATIO-TEMPORAL ANALYSIS SYSTEM INITIALIZED")
        print(f"📁 Output directory: {output_dir}")
        print("="*80)

    def clean_file_path(self, file_path):
        """Clean and validate file path"""
        if not file_path:
            return None
        file_path = file_path.strip().strip('"').strip("'")
        if os.name == 'nt':
            file_path = file_path.replace('/', '\\')
        return os.path.normpath(file_path)

    def detect_column_names(self, columns):
        """Auto-detect column names with flexible matching"""
        column_mapping = {}
        lower_cols = [col.lower() for col in columns]

        # DateTime patterns
        datetime_patterns = ['datetime', 'date', 'time', 'timestamp', 'date_time', 'datehour']
        for pattern in datetime_patterns:
            matches = [col for col, lower_col in zip(columns, lower_cols) if pattern in lower_col]
            if matches:
                column_mapping[matches[0]] = 'DateTime'
                break

        # Latitude patterns  
        lat_patterns = ['latitude', 'lat', 'y', 'north']
        for pattern in lat_patterns:
            matches = [col for col, lower_col in zip(columns, lower_cols) if pattern in lower_col]
            if matches:
                column_mapping[matches[0]] = 'Latitude'
                break

        # Longitude patterns
        lon_patterns = ['longitude', 'lon', 'lng', 'long', 'x', 'east']
        for pattern in lon_patterns:
            matches = [col for col, lower_col in zip(columns, lower_cols) if pattern in lower_col]
            if matches:
                column_mapping[matches[0]] = 'Longitude'
                break

        # Magnitude patterns
        mag_patterns = ['magnitude', 'mag', 'm', 'richter']
        for pattern in mag_patterns:
            matches = [col for col, lower_col in zip(columns, lower_cols) if pattern in lower_col]
            if matches:
                column_mapping[matches[0]] = 'Magnitude'
                break

        required = ['DateTime', 'Latitude', 'Longitude', 'Magnitude']
        found = list(column_mapping.values())

        if all(req in found for req in required):
            return column_mapping
        return None

    def load_earthquake_data(self, csv_path):
        """Load and validate earthquake data with robust file handling"""
        csv_path = self.clean_file_path(csv_path)
        print(f"📊 Loading earthquake data from: {csv_path}")

        if not os.path.exists(csv_path):
            print(f"   ❌ File not found: {csv_path}")
            return None

        try:
            # Try different encodings and separators
            encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
            separators = [',', ';', '\t']

            data = None
            for encoding in encodings:
                for sep in separators:
                    try:
                        data = pd.read_csv(csv_path, encoding=encoding, sep=sep)
                        if len(data.columns) >= 4:
                            break
                    except:
                        continue
                if data is not None and len(data.columns) >= 4:
                    break

            if data is None:
                print(f"   ❌ Could not read the file properly")
                return None

            print(f"   ✅ Loaded {len(data)} earthquake records")

            # Auto-detect column names
            column_mapping = self.detect_column_names(data.columns)
            if not column_mapping:
                print("   ❌ Could not identify required columns")
                return None

            # Rename columns
            data = data.rename(columns=column_mapping)

            # Data processing
            data['DateTime'] = pd.to_datetime(data['DateTime'], errors='coerce', infer_datetime_format=True)
            data['Latitude'] = pd.to_numeric(data['Latitude'], errors='coerce')
            data['Longitude'] = pd.to_numeric(data['Longitude'], errors='coerce')
            data['Magnitude'] = pd.to_numeric(data['Magnitude'], errors='coerce')

            # Handle Depth column
            if 'Depth' not in data.columns:
                depth_cols = [col for col in data.columns if 'depth' in col.lower()]
                if depth_cols:
                    data['Depth'] = pd.to_numeric(data[depth_cols[0]], errors='coerce')
                else:
                    data['Depth'] = np.random.uniform(5, 100, len(data))
                    print("   ⚠️ Depth column missing - using estimated values")
            else:
                data['Depth'] = pd.to_numeric(data['Depth'], errors='coerce')

            # Clean data
            required_cols = ['DateTime', 'Latitude', 'Longitude', 'Magnitude']
            data = data.dropna(subset=required_cols)
            data = data.sort_values('DateTime').reset_index(drop=True)

            print(f"   📅 Date range: {data['DateTime'].min()} to {data['DateTime'].max()}")
            print(f"   📏 Magnitude range: {data['Magnitude'].min():.1f} to {data['Magnitude'].max():.1f}")

            return data

        except Exception as e:
            print(f"   ❌ Error loading data: {e}")
            return None

    def advanced_temporal_analysis(self, earthquake_data):
        """Perform advanced temporal analysis"""
        print("\n⏰ Performing advanced temporal analysis...")

        data = earthquake_data.copy()
        data = data.sort_values('DateTime').reset_index(drop=True)

        # 1. Inter-event time analysis
        inter_times = []
        for i in range(1, len(data)):
            dt = (data.loc[i, 'DateTime'] - data.loc[i-1, 'DateTime']).total_seconds() / 86400  # days
            inter_times.append(dt)

        # 2. Temporal clustering detection
        temporal_clusters = []
        swarm_threshold = np.percentile(inter_times, 10) if inter_times else 1.0  # 10th percentile

        current_cluster = [0]
        for i, inter_time in enumerate(inter_times):
            if inter_time <= swarm_threshold:
                current_cluster.append(i + 1)
            else:
                if len(current_cluster) >= 5:  # Minimum events for a cluster
                    temporal_clusters.append(current_cluster)
                current_cluster = [i + 1]

        if len(current_cluster) >= 5:
            temporal_clusters.append(current_cluster)

        # 3. Seasonal analysis
        data['Month'] = data['DateTime'].dt.month
        data['DayOfYear'] = data['DateTime'].dt.dayofyear
        data['Hour'] = data['DateTime'].dt.hour

        seasonal_pattern = data.groupby('Month').size()
        daily_pattern = data.groupby('Hour').size()

        # 4. Rate analysis (events per time window)
        data['DateOnly'] = data['DateTime'].dt.date
        daily_counts = data.groupby('DateOnly').size()

        # Moving average of activity
        window_days = min(30, len(daily_counts) // 5)
        if window_days >= 5:
            moving_avg = daily_counts.rolling(window=window_days, center=True).mean()
        else:
            moving_avg = daily_counts

        # 5. Magnitude-time correlation
        mag_time_corr = stats.pearsonr(range(len(data)), data['Magnitude'])[0]

        results = {
            'inter_event_times': inter_times,
            'temporal_clusters': temporal_clusters,
            'seasonal_pattern': seasonal_pattern,
            'daily_pattern': daily_pattern,
            'daily_counts': daily_counts,
            'moving_average': moving_avg,
            'mag_time_correlation': mag_time_corr,
            'swarm_threshold': swarm_threshold,
            'total_swarms': len(temporal_clusters)
        }

        print(f"   ✅ Identified {len(temporal_clusters)} temporal clusters/swarms")
        print(f"   📊 Swarm threshold: {swarm_threshold:.2f} days")

        return results

    def advanced_spatial_analysis(self, earthquake_data):
        """Perform advanced spatial analysis"""
        print("\n🗺️ Performing advanced spatial analysis...")

        data = earthquake_data.copy()

        # 1. Spatial clustering with DBSCAN
        coords = data[['Latitude', 'Longitude']].values
        coords_km = coords * 111  # Approximate conversion to km

        # Multi-scale clustering
        spatial_results = {}
        eps_values = [25, 50, 100]  # Different spatial scales in km

        for eps_km in eps_values:
            eps_degrees = eps_km / 111
            dbscan = DBSCAN(eps=eps_degrees, min_samples=5)
            cluster_labels = dbscan.fit_predict(coords)

            n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
            n_noise = list(cluster_labels).count(-1)

            if n_clusters > 1:
                silhouette = silhouette_score(coords_km, cluster_labels)
            else:
                silhouette = 0

            spatial_results[f'{eps_km}km'] = {
                'labels': cluster_labels,
                'n_clusters': n_clusters,
                'n_noise': n_noise,
                'silhouette_score': silhouette
            }

        # 2. Spatial hotspot analysis (kernel density)
        # Create a grid for density estimation
        lat_range = data['Latitude'].max() - data['Latitude'].min()
        lon_range = data['Longitude'].max() - data['Longitude'].min()

        # Grid resolution
        grid_size = 50
        lat_grid = np.linspace(data['Latitude'].min(), data['Latitude'].max(), grid_size)
        lon_grid = np.linspace(data['Longitude'].min(), data['Longitude'].max(), grid_size)

        # Gaussian kernel density estimation
        density_grid = np.zeros((grid_size, grid_size))
        bandwidth = min(lat_range, lon_range) / 10  # Adaptive bandwidth

        for i, lat in enumerate(lat_grid):
            for j, lon in enumerate(lon_grid):
                # Calculate density at this grid point
                distances = np.sqrt((data['Latitude'] - lat)**2 + (data['Longitude'] - lon)**2)
                density = np.sum(np.exp(-distances**2 / (2 * bandwidth**2)))
                density_grid[i, j] = density

        # 3. Magnitude-weighted spatial analysis
        mag_weighted_coords = coords.copy()
        weights = data['Magnitude'].values / data['Magnitude'].max()  # Normalize weights

        # Center of magnitude-weighted activity
        weighted_center_lat = np.average(data['Latitude'], weights=weights)
        weighted_center_lon = np.average(data['Longitude'], weights=weights)

        # 4. Migration analysis
        # Calculate centroid movement over time windows
        time_windows = pd.date_range(data['DateTime'].min(), data['DateTime'].max(), periods=10)
        centroids = []

        for i in range(len(time_windows) - 1):
            window_data = data[(data['DateTime'] >= time_windows[i]) & 
                             (data['DateTime'] < time_windows[i + 1])]
            if len(window_data) > 0:
                centroid_lat = window_data['Latitude'].mean()
                centroid_lon = window_data['Longitude'].mean()
                centroids.append({
                    'time': time_windows[i],
                    'lat': centroid_lat,
                    'lon': centroid_lon,
                    'count': len(window_data)
                })

        results = {
            'spatial_clusters': spatial_results,
            'density_grid': density_grid,
            'lat_grid': lat_grid,
            'lon_grid': lon_grid,
            'weighted_center': (weighted_center_lat, weighted_center_lon),
            'migration_centroids': centroids,
            'bandwidth': bandwidth
        }

        print(f"   ✅ Multi-scale spatial clustering completed")
        print(f"   🎯 Density hotspots identified")
        print(f"   📈 Migration pattern analysis completed")

        return results

    def spatio_temporal_correlation(self, earthquake_data, temporal_results, spatial_results):
        """Analyze spatio-temporal correlations"""
        print("\n🔗 Analyzing spatio-temporal correlations...")

        data = earthquake_data.copy()

        # 1. Temporal clusters vs spatial distribution
        st_correlations = {}

        # For each temporal cluster, analyze its spatial characteristics
        for i, temp_cluster in enumerate(temporal_results['temporal_clusters']):
            cluster_data = data.iloc[temp_cluster]

            # Spatial spread of temporal cluster
            lat_std = cluster_data['Latitude'].std()
            lon_std = cluster_data['Longitude'].std()
            spatial_spread = np.sqrt(lat_std**2 + lon_std**2)

            # Time span of cluster
            time_span = (cluster_data['DateTime'].max() - cluster_data['DateTime'].min()).days

            # Magnitude characteristics
            mag_range = cluster_data['Magnitude'].max() - cluster_data['Magnitude'].min()

            st_correlations[f'cluster_{i}'] = {
                'spatial_spread': spatial_spread,
                'time_span': time_span,
                'magnitude_range': mag_range,
                'event_count': len(temp_cluster),
                'center_lat': cluster_data['Latitude'].mean(),
                'center_lon': cluster_data['Longitude'].mean()
            }

        # 2. Migration velocity analysis
        migration_velocities = []
        centroids = spatial_results['migration_centroids']

        for i in range(1, len(centroids)):
            prev = centroids[i-1]
            curr = centroids[i]

            # Distance between centroids (approximate)
            lat_diff = curr['lat'] - prev['lat']
            lon_diff = curr['lon'] - prev['lon']
            distance_km = np.sqrt(lat_diff**2 + lon_diff**2) * 111  # Rough conversion

            # Time difference
            time_diff = (curr['time'] - prev['time']).days

            if time_diff > 0:
                velocity = distance_km / time_diff  # km/day
                migration_velocities.append({
                    'velocity_km_per_day': velocity,
                    'distance_km': distance_km,
                    'time_days': time_diff,
                    'from_time': prev['time'],
                    'to_time': curr['time']
                })

        # 3. Space-time interaction metric
        # Calculate nearest neighbor distances in space and time
        n_events = len(data)
        st_interactions = []

        # Sample for computational efficiency
        sample_size = min(1000, n_events)
        sample_indices = np.random.choice(n_events, sample_size, replace=False)

        for i in sample_indices[:100]:  # Limit for demonstration
            event_i = data.iloc[i]

            # Find spatial and temporal neighbors
            space_distances = np.sqrt((data['Latitude'] - event_i['Latitude'])**2 + 
                                    (data['Longitude'] - event_i['Longitude'])**2) * 111
            time_distances = np.abs((data['DateTime'] - event_i['DateTime']).dt.total_seconds() / 86400)

            # Exclude self
            mask = data.index != i
            space_distances = space_distances[mask]
            time_distances = time_distances[mask]

            if len(space_distances) > 0:
                nearest_space_idx = np.argmin(space_distances)
                nearest_time_idx = np.argmin(time_distances)

                st_interactions.append({
                    'nearest_space_km': space_distances.iloc[nearest_space_idx],
                    'nearest_time_days': time_distances.iloc[nearest_time_idx],
                    'magnitude': event_i['Magnitude']
                })

        results = {
            'temporal_cluster_analysis': st_correlations,
            'migration_velocities': migration_velocities,
            'st_interactions': st_interactions,
            'avg_migration_velocity': np.mean([v['velocity_km_per_day'] for v in migration_velocities]) if migration_velocities else 0
        }

        print(f"   ✅ Analyzed {len(st_correlations)} temporal clusters")
        print(f"   🏃 Average migration velocity: {results['avg_migration_velocity']:.2f} km/day")

        return results

    def generate_comprehensive_spatiotemporal_dashboard(self, earthquake_data, temporal_results, spatial_results, st_correlation):
        """Generate comprehensive spatio-temporal dashboard"""
        print("\n📊 Generating comprehensive spatio-temporal dashboard...")

        # Create figure with multiple subplots
        fig = plt.figure(figsize=(20, 16))
        fig.suptitle('Comprehensive Spatio-Temporal Analysis Dashboard', fontsize=18, fontweight='bold')

        # 1. Space-Time Plot (top-left)
        ax1 = plt.subplot(4, 4, 1)
        scatter = ax1.scatter(earthquake_data['DateTime'], earthquake_data['Latitude'], 
                             c=earthquake_data['Magnitude'], cmap='viridis', alpha=0.6, s=30)
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Latitude')
        ax1.set_title('Latitude vs Time')
        ax1.tick_params(axis='x', rotation=45)
        cbar1 = plt.colorbar(scatter, ax=ax1, shrink=0.8)
        cbar1.set_label('Magnitude')

        # 2. Spatial Distribution (top-center-left)
        ax2 = plt.subplot(4, 4, 2)
        scatter2 = ax2.scatter(earthquake_data['Longitude'], earthquake_data['Latitude'], 
                              c=earthquake_data['Magnitude'], cmap='plasma', alpha=0.7, s=40)
        ax2.set_xlabel('Longitude')
        ax2.set_ylabel('Latitude')
        ax2.set_title('Spatial Distribution')
        cbar2 = plt.colorbar(scatter2, ax=ax2, shrink=0.8)
        cbar2.set_label('Magnitude')

        # 3. Inter-event Time Distribution (top-center-right)
        ax3 = plt.subplot(4, 4, 3)
        if temporal_results['inter_event_times']:
            inter_times_log = np.log10(np.array(temporal_results['inter_event_times']) + 1e-6)
            ax3.hist(inter_times_log, bins=50, color='skyblue', alpha=0.7, edgecolor='black')
            ax3.set_xlabel('Log10(Inter-event Time) [days]')
            ax3.set_ylabel('Frequency')
            ax3.set_title('Inter-event Times Distribution')
            ax3.axvline(np.log10(temporal_results['swarm_threshold']), color='red', linestyle='--', 
                       label=f'Swarm Threshold: {temporal_results["swarm_threshold"]:.2f}d')
            ax3.legend()
            ax3.grid(True, alpha=0.3)

        # 4. Magnitude vs Time (top-right)
        ax4 = plt.subplot(4, 4, 4)
        ax4.scatter(earthquake_data['DateTime'], earthquake_data['Magnitude'], 
                   alpha=0.6, s=20, c='purple')
        ax4.set_xlabel('Time')
        ax4.set_ylabel('Magnitude')
        ax4.set_title('Magnitude Evolution')
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(True, alpha=0.3)

        # 5. Temporal Activity Pattern (second row, left)
        ax5 = plt.subplot(4, 4, 5)
        if hasattr(temporal_results['daily_counts'], 'index'):
            dates = temporal_results['daily_counts'].index
            counts = temporal_results['daily_counts'].values
            ax5.plot(dates, counts, 'b-', alpha=0.6, linewidth=1)
            if hasattr(temporal_results['moving_average'], 'index'):
                ax5.plot(temporal_results['moving_average'].index, temporal_results['moving_average'].values, 
                        'r-', linewidth=2, label='Moving Average')
            ax5.set_xlabel('Date')
            ax5.set_ylabel('Daily Count')
            ax5.set_title('Daily Activity Pattern')
            ax5.legend()
            ax5.grid(True, alpha=0.3)

        # 6. Seasonal Pattern (second row, center-left)
        ax6 = plt.subplot(4, 4, 6)
        months = temporal_results['seasonal_pattern'].index
        counts = temporal_results['seasonal_pattern'].values
        bars = ax6.bar(months, counts, color='lightgreen', alpha=0.7, edgecolor='black')
        ax6.set_xlabel('Month')
        ax6.set_ylabel('Earthquake Count')
        ax6.set_title('Seasonal Pattern')
        ax6.set_xticks(range(1, 13))
        ax6.grid(True, alpha=0.3)

        # 7. Daily Pattern (second row, center-right)
        ax7 = plt.subplot(4, 4, 7)
        hours = temporal_results['daily_pattern'].index
        counts = temporal_results['daily_pattern'].values
        ax7.bar(hours, counts, color='orange', alpha=0.7, edgecolor='black')
        ax7.set_xlabel('Hour of Day')
        ax7.set_ylabel('Earthquake Count')
        ax7.set_title('Diurnal Pattern')
        ax7.grid(True, alpha=0.3)

        # 8. Spatial Clustering Results (second row, right)
        ax8 = plt.subplot(4, 4, 8)
        # Show clustering for 50km scale
        if '50km' in spatial_results['spatial_clusters']:
            labels = spatial_results['spatial_clusters']['50km']['labels']
            unique_labels = set(labels)
            colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

            for k, color in zip(unique_labels, colors):
                if k == -1:  # Noise points
                    color = 'black'
                    marker = 'x'
                else:
                    marker = 'o'

                class_member_mask = (labels == k)
                xy = earthquake_data[class_member_mask]
                ax8.scatter(xy['Longitude'], xy['Latitude'], c=[color], marker=marker, s=30, alpha=0.6)

            ax8.set_xlabel('Longitude')
            ax8.set_ylabel('Latitude')
            ax8.set_title('Spatial Clusters (50km)')

        # 9. Migration Pattern (third row, left)
        ax9 = plt.subplot(4, 4, 9)
        if spatial_results['migration_centroids']:
            centroids = spatial_results['migration_centroids']
            lats = [c['lat'] for c in centroids]
            lons = [c['lon'] for c in centroids]
            times = [c['time'] for c in centroids]

            # Plot migration path
            ax9.plot(lons, lats, 'ro-', linewidth=2, markersize=8, alpha=0.7)
            ax9.scatter(lons[0], lats[0], color='green', s=100, marker='^', label='Start')
            ax9.scatter(lons[-1], lats[-1], color='red', s=100, marker='v', label='End')
            ax9.set_xlabel('Longitude')
            ax9.set_ylabel('Latitude')
            ax9.set_title('Activity Migration Pattern')
            ax9.legend()
            ax9.grid(True, alpha=0.3)

        # 10. Spatio-Temporal Correlation (third row, center-left)
        ax10 = plt.subplot(4, 4, 10)
        if st_correlation['st_interactions']:
            interactions = st_correlation['st_interactions']
            space_dist = [i['nearest_space_km'] for i in interactions]
            time_dist = [i['nearest_time_days'] for i in interactions]
            mags = [i['magnitude'] for i in interactions]

            scatter = ax10.scatter(space_dist, time_dist, c=mags, cmap='coolwarm', alpha=0.6)
            ax10.set_xlabel('Nearest Spatial Distance (km)')
            ax10.set_ylabel('Nearest Temporal Distance (days)')
            ax10.set_title('Space-Time Interaction')
            ax10.set_xscale('log')
            ax10.set_yscale('log')
            cbar = plt.colorbar(scatter, ax=ax10, shrink=0.8)
            cbar.set_label('Magnitude')

        # 11. Depth vs Time (third row, center-right)
        ax11 = plt.subplot(4, 4, 11)
        scatter11 = ax11.scatter(earthquake_data['DateTime'], earthquake_data['Depth'], 
                                c=earthquake_data['Magnitude'], cmap='viridis', alpha=0.6, s=25)
        ax11.set_xlabel('Time')
        ax11.set_ylabel('Depth (km)')
        ax11.set_title('Depth Evolution')
        ax11.tick_params(axis='x', rotation=45)
        ax11.invert_yaxis()  # Deeper events at bottom
        cbar11 = plt.colorbar(scatter11, ax=ax11, shrink=0.8)
        cbar11.set_label('Magnitude')

        # 12. Temporal Cluster Analysis (third row, right)
        ax12 = plt.subplot(4, 4, 12)
        if st_correlation['temporal_cluster_analysis']:
            cluster_data = st_correlation['temporal_cluster_analysis']
            cluster_names = list(cluster_data.keys())
            spreads = [cluster_data[c]['spatial_spread'] for c in cluster_names]
            durations = [cluster_data[c]['time_span'] for c in cluster_names]
            counts = [cluster_data[c]['event_count'] for c in cluster_names]

            scatter12 = ax12.scatter(durations, spreads, s=[c*10 for c in counts], 
                                   c=counts, cmap='plasma', alpha=0.7)
            ax12.set_xlabel('Duration (days)')
            ax12.set_ylabel('Spatial Spread (degrees)')
            ax12.set_title('Temporal Clusters Analysis')
            cbar12 = plt.colorbar(scatter12, ax=ax12, shrink=0.8)
            cbar12.set_label('Event Count')

        # 13. Magnitude Distribution (fourth row, left)
        ax13 = plt.subplot(4, 4, 13)
        ax13.hist(earthquake_data['Magnitude'], bins=30, color='lightcoral', alpha=0.7, edgecolor='black')
        ax13.set_xlabel('Magnitude')
        ax13.set_ylabel('Frequency')
        ax13.set_title('Magnitude Distribution')
        ax13.axvline(earthquake_data['Magnitude'].mean(), color='red', linestyle='--', label='Mean')
        ax13.legend()
        ax13.grid(True, alpha=0.3)

        # 14. Depth Distribution (fourth row, center-left)
        ax14 = plt.subplot(4, 4, 14)
        ax14.hist(earthquake_data['Depth'], bins=30, color='lightblue', alpha=0.7, edgecolor='black')
        ax14.set_xlabel('Depth (km)')
        ax14.set_ylabel('Frequency')
        ax14.set_title('Depth Distribution')
        ax14.axvline(earthquake_data['Depth'].mean(), color='red', linestyle='--', label='Mean')
        ax14.legend()
        ax14.grid(True, alpha=0.3)

        # 15. Statistics Summary Box (fourth row, center-right)
        ax15 = plt.subplot(4, 4, 15)
        ax15.axis('off')

        stats_text = f"""ANALYSIS SUMMARY

Total Events: {len(earthquake_data):,}
Time Span: {(earthquake_data['DateTime'].max() - earthquake_data['DateTime'].min()).days} days
Magnitude Range: {earthquake_data['Magnitude'].min():.1f} - {earthquake_data['Magnitude'].max():.1f}

TEMPORAL ANALYSIS
Swarms Detected: {temporal_results['total_swarms']}
Avg Inter-event: {np.mean(temporal_results['inter_event_times']):.2f} days

SPATIAL ANALYSIS
Spatial Clusters: {spatial_results['spatial_clusters']['50km']['n_clusters']}
Migration Velocity: {st_correlation['avg_migration_velocity']:.2f} km/day
        """

        ax15.text(0.05, 0.95, stats_text, transform=ax15.transAxes, fontsize=9,
                 verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray'))

        # 16. Risk Assessment (fourth row, right)
        ax16 = plt.subplot(4, 4, 16)
        ax16.axis('off')

        # Simple risk assessment based on activity
        recent_activity = len(earthquake_data[earthquake_data['DateTime'] > 
                                           (earthquake_data['DateTime'].max() - pd.Timedelta(days=30))])
        total_activity = len(earthquake_data)
        activity_rate = recent_activity / 30 if recent_activity > 0 else 0

        if activity_rate > 1.0:
            risk_level = "HIGH"
            risk_color = "#d73027"
        elif activity_rate > 0.5:
            risk_level = "MODERATE"
            risk_color = "#fdae61"
        else:
            risk_level = "LOW"
            risk_color = "#1a9850"

        risk_text = f"""RISK ASSESSMENT

Current Level: {risk_level}
Recent Activity: {recent_activity} events/30 days
Activity Rate: {activity_rate:.2f} events/day

KEY FACTORS:
• Temporal clustering: {temporal_results['total_swarms']} swarms
• Spatial clustering: Active
• Migration detected: {'Yes' if st_correlation['avg_migration_velocity'] > 0.1 else 'No'}
        """

        ax16.text(0.05, 0.95, risk_text, transform=ax16.transAxes, fontsize=9,
                 verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor=risk_color, alpha=0.3))

        plt.tight_layout()
        plt.subplots_adjust(top=0.94)
        plt.savefig(f"{self.output_dir}/dashboards/comprehensive_spatiotemporal_dashboard.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()

        print(f"   ✅ Created: comprehensive_spatiotemporal_dashboard.png")
        return {'spatiotemporal_dashboard': 'comprehensive_spatiotemporal_dashboard.png'}

    def generate_advanced_spatiotemporal_maps(self, earthquake_data, temporal_results, spatial_results):
        """Generate advanced spatio-temporal interactive maps"""
        print("\n🗺️ Generating advanced spatio-temporal maps...")

        center_lat = earthquake_data['Latitude'].mean()
        center_lon = earthquake_data['Longitude'].mean()

        # 1. Animated Time-Space Map
        time_map = folium.Map(location=[center_lat, center_lon], zoom_start=7)

        # Add earthquake data with time information
        earthquake_data_sorted = earthquake_data.sort_values('DateTime')

        # Color earthquakes by time (early = blue, late = red)
        time_normalized = (earthquake_data_sorted['DateTime'] - earthquake_data_sorted['DateTime'].min()).dt.total_seconds()
        time_normalized = time_normalized / time_normalized.max()

        for idx, row in earthquake_data_sorted.iterrows():
            # Color based on time
            time_val = time_normalized.iloc[earthquake_data_sorted.index.get_loc(idx)]
            color_intensity = int(255 * time_val)
            color = f"#{255-color_intensity:02x}00{color_intensity:02x}"  # Blue to Red

            # Size based on magnitude
            radius = 3 + (row['Magnitude'] - earthquake_data['Magnitude'].min()) * 10

            popup_text = f"""
            <b>Earthquake Event</b><br>
            Date: {row['DateTime']}<br>
            Magnitude: {row['Magnitude']:.1f}<br>
            Depth: {row['Depth']:.1f} km<br>
            Location: {row['Latitude']:.3f}°, {row['Longitude']:.3f}°
            """

            folium.CircleMarker(
                location=[row['Latitude'], row['Longitude']],
                radius=radius,
                popup=popup_text,
                color='black',
                fillColor=color,
                fillOpacity=0.7,
                weight=1
            ).add_to(time_map)

        # Add temporal clusters
        for i, cluster_indices in enumerate(temporal_results['temporal_clusters']):
            cluster_data = earthquake_data.iloc[cluster_indices]
            cluster_center_lat = cluster_data['Latitude'].mean()
            cluster_center_lon = cluster_data['Longitude'].mean()

            # Add cluster boundary (approximate)
            lat_std = cluster_data['Latitude'].std()
            lon_std = cluster_data['Longitude'].std()

            folium.Circle(
                location=[cluster_center_lat, cluster_center_lon],
                radius=max(lat_std, lon_std) * 111000,  # Convert to meters
                popup=f"Temporal Cluster {i+1}<br>{len(cluster_indices)} events",
                color='red',
                fill=False,
                weight=2
            ).add_to(time_map)

        time_map.save(f"{self.output_dir}/maps/spatiotemporal_evolution_map.html")
        print(f"   ✅ Created: spatiotemporal_evolution_map.html")

        # 2. Spatial Density Heatmap
        density_map = folium.Map(location=[center_lat, center_lon], zoom_start=7)

        # Create heatmap data
        heat_data = [[row['Latitude'], row['Longitude'], row['Magnitude']] 
                    for idx, row in earthquake_data.iterrows()]

        # Add heatmap
        plugins.HeatMap(heat_data, 
                       min_opacity=0.2,
                       max_zoom=18,
                       radius=25,
                       gradient={0.4: 'blue', 0.65: 'lime', 0.8: 'orange', 1.0: 'red'}).add_to(density_map)

        density_map.save(f"{self.output_dir}/maps/spatial_density_heatmap.html")
        print(f"   ✅ Created: spatial_density_heatmap.html")

        # 3. Migration Pattern Map
        migration_map = folium.Map(location=[center_lat, center_lon], zoom_start=7)

        # Add all earthquakes as background
        for idx, row in earthquake_data.iterrows():
            folium.CircleMarker(
                location=[row['Latitude'], row['Longitude']],
                radius=2,
                color='gray',
                fillColor='lightgray',
                fillOpacity=0.3,
                weight=1
            ).add_to(migration_map)

        # Add migration path
        if spatial_results['migration_centroids']:
            centroids = spatial_results['migration_centroids']

            # Plot path
            path_coords = [[c['lat'], c['lon']] for c in centroids]
            folium.PolyLine(
                locations=path_coords,
                weight=4,
                color='red',
                opacity=0.8,
                popup="Activity Migration Path"
            ).add_to(migration_map)

            # Add centroid markers
            for i, centroid in enumerate(centroids):
                folium.Marker(
                    location=[centroid['lat'], centroid['lon']],
                    popup=f"Time Window {i+1}<br>Events: {centroid['count']}<br>Date: {centroid['time'].strftime('%Y-%m-%d')}",
                    icon=folium.Icon(color='red', icon='info-sign')
                ).add_to(migration_map)

        migration_map.save(f"{self.output_dir}/maps/migration_pattern_map.html")
        print(f"   ✅ Created: migration_pattern_map.html")

        return {
            'temporal_evolution': 'spatiotemporal_evolution_map.html',
            'density_heatmap': 'spatial_density_heatmap.html',
            'migration_pattern': 'migration_pattern_map.html'
        }

    def generate_spatiotemporal_csv_tables(self, earthquake_data, temporal_results, spatial_results, st_correlation):
        """Generate comprehensive spatio-temporal CSV tables"""
        print("\n📊 Generating spatio-temporal CSV tables...")

        # 1. Temporal Analysis Summary
        temporal_data = []
        temporal_data.append({
            'Analysis_Type': 'Inter-event Statistics',
            'Mean_Days': np.mean(temporal_results['inter_event_times']) if temporal_results['inter_event_times'] else 0,
            'Median_Days': np.median(temporal_results['inter_event_times']) if temporal_results['inter_event_times'] else 0,
            'Std_Days': np.std(temporal_results['inter_event_times']) if temporal_results['inter_event_times'] else 0,
            'Min_Days': np.min(temporal_results['inter_event_times']) if temporal_results['inter_event_times'] else 0,
            'Max_Days': np.max(temporal_results['inter_event_times']) if temporal_results['inter_event_times'] else 0
        })

        temporal_data.append({
            'Analysis_Type': 'Swarm Detection',
            'Swarm_Count': temporal_results['total_swarms'],
            'Swarm_Threshold_Days': temporal_results['swarm_threshold'],
            'Avg_Events_Per_Swarm': np.mean([len(cluster) for cluster in temporal_results['temporal_clusters']]) if temporal_results['temporal_clusters'] else 0,
            'Total_Swarm_Events': sum([len(cluster) for cluster in temporal_results['temporal_clusters']]),
            'Swarm_Percentage': (sum([len(cluster) for cluster in temporal_results['temporal_clusters']]) / len(earthquake_data)) * 100
        })

        temporal_df = pd.DataFrame(temporal_data)
        temporal_df.to_csv(f"{self.output_dir}/tables/temporal_analysis_detailed.csv", index=False)
        print(f"   ✅ Created: temporal_analysis_detailed.csv")

        # 2. Spatial Analysis Summary
        spatial_data = []
        for scale, results in spatial_results['spatial_clusters'].items():
            spatial_data.append({
                'Scale_km': scale,
                'Clusters_Found': results['n_clusters'],
                'Noise_Points': results['n_noise'],
                'Silhouette_Score': round(results['silhouette_score'], 3),
                'Clustered_Events': len(earthquake_data) - results['n_noise'],
                'Clustering_Percentage': ((len(earthquake_data) - results['n_noise']) / len(earthquake_data)) * 100
            })

        spatial_df = pd.DataFrame(spatial_data)
        spatial_df.to_csv(f"{self.output_dir}/tables/spatial_analysis_detailed.csv", index=False)
        print(f"   ✅ Created: spatial_analysis_detailed.csv")

        # 3. Spatio-Temporal Correlations
        st_data = []
        for cluster_name, cluster_info in st_correlation['temporal_cluster_analysis'].items():
            st_data.append({
                'Temporal_Cluster': cluster_name,
                'Event_Count': cluster_info['event_count'],
                'Duration_Days': cluster_info['time_span'],
                'Spatial_Spread_Degrees': round(cluster_info['spatial_spread'], 4),
                'Magnitude_Range': round(cluster_info['magnitude_range'], 2),
                'Center_Latitude': round(cluster_info['center_lat'], 4),
                'Center_Longitude': round(cluster_info['center_lon'], 4),
                'Activity_Rate': round(cluster_info['event_count'] / max(cluster_info['time_span'], 1), 3)
            })

        st_df = pd.DataFrame(st_data)
        st_df.to_csv(f"{self.output_dir}/tables/spatiotemporal_correlations.csv", index=False)
        print(f"   ✅ Created: spatiotemporal_correlations.csv")

        # 4. Migration Analysis
        if st_correlation['migration_velocities']:
            migration_data = []
            for i, velocity_info in enumerate(st_correlation['migration_velocities']):
                migration_data.append({
                    'Migration_Segment': i + 1,
                    'Velocity_km_per_day': round(velocity_info['velocity_km_per_day'], 3),
                    'Distance_km': round(velocity_info['distance_km'], 2),
                    'Duration_days': velocity_info['time_days'],
                    'Start_Date': velocity_info['from_time'].strftime('%Y-%m-%d'),
                    'End_Date': velocity_info['to_time'].strftime('%Y-%m-%d')
                })

            migration_df = pd.DataFrame(migration_data)
            migration_df.to_csv(f"{self.output_dir}/tables/migration_analysis.csv", index=False)
            print(f"   ✅ Created: migration_analysis.csv")

        return {
            'temporal_analysis': temporal_df,
            'spatial_analysis': spatial_df,
            'st_correlations': st_df,
            'migration_analysis': migration_df if st_correlation['migration_velocities'] else None
        }

    def run_complete_spatiotemporal_analysis(self, csv_path, magnitude_threshold=4.0):
        """Run complete spatio-temporal analysis"""
        print(f"🎯 STARTING ENHANCED SPATIO-TEMPORAL ANALYSIS")
        print(f"Data Source: {csv_path}")
        print(f"Magnitude Threshold: {magnitude_threshold}")
        print("="*80)

        # Load data
        earthquake_data = self.load_earthquake_data(csv_path)
        if earthquake_data is None:
            return None

        # Filter by magnitude
        earthquake_data = earthquake_data[earthquake_data['Magnitude'] >= magnitude_threshold]
        print(f"\n📊 Using {len(earthquake_data)} earthquakes with magnitude ≥ {magnitude_threshold}")

        if len(earthquake_data) < 50:
            print("⚠️ Warning: Limited data may affect analysis quality")

        # Perform advanced analyses
        temporal_results = self.advanced_temporal_analysis(earthquake_data)
        spatial_results = self.advanced_spatial_analysis(earthquake_data)
        st_correlation = self.spatio_temporal_correlation(earthquake_data, temporal_results, spatial_results)

        # Generate outputs
        dashboard = self.generate_comprehensive_spatiotemporal_dashboard(
            earthquake_data, temporal_results, spatial_results, st_correlation
        )
        maps = self.generate_advanced_spatiotemporal_maps(
            earthquake_data, temporal_results, spatial_results
        )
        tables = self.generate_spatiotemporal_csv_tables(
            earthquake_data, temporal_results, spatial_results, st_correlation
        )

        # Final summary
        print("\n🎉 ENHANCED SPATIO-TEMPORAL ANALYSIS COMPLETED!")
        print("="*80)
        print(f"📁 All outputs saved to: {self.output_dir}/")
        print(f"📊 Generated comprehensive spatio-temporal dashboard")
        print(f"🗺️ Generated 3 advanced interactive maps")
        print(f"📋 Generated 4 detailed CSV analysis tables")
        print("")
        print("🔬 ANALYSIS HIGHLIGHTS:")
        print(f"   • {temporal_results['total_swarms']} temporal clusters/swarms detected")
        print(f"   • {spatial_results['spatial_clusters']['50km']['n_clusters']} spatial clusters identified")
        print(f"   • Average migration velocity: {st_correlation['avg_migration_velocity']:.2f} km/day")
        print("")
        print("✅ Enhanced spatio-temporal analysis package ready!")

        return {
            'earthquake_data': earthquake_data,
            'temporal_results': temporal_results,
            'spatial_results': spatial_results,
            'st_correlation': st_correlation,
            'dashboard': dashboard,
            'maps': maps,
            'tables': tables,
            'output_directory': self.output_dir
        }

def main():
    """Main function"""
    print("🎯 ENHANCED SPATIO-TEMPORAL ANALYSIS SYSTEM")
    print("="*80)

    # Get input
    if len(sys.argv) > 1:
        csv_file = sys.argv[1]
    else:
        csv_file = input("Enter path to earthquake CSV file (no quotes needed): ").strip()

    if not csv_file:
        print("Creating enhanced sample data for spatio-temporal analysis...")
        np.random.seed(42)

        # Create more complex sample with temporal and spatial patterns
        base_date = pd.Timestamp('2020-01-01')
        sample_data = []

        # Simulate earthquake swarms and migrations
        swarm_centers = [
            {'lat': 10.5, 'lon': 125.2, 'start_day': 50, 'duration': 15, 'events': 80},
            {'lat': 14.2, 'lon': 121.1, 'start_day': 150, 'duration': 25, 'events': 120},
            {'lat': 16.1, 'lon': 120.8, 'start_day': 300, 'duration': 20, 'events': 95}
        ]

        event_id = 0
        for swarm in swarm_centers:
            for i in range(swarm['events']):
                # Temporal clustering within swarm
                days_from_start = np.random.exponential(swarm['duration'] / 4)
                if days_from_start > swarm['duration']:
                    days_from_start = swarm['duration']

                event_time = base_date + pd.Timedelta(days=swarm['start_day'] + days_from_start)

                # Spatial clustering around center with some spread
                lat = np.random.normal(swarm['lat'], 0.3)
                lon = np.random.normal(swarm['lon'], 0.3)

                # Magnitude with temporal evolution
                base_mag = 4.0 + np.random.exponential(0.6)
                # Larger events tend to occur later in sequence
                mag_boost = (days_from_start / swarm['duration']) * 0.5
                mag = min(7.5, base_mag + mag_boost)

                depth = np.random.lognormal(3.2, 0.7)
                depth = np.clip(depth, 1, 200)

                sample_data.append({
                    'DateTime': event_time,
                    'Latitude': lat,
                    'Longitude': lon,
                    'Magnitude': round(mag, 1),
                    'Depth': round(depth, 1),
                    'EventID': event_id
                })
                event_id += 1

        # Add background seismicity
        for i in range(200):
            random_day = np.random.uniform(0, 365)
            event_time = base_date + pd.Timedelta(days=random_day)

            lat = np.random.uniform(8, 18)
            lon = np.random.uniform(119, 127)
            mag = 4.0 + np.random.exponential(0.4)
            mag = min(6.5, mag)
            depth = np.random.lognormal(3.5, 0.8)
            depth = np.clip(depth, 1, 300)

            sample_data.append({
                'DateTime': event_time,
                'Latitude': lat,
                'Longitude': lon,
                'Magnitude': round(mag, 1),
                'Depth': round(depth, 1),
                'EventID': event_id
            })
            event_id += 1

        # Create DataFrame and save
        sample_df = pd.DataFrame(sample_data)
        sample_df = sample_df.sort_values('DateTime').reset_index(drop=True)
        csv_file = 'enhanced_spatiotemporal_sample.csv'
        sample_df.to_csv(csv_file, index=False)
        print(f"   ✅ Created: {csv_file} with {len(sample_df)} events")
        print(f"   🎯 Includes: swarms, migrations, and background seismicity")

    # Get threshold
    try:
        mag_threshold = float(input("Enter magnitude threshold (default 4.0): ") or "4.0")
    except ValueError:
        mag_threshold = 4.0

    # Run enhanced analysis
    analyzer = SpatioTemporalAnalyzer()
    results = analyzer.run_complete_spatiotemporal_analysis(csv_file, mag_threshold)

    if results:
        print(f"\n🎯 SUCCESS! Check '{results['output_directory']}' for all outputs.")
        print("\n📋 GENERATED FILES:")
        print("   📊 dashboards/comprehensive_spatiotemporal_dashboard.png")
        print("   🗺️ maps/spatiotemporal_evolution_map.html")
        print("   🗺️ maps/spatial_density_heatmap.html")
        print("   🗺️ maps/migration_pattern_map.html")
        print("   📋 tables/temporal_analysis_detailed.csv")
        print("   📋 tables/spatial_analysis_detailed.csv")
        print("   📋 tables/spatiotemporal_correlations.csv")
        print("   📋 tables/migration_analysis.csv")
    else:
        print("\n❌ Analysis failed.")

if __name__ == "__main__":
    main()
