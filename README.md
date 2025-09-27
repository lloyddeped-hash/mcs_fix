# Comprehensive Spatio-Temporal Earthquake Analysis System

A comprehensive earthquake analysis system implementing **Kannan's Mathematical Model** with **Dobrovolsky clustering** and advanced spatio-temporal analysis techniques. This system provides an interactive dashboard for analyzing earthquake patterns, calculating risk assessments, and generating publication-ready visualizations.

## 🌟 Features

### Core Methodologies
- **Dobrovolsky-Megathrust Radius Equation**: Preparation zone calculation using `ρ = 10^(0.414×2M - 1.696) km`
- **Kannan Mathematical Model**: Priority Index calculation for earthquake triplets using distance, time, and azimuth relationships
- **Gutenberg-Richter Analysis**: b-value calculation using maximum likelihood estimation
- **Seismic Rate Analysis**: Moment rate and Benioff strain rate calculations
- **Omori-Utsu Modeling**: Aftershock decay analysis with residual tracking
- **Mann-Kendall Trend Analysis**: Statistical trend detection with Sen's slope estimation

### Interactive Dashboard
- **Data Upload**: CSV earthquake data with automatic column detection
- **Spatial Analysis**: DBSCAN clustering and interactive mapping
- **Temporal Analysis**: Time series plots and pattern detection
- **Risk Assessment**: Multi-factor risk scoring and zone identification
- **Statistical Analysis**: Comprehensive statistical testing and validation
- **Export Functionality**: Download analysis results and visualizations

### Visualization Capabilities
- Interactive Plotly charts and maps
- Folium geographical mapping with cluster overlays
- Publication-ready matplotlib figures
- Real-time parameter adjustment and visualization updates

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Required packages will be installed automatically

### Installation & Usage

1. **Start the application**:
   ```bash
   streamlit run app.py --server.port 5000
   ```

2. **Upload earthquake data**:
   - Use CSV format with columns: DateTime, Latitude, Longitude, Magnitude
   - Optional: Depth column (will be estimated if missing)
   - System automatically detects column names

3. **Configure analysis parameters**:
   - Adjust spatial clustering parameters (DBSCAN epsilon, minimum samples)
   - Set temporal analysis windows and magnitude completeness
   - Configure Kannan model constraints

4. **Explore analysis results**:
   - Navigate through different analysis tabs
   - Interact with visualizations and maps
   - Download results and artifacts

## 📊 Data Format

### Required Columns
| Column | Description | Example |
|--------|-------------|---------|
| DateTime | Earthquake timestamp | 2023-01-01 12:00:00 |
| Latitude | Geographic latitude (decimal degrees) | 14.5995 |
| Longitude | Geographic longitude (decimal degrees) | 120.9842 |
| Magnitude | Earthquake magnitude | 4.2 |

### Optional Columns
| Column | Description | Example |
|--------|-------------|---------|
| Depth | Depth in kilometers | 15.5 |

The system automatically detects column names with flexible matching (e.g., "lat", "latitude", "Lat" all work).

## 🔧 Configuration

### Configuration File (`config.yaml`)
The system uses a YAML configuration file for default parameters:

```yaml
spatial:
  grid_resolution: 50
  dbscan_eps_km: [25, 50, 100]
  dbscan_min_samples: 5

temporal:
  window_days: 30
  magnitude_completeness: 4.0

dobrovolsky:
  coefficient: 0.414
  exponent: 2.0
  constant: -1.696

kannan:
  max_time_lag_days: 365
