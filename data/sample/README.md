# Sample Data Directory

This directory should contain your sensor data files in CSV format.

## Expected File Format

Each CSV file should contain the following columns:

### Feature Columns (16 features)

| Column | Type | Description |
|--------|------|-------------|
| `mean` | float | Mean amplitude of the signal |
| `std` | float | Standard deviation |
| `max` | float | Maximum amplitude |
| `min` | float | Minimum amplitude |
| `range` | float | Signal range (max - min) |
| `skewness` | float | Signal skewness |
| `kurtosis` | float | Signal kurtosis |
| `rms` | float | Root mean square |
| `crest_factor` | float | Peak-to-RMS ratio |
| `variance` | float | Signal variance |
| `zero_crossings` | int | Zero-crossing count |
| `dominant_freq` | float | Dominant frequency (Hz) |
| `spectral_energy` | float | Total spectral energy |
| `spectral_centroid` | float | Spectral center of mass |
| `spectral_bandwidth` | float | Spectral bandwidth |
| `spectral_flatness` | float | Spectral flatness measure |

### Target Column

| Column | Type | Description |
|--------|------|-------------|
| `event` | int | Target label (0: no-event, 1: event) |

## Example Data Structure

```csv
mean,std,max,min,range,skewness,kurtosis,rms,crest_factor,variance,zero_crossings,dominant_freq,spectral_energy,spectral_centroid,spectral_bandwidth,spectral_flatness,event
0.00012,0.0523,0.2567,-0.2234,0.4801,0.12,4.56,0.0524,4.90,0.00274,1245,125.5,0.00234,1523.4,856.2,0.234,0
-0.00023,0.0834,0.4523,-0.4012,0.8535,0.34,8.23,0.0835,5.42,0.00697,2345,234.2,0.00567,2134.5,1023.4,0.345,1
```

## File Naming Convention

Files should be named to indicate the sensor:
- `sensor_m1ai1.csv` or `combined_m1ai1.csv`
- `sensor_m1ai2.csv` or `combined_m1ai2.csv`
- `sensor_m1ai0.csv` or `combined_m2ai0.csv`

## Data Preparation

The data should be:
1. **Segmented**: 1-second intervals from raw vibration signals
2. **Labeled**: Each segment labeled as event (1) or no-event (0)
3. **Pre-processed**: Features extracted from each segment

For feature extraction from raw signals, refer to Section 2.2 of the paper.
