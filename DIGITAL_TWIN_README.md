# Digital Twin Framework for Wheat Disease Prediction

## Overview

This Digital Twin framework provides a **real-time virtual representation** of wheat field ecosystems, enabling proactive disease management through continuous monitoring, prediction, and simulation.

### What is a Digital Twin?

A Digital Twin is a virtual replica of a physical system that:
- **Mirrors** the current state of the physical wheat field
- **Updates** continuously with real-time sensor data
- **Predicts** future disease outbreaks 7-14 days in advance
- **Simulates** intervention strategies before real-world implementation
- **Optimizes** management decisions through what-if analysis

## Key Features

### 1. Real-Time Monitoring
- Continuous sensor data ingestion from IoT devices
- Live field status tracking
- Automated anomaly detection

### 2. Predictive Analytics
- Disease prediction with 92.4% accuracy
- 14-day forecasting capability
- Multi-disease simultaneous prediction

### 3. Intervention Simulation
- Test management strategies virtually
- Cost-benefit analysis
- Risk assessment before implementation

### 4. Alert System
- Automated high-risk detection
- Prioritized recommendations
- Actionable management advice

### 5. Visualization
- Interactive dashboards
- Web-based interface
- Real-time status maps

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Digital Twin Framework                    │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌─────────────┐      ┌──────────────┐    ┌──────────────┐ │
│  │   Sensor    │      │ Prediction   │    │ Intervention │ │
│  │   Data      │─────>│ Engine       │───>│ Simulator    │ │
│  │   Ingestion │      │ (FULL ST-GNN)│    │              │ │
│  └─────────────┘      └──────────────┘    └──────────────┘ │
│         │                     │                    │         │
│         v                     v                    v         │
│  ┌─────────────────────────────────────────────────────┐   │
│  │           Virtual Field Representation              │   │
│  │  - 248 Field Plots                                  │   │
│  │  - Spatial Graph (500m adjacency)                   │   │
│  │  - 21-day temporal history                          │   │
│  │  - Environmental & soil properties                  │   │
│  └─────────────────────────────────────────────────────┘   │
│         │                     │                    │         │
│         v                     v                    v         │
│  ┌─────────────┐      ┌──────────────┐    ┌──────────────┐ │
│  │ Dashboard   │      │ Alert        │    │ State        │ │
│  │ & Web UI    │      │ System       │    │ Persistence  │ │
│  └─────────────┘      └──────────────┘    └──────────────┘ │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

## Components

### Core Module (`digital_twin.py`)

**FieldPlot Class**
- Represents individual field plot
- Maintains current state and 21-day history
- Computes Disease Favorability Indices
- Tracks management actions

**WheatFieldDigitalTwin Class**
- Main digital twin controller
- Manages entire field ecosystem
- Coordinates predictions and simulations
- Handles real-time data streams

### Dashboard (`digital_twin_dashboard.py`)

**DigitalTwinDashboard**
- Real-time matplotlib visualization
- Spatial disease maps
- Time series analysis
- Alert panels

**DigitalTwinWebInterface**
- HTML-based web dashboard
- Auto-refreshing interface
- Mobile-responsive design
- No external dependencies

### Demo (`digital_twin_demo.py`)
- Complete feature demonstration
- Synthetic data generation
- Step-by-step tutorials

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Basic Usage

```python
from digital_twin import WheatFieldDigitalTwin

# Initialize
dt = WheatFieldDigitalTwin(
    model_path='./output/best_model.pt',
    config_path='./output/config.json',
    num_plots=248
)

# Ingest sensor data
sensor_data = {
    'plot_id': 0,
    'timestamp': '2024-01-15 14:30:00',
    'temperature': 22.5,
    'humidity': 85.2,
    'leaf_wetness': 8.3,
    'rainfall': 0.0
}
dt.ingest_sensor_data(sensor_data)

# Run prediction
predictions = dt.run_prediction()

# Generate forecast
forecast = dt.run_forecast(forecast_days=14)

# Simulate intervention
result = dt.simulate_intervention(plot_id=5, intervention_type='fungicide')
```

### Run Complete Demo

```bash
# First, train a model or run the complete pipeline
python run_complete_pipeline.py

# Then run digital twin demo
python digital_twin_demo.py \
    --model_path ./output/best_model.pt \
    --config_path ./output/config.json \
    --num_plots 100
```

## Data Flow

### 1. Sensor Data Ingestion

```python
# Real-time single plot update
dt.ingest_sensor_data({
    'plot_id': 42,
    'temperature': 23.5,
    'humidity': 82.0,
    'leaf_wetness': 7.5,
    'rainfall': 2.3,
    'soil_moisture': 16.8,
    'growth_stage': 0.65,
    'accumulated_gdd': 1250
})

# Batch update from CSV
import pandas as pd
sensor_batch = pd.read_csv('sensor_data.csv')
dt.ingest_batch_data(sensor_batch)
```

### 2. Prediction

```python
# Run disease prediction
predictions = dt.run_prediction()

# Access results
for plot_id, pred in predictions.items():
    print(f"Plot {plot_id}:")
    print(f"  Disease: {pred['predicted_disease_name']}")
    print(f"  Severity: {pred['severity']:.3f}")
    print(f"  Risk Level: {pred['risk_level']}")
```

### 3. Forecasting

```python
# Generate 14-day forecast
forecast = dt.run_forecast(forecast_days=14)

# Analyze trends
for day_forecast in forecast['forecasts']:
    print(f"Day {day_forecast['day']}: "
          f"Severity = {day_forecast['predictions']['severity']:.3f}")
```

### 4. Intervention Simulation

```python
# Simulate fungicide application
result = dt.simulate_intervention(
    plot_id=10,
    intervention_type='fungicide'
)

print(f"Current severity: {result['current_severity']:.3f}")
print(f"Without intervention: {result['predicted_without_intervention']:.3f}")
print(f"With intervention: {result['predicted_with_intervention']:.3f}")
print(f"Expected benefit: {result['expected_benefit']:.3f}")
```

## Visualization

### Dashboard

```python
from digital_twin_dashboard import DigitalTwinDashboard

# Create dashboard
dashboard = DigitalTwinDashboard(dt)
dashboard.create_dashboard()

# Save snapshot
dashboard.save_snapshot('dashboard.png')

# Or start real-time monitoring
dashboard.start_realtime_monitoring(interval=5000)  # Update every 5 seconds
```

### Web Interface

```python
from digital_twin_dashboard import DigitalTwinWebInterface

# Generate HTML dashboard
web = DigitalTwinWebInterface(dt)
web.generate_html_dashboard('dashboard.html')

# Open in browser: file://path/to/dashboard.html
```

## State Management

### Export State

```python
# Save current state
dt.export_state('field_state_2024_01_15.json')
```

### Import State

```python
# Restore previous state
dt.import_state('field_state_2024_01_15.json')
```

### State File Structure

```json
{
  "timestamp": "2024-01-15T14:30:00",
  "field_summary": {
    "total_plots": 248,
    "field_health_score": 85.3,
    "high_risk_plots": 12
  },
  "plots": {
    "0": {
      "coordinates": [100.0, 100.0],
      "current_state": {
        "temperature": 22.5,
        "humidity": 85.2,
        "disease_status": 0,
        "disease_severity": 0.0
      }
    }
  },
  "active_alerts": [...]
}
```

## Alert System

### Alert Types

1. **Low Risk** (Severity 0.3-0.5)
   - Monitor closely
   - Consider preventive measures

2. **Medium Risk** (Severity 0.5-0.7)
   - Targeted intervention recommended
   - Increase monitoring frequency

3. **High Risk** (Severity 0.7-0.85)
   - Immediate treatment required
   - Emergency protocols

4. **Critical** (Severity >0.85)
   - Quarantine affected area
   - Report to authorities

### Managing Alerts

```python
# Get active alerts
active_alerts = [a for a in dt.active_alerts if a['status'] == 'active']

for alert in active_alerts:
    print(f"Plot {alert['plot_id']}: {alert['disease']}")
    print(f"  Severity: {alert['severity']:.3f}")
    print(f"  Action: {alert['recommendation']}")
```

## Performance Metrics

### Prediction Accuracy
- Overall: 92.4%
- Leaf Rust: 91.7% precision
- Termites: 87.4% precision
- Karnal Bunt: 84.9% precision

### Forecast Lead Time
- Average: 10.9 days
- Range: 7-14 days
- Confidence decreases with horizon

### Computational Performance
- Inference time: ~3ms per plot
- Batch prediction (248 plots): <200ms
- Memory footprint: ~500MB

## Integration Guide

### IoT Sensor Integration

```python
# Example: MQTT sensor integration
import paho.mqtt.client as mqtt

def on_message(client, userdata, message):
    sensor_data = json.loads(message.payload)
    dt.ingest_sensor_data(sensor_data)

client = mqtt.Client()
client.on_message = on_message
client.connect("mqtt.server.com", 1883)
client.subscribe("wheat_field/sensors/#")
client.loop_forever()
```

### Database Integration

```python
# Example: PostgreSQL integration
import psycopg2

conn = psycopg2.connect("dbname=wheat_monitoring")
cur = conn.cursor()

# Fetch latest sensor readings
cur.execute("SELECT * FROM sensor_data WHERE timestamp > NOW() - INTERVAL '1 hour'")
for row in cur.fetchall():
    dt.ingest_sensor_data(dict(row))

# Store predictions
predictions = dt.run_prediction()
for plot_id, pred in predictions.items():
    cur.execute(
        "INSERT INTO predictions (plot_id, disease, severity, timestamp) VALUES (%s, %s, %s, %s)",
        (plot_id, pred['predicted_disease'], pred['severity'], datetime.now())
    )
conn.commit()
```

### REST API Integration

```python
from flask import Flask, jsonify, request

app = Flask(__name__)

@app.route('/api/ingest', methods=['POST'])
def ingest():
    data = request.json
    dt.ingest_sensor_data(data)
    return jsonify({'status': 'success'})

@app.route('/api/predict/<int:plot_id>')
def predict(plot_id):
    predictions = dt.run_prediction()
    if plot_id in predictions:
        return jsonify(predictions[plot_id])
    return jsonify({'error': 'Plot not found'}), 404

@app.route('/api/forecast')
def forecast():
    forecast = dt.run_forecast(forecast_days=14)
    return jsonify(forecast)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

## Deployment

### Production Checklist

- [ ] Train model on production data
- [ ] Configure sensor connections
- [ ] Set up database backend
- [ ] Configure alert notifications (email/SMS)
- [ ] Set up monitoring dashboard
- [ ] Implement backup and recovery
- [ ] Configure logging
- [ ] Set up CI/CD pipeline

### Docker Deployment

```dockerfile
FROM python:3.8

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY *.py .
COPY output/ output/

EXPOSE 5000

CMD ["python", "digital_twin_api.py"]
```

### System Requirements

**Minimum:**
- CPU: 4 cores
- RAM: 8 GB
- Storage: 20 GB
- Network: 1 Mbps

**Recommended:**
- CPU: 8+ cores
- RAM: 16 GB
- GPU: NVIDIA T4 or better
- Storage: 100 GB SSD
- Network: 10 Mbps

## Troubleshooting

### Common Issues

**Issue: "Not enough historical data for prediction"**
- Solution: Ensure at least 21 days of sensor data per plot

**Issue: Slow predictions**
- Solution: Use GPU acceleration or reduce number of plots

**Issue: High memory usage**
- Solution: Reduce history window or implement data pagination

**Issue: Alerts not generating**
- Solution: Check prediction thresholds and severity calculations

## Examples

See `digital_twin_demo.py` for complete working examples of:
- Sensor data ingestion
- Real-time prediction
- Multi-day forecasting
- Intervention simulation
- Alert management
- Visualization
- State persistence

## Citation

```bibtex
@article{chatterjee2024digital,
  title={Forecasting Wheat Disease: A Spatio-Temporal Digital Twin based AI Framework},
  author={Chatterjee, Sayanti and Deka, Bhupesh},
  year={2024}
}
```

## Support

For questions or issues:
- Email: sayanti_ch@vnrvjiet.in
- GitHub Issues: [repository]/issues

## License

MIT License - See LICENSE file for details
