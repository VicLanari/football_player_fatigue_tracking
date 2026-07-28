# Football Player Fatigue Tracking & Load Analysis

This repository contains python-based analytics code to load, process, and visualize football player tracking data. It calculates key sports science kinematic metrics to assess player load and analyze physical output decline (fatigue) over the course of a match.

## Key Features

- **Standardized Data Loading**: Uses [kloppy](https://github.com/PySport/kloppy) to load tracking data and automatically standardize coordinate systems to metric pitch dimensions (105m x 68m).
- **Kinematic Feature Engineering**: Computes vectorized, high-performance metrics including:
  - **Distance**: Euclidean frame-by-frame player displacement.
  - **Velocity**: Speed in meters per second ($v = \Delta d / \Delta t$).
  - **Acceleration**: Rate of change of velocity ($a = \Delta v / \Delta t$).
- **Sports Science Thresholding**:
  - Automatically groups velocity into intensity zones:
    - **Sprinting**: $\ge 7.0$ m/s (~25 km/h)
    - **High Speed Running**: $\ge 5.5$ m/s and $< 7.0$ m/s
    - **Low/Moderate Intensity**: $< 5.5$ m/s
  - Flags **Hard Decelerations** ($\le -3.0$ m/s$^2$), a primary indicator of muscle damage and mechanical fatigue.
- **Fatigue Aggregation**: Bins data into 15-minute match intervals to highlight late-game performance drop-offs.
- **Premium Visualization**: Saves a professional dark-themed fatigue profile bar chart containing match summary tiles.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/VicLanari/football_player_fatigue_tracking.git
   cd football_player_fatigue_tracking
   ```

2. Install dependencies:
   ```bash
   pip install pandas numpy kloppy matplotlib mplsoccer streamlit plotly seaborn
   ```

## Usage

### 📊 Interactive Streamlit Dashboard (Recommended)
Launch the web interface for an interactive dashboard with Plotly charts, tactical density pitch maps, and CSV exports:
```bash
streamlit run app.py
```

### 💻 Command Line Interface
Run the raw python analysis script to generate a static report image:
```bash
python3 track_player_load.py
```

#### CLI Options
- `--file`: Path to the tracking data file (default: `match_tracking_data.dat`).
- `--provider`: Tracking provider name (default: `statsperform`).
- `--player`: Target player ID (default: `Player_09`).
- `--use-metrica`: Use the script with remote Metrica Sports open tracking data instead of local files.

Example of running with live Metrica open data:
```bash
python3 track_player_load.py --use-metrica --player home_11
```

### Self-Contained Fallback
If the file `match_tracking_data.dat` is missing (and `--use-metrica` is not specified), both the CLI script and Streamlit app automatically generate a highly realistic, synthetic 90-minute tracking dataset at 25 FPS to demonstrate the load calculations, deceleration flag tracking, and fatigue decay.

## Outputs
- **Streamlit Web Dashboard**: Renders interactive tabs for Fatigue Profiles, Tactical Pitch Maps, Kinematic timelines, and raw dataframe tables.
- **Static CLI Visual**: Saves a high-quality visualization to `player_fatigue_profile.png` showing a bar chart of sprinting distance covered per 15-minute quarter with a summary performance card.

