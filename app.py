import os
import sys
import datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from mplsoccer import Pitch

# Add the current directory to sys.path so we can import from track_player_load
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from track_player_load import generate_synthetic_dataset, load_tracking_data
from kloppy.domain import MetricPitchDimensions, Dimension

# Set page configuration for a premium, wide sports-dashboard feel
st.set_page_config(
    page_title="Football Player Load & Fatigue Analytics",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling via markdown
st.markdown("""
<style>
    /* Premium background and container styling */
    .stApp {
        background-color: #0b0f19;
        color: #f3f4f6;
    }
    div[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
    }
    div.stCard {
        background-color: #131b2e;
        padding: 1.5rem;
        border-radius: 0.75rem;
        border: 1px solid #1f2937;
        margin-bottom: 1rem;
    }
    h1, h2, h3 {
        color: #ffffff !important;
        font-family: 'Inter', sans-serif;
    }
    .metric-value {
        font-size: 2.25rem;
        font-weight: 700;
        color: #10b981;
    }
    .metric-label {
        font-size: 0.875rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .main-header {
        border-bottom: 2px solid #1f2937;
        padding-bottom: 1rem;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Cache data loading using Streamlit cache mechanisms
@st.cache_resource(show_spinner=False)
def load_metrica_data():
    from kloppy import metrica
    return metrica.load_open_data(match_id=1)

@st.cache_resource(show_spinner=False)
def load_synthetic_data(player_id):
    return generate_synthetic_dataset(player_id)

@st.cache_resource(show_spinner=False)
def load_custom_data(ma1_file, ma25_file):
    # Save files to temp directory and load
    temp_ma1 = "temp_ma1.json"
    temp_ma25 = "temp_ma25.txt"
    with open(temp_ma1, "wb") as f:
        f.write(ma1_file.getbuffer())
    with open(temp_ma25, "wb") as f:
        f.write(ma25_file.getbuffer())
        
    from kloppy import statsperform
    try:
        dataset = statsperform.load_tracking(ma1_data=temp_ma1, ma25_data=temp_ma25)
    finally:
        # Clean up temp files
        if os.path.exists(temp_ma1): os.remove(temp_ma1)
        if os.path.exists(temp_ma25): os.remove(temp_ma25)
    return dataset

# Cache player kinematics calculations
@st.cache_data(show_spinner=False)
def process_player_load(_dataset, player_id):
    # Standardize coordinate system to meters on a standard 105m x 68m pitch
    to_pitch_dimensions = MetricPitchDimensions(
        x_dim=Dimension(0, 105),
        y_dim=Dimension(0, 68),
        standardized=False,
        pitch_length=105.0,
        pitch_width=68.0
    )
    transformed_dataset = _dataset.transform(to_pitch_dimensions=to_pitch_dimensions)
    
    # Get frame rate
    frame_rate = transformed_dataset.metadata.frame_rate or 25.0
    delta_time = 1.0 / frame_rate
    
    # Convert dataset to DataFrame
    df = transformed_dataset.to_df()
    
    # Identify target columns
    x_col = f"{player_id}_x"
    y_col = f"{player_id}_y"
    
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Player '{player_id}' coordinate columns not found in dataset.")
        
    # Extract player coordinate timeline
    player_df = df[['period_id', 'timestamp', 'frame_id', x_col, y_col]].dropna().copy()
    player_df.rename(columns={x_col: 'x', y_col: 'y'}, inplace=True)
    
    # Vectorized kinematic calculations
    player_df['delta_x'] = player_df['x'].diff()
    player_df['delta_y'] = player_df['y'].diff()
    player_df['distance'] = np.sqrt(player_df['delta_x']**2 + player_df['delta_y']**2)
    player_df['distance'] = player_df['distance'].fillna(0.0)
    
    # Velocity (meters/second)
    player_df['velocity'] = player_df['distance'] / delta_time
    
    # Acceleration (m/s^2)
    player_df['delta_v'] = player_df['velocity'].diff()
    player_df['acceleration'] = player_df['delta_v'] / delta_time
    player_df['acceleration'] = player_df['acceleration'].fillna(0.0)
    
    # Sports science velocity zones
    conditions = [
        (player_df['velocity'] >= 7.0),
        (player_df['velocity'] >= 5.5) & (player_df['velocity'] < 7.0)
    ]
    choices = ['Sprinting', 'High Speed Running']
    player_df['zone'] = np.select(conditions, choices, default='Low/Moderate Intensity')
    
    # Hard deceleration events (<= -3.0 m/s^2)
    player_df['hard_deceleration'] = (player_df['acceleration'] <= -3.0).astype(int)
    
    # Calculate match clock (minutes)
    player_df['timestamp_seconds'] = player_df['timestamp'].dt.total_seconds()
    player_df['match_minutes'] = np.where(
        player_df['period_id'] == 2,
        45.0 + player_df['timestamp_seconds'] / 60.0,
        player_df['timestamp_seconds'] / 60.0
    )
    
    return player_df

# --- SIDEBAR INTERFACE ---
st.sidebar.image("https://img.icons8.com/nolan/96/football.png", width=70)
st.sidebar.title("Load & Fatigue Analysis")
st.sidebar.markdown("---")

data_source = st.sidebar.selectbox(
    "Select Tracking Data Source",
    ["Demo (Synthetic 90-Min Match)", "Live Metrica Open Dataset", "Upload Custom (StatsPerform)"]
)

dataset = None
available_players = []
target_player = None

# Load dataset depending on mode
if data_source == "Demo (Synthetic 90-Min Match)":
    # Demo target player
    demo_player = st.sidebar.text_input("Demo Player ID", value="Player_09")
    with st.spinner("Generating synthetic 90-minute match data..."):
        dataset = load_synthetic_data(demo_player)
    available_players = [demo_player]
    target_player = demo_player
    
elif data_source == "Live Metrica Open Dataset":
    with st.spinner("Downloading Metrica Open tracking data (145k frames)..."):
        try:
            dataset = load_metrica_data()
            # Get list of home and away players
            available_players = [p.player_id for p in dataset.metadata.teams[0].players] + \
                                [p.player_id for p in dataset.metadata.teams[1].players]
            target_player = st.sidebar.selectbox("Select Player", available_players, index=available_players.index("home_11") if "home_11" in available_players else 0)
        except Exception as e:
            st.sidebar.error(f"Failed to fetch Metrica data: {e}")
            st.sidebar.info("Falling back to Demo Synthetic data.")
            dataset = load_synthetic_data("Player_09")
            available_players = ["Player_09"]
            target_player = "Player_09"

elif data_source == "Upload Custom (StatsPerform)":
    ma1_file = st.sidebar.file_uploader("Upload Lineup File (MA1 JSON/XML)", type=["json", "xml"])
    ma25_file = st.sidebar.file_uploader("Upload Tracking File (MA25 Text/OPT)", type=["txt", "dat", "opt"])
    
    if ma1_file and ma25_file:
        with st.spinner("Parsing uploaded tracking files..."):
            try:
                dataset = load_custom_data(ma1_file, ma25_file)
                available_players = [p.player_id for p in dataset.metadata.teams[0].players] + \
                                    [p.player_id for p in dataset.metadata.teams[1].players]
                target_player = st.sidebar.selectbox("Select Player", available_players)
            except Exception as e:
                st.sidebar.error(f"Error parsing StatsPerform files: {e}")
    else:
        st.sidebar.info("Please upload both MA1 and MA25 tracking feeds to begin analysis.")
        st.info("👈 Upload your StatsPerform tracking feeds in the sidebar to get started, or select **Demo (Synthetic 90-Min Match)** for an instant demo.")
        st.stop()

# Ensure dataset and target player exist
if dataset and target_player:
    # Process tracking load
    with st.spinner(f"Computing kinematic metrics for {target_player}..."):
        try:
            player_df = process_player_load(dataset, target_player)
        except Exception as e:
            st.error(f"Error processing player dataset: {e}")
            st.stop()
            
    # --- MAIN CONTENT DASHBOARD ---
    st.markdown(f"""
    <div class="main-header">
        <h1>⚽ Player Load Tracking Dashboard</h1>
        <p style='color: #9ca3af; margin:0;'>Sports Science Fatigue Analysis & Kinematic Profiling for <b>{target_player}</b></p>
    </div>
    """, unsafe_style_html=True)
    
    # 1. KPI Cards Row
    total_dist_km = player_df['distance'].sum() / 1000.0
    sprint_dist_m = player_df[player_df['zone'] == 'Sprinting']['distance'].sum()
    hsr_dist_m = player_df[player_df['zone'] == 'High Speed Running']['distance'].sum()
    decel_count = player_df['hard_deceleration'].sum()
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="stCard">
            <div class="metric-label">🏃‍♂️ Total Distance</div>
            <div class="metric-value">{total_dist_km:.2f} <span style='font-size:1.25rem; font-weight:normal;'>km</span></div>
        </div>
        """, unsafe_style_html=True)
    with c2:
        st.markdown(f"""
        <div class="stCard">
            <div class="metric-label">⚡ Sprinting Distance (≥7.0 m/s)</div>
            <div class="metric-value" style="color:#f59e0b;">{sprint_dist_m:.1f} <span style='font-size:1.25rem; font-weight:normal;'>m</span></div>
        </div>
        """, unsafe_style_html=True)
    with c3:
        st.markdown(f"""
        <div class="stCard">
            <div class="metric-label">🚀 High Speed Running (≥5.5 m/s)</div>
            <div class="metric-value" style="color:#6ee7b7;">{hsr_dist_m:.1f} <span style='font-size:1.25rem; font-weight:normal;'>m</span></div>
        </div>
        """, unsafe_style_html=True)
    with c4:
        st.markdown(f"""
        <div class="stCard">
            <div class="metric-label">🛑 Hard Decelerations (≤-3 m/s²)</div>
            <div class="metric-value" style="color:#ef4444;">{decel_count}</div>
        </div>
        """, unsafe_style_html=True)
        
    # 2. Main Tabs
    t_fatigue, t_pitch, t_kinematic, t_raw = st.tabs([
        "📊 Fatigue Profile", 
        "🗺️ Tactical Pitch Map", 
        "📈 Kinematic Timeline", 
        "🔎 Raw Data Explorer"
    ])
    
    # T_FATIGUE: Fatigue Bar Chart
    with t_fatigue:
        st.subheader("Fatigue Decay: Sprint Distance per 15-Minute Quarter")
        st.markdown("Sports scientists track sprinting volume in 15-minute windows to identify late-game physical fatigue drop-offs.")
        
        # Bin match minutes into intervals
        bins = [0, 15, 30, 45, 60, 75, 90, 120]
        labels = ['0-15', '15-30', '30-45', '45-60', '60-75', '75-90', '90+']
        player_df['time_interval'] = pd.cut(player_df['match_minutes'], bins=bins, labels=labels, right=False)
        
        sprint_volume = player_df[player_df['zone'] == 'Sprinting'].groupby('time_interval', observed=False)['distance'].sum().reset_index()
        sprint_volume.rename(columns={'distance': 'sprint_distance'}, inplace=True)
        
        # Color mapping (green/teal for fresh, yellow for caution, red for fatigued)
        sprint_volume['color'] = [
            '#10b981', '#10b981', '#10b981',  # 0-15, 15-30, 30-45
            '#f59e0b', '#f59e0b',              # 45-60, 60-75
            '#ef4444', '#ef4444'               # 75-90, 90+
        ][:len(sprint_volume)]
        
        # Plotly Interactive Bar Chart
        fig = px.bar(
            sprint_volume,
            x='time_interval',
            y='sprint_distance',
            text='sprint_distance',
            labels={'time_interval': 'Match Quarter (Minutes)', 'sprint_distance': 'Sprinting Distance (m)'},
        )
        fig.update_traces(
            marker_color=sprint_volume['color'],
            texttemplate='%{text:.1f}m',
            textposition='outside',
            hovertemplate="Interval: <b>%{x} min</b><br>Sprint Distance: <b>%{y:.1f} m</b><extra></extra>"
        )
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#9ca3af',
            xaxis=dict(showgrid=False, linecolor='#1f2937'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.08)', title_standoff=15),
            margin=dict(t=30, b=10, l=10, r=10),
            height=450
        )
        st.plotly_chart(fig, use_container_width=True)
        
    # T_PITCH: Positional Heatmap
    with t_pitch:
        st.subheader("Tactical Pitch Density Map")
        st.markdown("Kernel Density Estimation (KDE) showing the zones where the player spent most of the match. Centered in meters.")
        
        # Check if we should filter by period or match minute range
        p_filter = st.radio("Filter Pitch Positions", ["Full Match", "First Half (0-45')", "Second Half (45-90')"], horizontal=True)
        
        if p_filter == "First Half (0-45')":
            filtered_positions = player_df[player_df['period_id'] == 1]
        elif p_filter == "Second Half (45-90')":
            filtered_positions = player_df[player_df['period_id'] == 2]
        else:
            filtered_positions = player_df
            
        if len(filtered_positions) > 0:
            fig, ax = plt.subplots(figsize=(10, 6.5), facecolor='#0b0f19')
            ax.set_facecolor('#0b0f19')
            
            # Setup pitch
            pitch = Pitch(
                pitch_type='custom', 
                pitch_length=105.0, 
                pitch_width=68.0, 
                pitch_color='#131b2e', 
                line_color='#334155',
                linewidth=1.2
            )
            pitch.draw(ax=ax)
            
            # Draw KDE heatmap
            sns.kdeplot(
                x=filtered_positions['x'],
                y=filtered_positions['y'],
                ax=ax,
                fill=True,
                cmap='rocket',
                alpha=0.6,
                thresh=0.08,
                levels=12,
                zorder=2
            )
            
            # Scatter coordinates for sprints overlay
            sprints_df = filtered_positions[filtered_positions['zone'] == 'Sprinting']
            if len(sprints_df) > 0:
                pitch.scatter(
                    sprints_df['x'], sprints_df['y'], 
                    ax=ax, s=15, color='#00f5d4', 
                    edgecolors='#0b0f19', linewidths=0.5, 
                    label='Sprinting Events', zorder=3
                )
                ax.legend(facecolor='#131b2e', edgecolor='#1f2937', labelcolor='#f3f4f6', loc='lower right')
                
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.warning("No tracking frames available for the selected range.")
            
    # T_KINEMATIC: Speed / Accel Time series
    with t_kinematic:
        st.subheader("Kinematic Performance Profile")
        st.markdown("Timeline showing running velocity (m/s) and acceleration (m/s²) over the match clock. Use the zoom/pan tools on the chart.")
        
        # Smooth line chart data to make it performant and readable
        sample_step = max(1, len(player_df) // 3000) # downsample to ~3000 points for Plotly speed
        downsampled_df = player_df.iloc[::sample_step]
        
        # Speed timeline
        fig_speed = go.Figure()
        fig_speed.add_trace(go.Scatter(
            x=downsampled_df['match_minutes'],
            y=downsampled_df['velocity'],
            mode='lines',
            name='Velocity (m/s)',
            line=dict(color='#10b981', width=1.5),
            hovertemplate="Time: <b>%{x:.2f} min</b><br>Speed: <b>%{y:.2f} m/s</b><extra></extra>"
        ))
        # Sprint threshold line
        fig_speed.add_shape(
            type="line", x0=0, y0=7.0, x1=90, y1=7.0,
            line=dict(color="#ef4444", width=1, dash="dash"),
            name="Sprint Threshold"
        )
        fig_speed.update_layout(
            title=dict(text="Running Speed (m/s)", font=dict(color='#ffffff')),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#9ca3af',
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)', linecolor='#1f2937'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.08)', title="m/s"),
            margin=dict(t=40, b=20, l=10, r=10),
            height=300
        )
        st.plotly_chart(fig_speed, use_container_width=True)
        
        # Acceleration timeline
        fig_accel = go.Figure()
        fig_accel.add_trace(go.Scatter(
            x=downsampled_df['match_minutes'],
            y=downsampled_df['acceleration'],
            mode='lines',
            name='Acceleration (m/s²)',
            line=dict(color='#3b82f6', width=1.2),
            hovertemplate="Time: <b>%{x:.2f} min</b><br>Accel: <b>%{y:.2f} m/s²</b><extra></extra>"
        ))
        # Decel threshold line
        fig_accel.add_shape(
            type="line", x0=0, y0=-3.0, x1=90, y1=-3.0,
            line=dict(color="#ef4444", width=1, dash="dash"),
            name="Hard Decel"
        )
        fig_accel.update_layout(
            title=dict(text="Acceleration & Deceleration (m/s²)", font=dict(color='#ffffff')),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#9ca3af',
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)', linecolor='#1f2937'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.08)', title="m/s²"),
            margin=dict(t=40, b=20, l=10, r=10),
            height=300
        )
        st.plotly_chart(fig_accel, use_container_width=True)
        
    # T_RAW: Data Viewer
    with t_raw:
        st.subheader("Kinematics Raw Data Inspector")
        st.markdown("Download and inspect the frame-by-frame calculations for distance, speed, acceleration, and intensity zones.")
        
        # Select columns to display
        show_cols = ['period_id', 'timestamp', 'frame_id', 'match_minutes', 'x', 'y', 'distance', 'velocity', 'acceleration', 'zone', 'hard_deceleration']
        
        # Display sample (e.g. first 1000 rows)
        st.dataframe(
            player_df[show_cols].head(1000),
            column_config={
                "timestamp": st.column_config.TimeColumn("Timestamp"),
                "match_minutes": st.column_config.NumberColumn("Clock (Min)", format="%.2f"),
                "x": st.column_config.NumberColumn("X (m)", format="%.2f"),
                "y": st.column_config.NumberColumn("Y (m)", format="%.2f"),
                "distance": st.column_config.NumberColumn("Distance (m)", format="%.3f"),
                "velocity": st.column_config.NumberColumn("Speed (m/s)", format="%.2f"),
                "acceleration": st.column_config.NumberColumn("Accel (m/s²)", format="%.2f"),
            },
            hide_index=True,
            use_container_width=True
        )
        
        # Download csv button
        csv_data = player_df[show_cols].head(5000).to_csv(index=False) # Cap at 5000 rows for download speed
        st.download_button(
            label="📥 Download Kinematics Data (CSV - First 5000 Frames)",
            data=csv_data,
            file_name=f"kinematics_{target_player}.csv",
            mime="text/csv"
        )
