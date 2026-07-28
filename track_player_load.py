#!/usr/bin/env python3
"""
Player Load Tracking & Fatigue Analysis
This script executes player load tracking logic on match tracking data:
1. Loads tracking data using Kloppy (standardizing the coordinate system to meters).
2. Performs kinematic feature engineering (calculates distance, velocity, acceleration).
3. Defines sports science load thresholds (Sprinting, High Speed Running, Decelerations).
4. Aggregates metrics and performs fatigue analysis (rolling 15-minute intervals).
5. Generates a premium sport-science visualization of the fatigue profile.
"""

import os
import argparse
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional

# Kloppy imports
import kloppy as tracking_parser
from kloppy.domain import (
    TrackingDataset, Metadata, Frame, Team, Player, 
    Point, PitchDimensions, Orientation, CoordinateSystem,
    Period, PlayerData, Ground, Dimension, MetricPitchDimensions,
    NormalizedPitchDimensions, Provider
)

def load_tracking_data(filepath: str, provider: str = "statsperform") -> TrackingDataset:
    """
    Load tracking data using kloppy. If filepath exists, attempts to load it.
    If the file does not exist, raises FileNotFoundError to trigger the synthetic generator.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Tracking file '{filepath}' not found.")
        
    # StatsPerform loading logic
    # StatsPerform (SportVU) tracking typically expects ma1_data (metadata/lineup)
    # and ma25_data (tracking coordinates). 
    # Since only a single file path is passed in the pseudocode, we will check
    # if a JSON metadata file exists next to it, or try to load.
    base_path, _ = os.path.splitext(filepath)
    meta_path = base_path + "_meta.json"
    
    if not os.path.exists(meta_path):
        # Look for any .json or .xml in the same directory to use as lineup metadata
        dir_name = os.path.dirname(filepath) or "."
        candidate_meta = [
            os.path.join(dir_name, f) for f in os.listdir(dir_name)
            if (f.endswith(".json") or f.endswith(".xml")) and f != "pseudocode.md"
        ]
        if candidate_meta:
            meta_path = candidate_meta[0]
        else:
            raise FileNotFoundError(
                f"Kloppy StatsPerform loader requires a lineup/metadata file (MA1 JSON/XML). "
                f"No metadata file found in directory '{dir_name}'."
            )
            
    print(f"Loading StatsPerform data using:\n  Lineup (MA1): {meta_path}\n  Tracking (MA25): {filepath}")
    from kloppy import statsperform
    return statsperform.load_tracking(ma1_data=meta_path, ma25_data=filepath)


def generate_synthetic_dataset(player_id: str = "Player_09", fps: float = 25.0, duration_mins: float = 90.0) -> TrackingDataset:
    """
    Generates a highly realistic, synthetic 90-minute tracking dataset at 25 FPS for a target player.
    Simulates high-intensity runs, deceleration events, and physical decline (fatigue) in the second half.
    """
    print(f"Generating synthetic match tracking dataset for target player: {player_id}")
    
    # 1. Create Team & Player
    team = Team(team_id="home", name="Home Team", ground=Ground.HOME)
    player = Player(player_id=player_id, team=team, jersey_no=9)
    
    # 2. Define match periods (first half and second half)
    half_duration_sec = 45 * 60
    p1 = Period(id=1, start_timestamp=datetime.timedelta(seconds=0), end_timestamp=datetime.timedelta(seconds=half_duration_sec))
    p2 = Period(id=2, start_timestamp=datetime.timedelta(seconds=half_duration_sec), end_timestamp=datetime.timedelta(seconds=half_duration_sec * 2))
    
    # Metadata using Normalized coordinates initially (to test coordinate standardization later)
    metadata = Metadata(
        pitch_dimensions=NormalizedPitchDimensions(pitch_length=105.0, pitch_width=68.0),
        frame_rate=fps,
        teams=[team],
        periods=[p1, p2],
        orientation=Orientation.NOT_SET,
        coordinate_system=None,
        flags=None,
        provider=None
    )
    
    frames_per_half = int(half_duration_sec * fps)
    total_frames = frames_per_half * 2
    dt = 1.0 / fps
    t = np.arange(total_frames) * dt
    
    # 3. Simulate velocity profile with sprints and fatigue
    np.random.seed(42)
    
    # Base velocity (jogging / walking) with noise
    base_velocity = 1.5 + 0.4 * np.sin(t / 12.0) + np.random.normal(0, 0.2, total_frames)
    base_velocity = np.clip(base_velocity, 0.2, 3.5)
    velocity = base_velocity.copy()
    
    # Define sprint start times in minutes (fatigue shows as fewer sprints in the second half)
    sprint_times_min = [
        # First half: high sprint frequency (14 sprints)
        1.5, 4.0, 7.5, 10.2, 13.0, 16.5, 20.0, 23.2, 26.5, 29.8, 33.0, 36.2, 39.5, 43.0,
        # Second half: lower sprint frequency (8 sprints)
        48.0, 52.5, 57.0, 62.2, 68.0, 74.0, 80.5, 87.0
    ]
    
    for st_min in sprint_times_min:
        st_sec = st_min * 60.0
        start_idx = int(st_sec * fps)
        if start_idx >= total_frames:
            continue
            
        # Sprints have: Acceleration phase, Peak phase, and Deceleration phase
        # Sprints in late game (fatigue) have lower peak speeds and shorter durations
        is_first_half = st_min < 45.0
        
        # Fatigue effects:
        if is_first_half:
            peak_speed = np.random.uniform(7.4, 8.8)
            sprint_duration = np.random.uniform(3.0, 5.0)
        else:
            # Late game speed and duration drop
            fatigue_factor = 1.0 - (st_min - 45.0) / 100.0  # slowly scale down from 1.0 to ~0.6
            peak_speed = np.random.uniform(7.0, 7.8) * fatigue_factor
            sprint_duration = np.random.uniform(2.0, 3.5) * fatigue_factor
            
        accel_frames = 25  # 1 second to accelerate
        peak_frames = int(sprint_duration * fps)
        decel_frames = 30  # ~1.2 seconds to decelerate back
        
        # 1) Acceleration
        for f in range(accel_frames):
            idx = start_idx + f
            if idx >= total_frames: break
            alpha = f / accel_frames
            velocity[idx] = base_velocity[idx] + alpha * (peak_speed - base_velocity[idx])
            
        # 2) Peak speed
        peak_start = start_idx + accel_frames
        for f in range(peak_frames):
            idx = peak_start + f
            if idx >= total_frames: break
            velocity[idx] = peak_speed + np.random.normal(0, 0.08)
            
        # 3) Deceleration (hard deceleration events)
        decel_start = peak_start + peak_frames
        for f in range(decel_frames):
            idx = decel_start + f
            if idx >= total_frames: break
            alpha = f / decel_frames
            velocity[idx] = peak_speed - alpha * (peak_speed - 1.0)
            
    # Smooth velocity profile for realistic movements
    velocity_series = pd.Series(velocity)
    velocity_smoothed = velocity_series.rolling(window=10, min_periods=1, center=True).mean().values
    
    # Calculate step distances
    distances = velocity_smoothed * dt
    
    # 4. Simulate coordinate path (random walk steered to stay on pitch)
    x = np.zeros(total_frames)
    y = np.zeros(total_frames)
    x[0], y[0] = 52.5, 34.0  # Start at pitch center
    
    theta = np.random.uniform(0, 2*np.pi)
    for i in range(1, total_frames):
        theta += np.random.normal(0, 0.18)  # random angle walk
        
        dx = distances[i] * np.cos(theta)
        dy = distances[i] * np.sin(theta)
        
        nx = x[i-1] + dx
        ny = y[i-1] + dy
        
        # Keep inside bounds (105m x 68m)
        if nx < 1.0 or nx > 104.0:
            theta = np.pi - theta
            nx = np.clip(nx, 1.0, 104.0)
        if ny < 1.0 or ny > 67.0:
            theta = -theta
            ny = np.clip(ny, 1.0, 67.0)
            
        x[i] = nx
        y[i] = ny
        
    # Scale coordinates to [0, 1] for normalized system
    x_norm = x / 105.0
    y_norm = y / 68.0
    
    # 5. Build frames list
    frames = []
    for i in range(total_frames):
        period = p1 if i < frames_per_half else p2
        period_frame_idx = i if i < frames_per_half else i - frames_per_half
        timestamp = datetime.timedelta(seconds=period_frame_idx * dt)
        
        frames.append(Frame(
            frame_id=i + 1,
            timestamp=timestamp,
            period=period,
            statistics=[],
            ball_owning_team=None,
            ball_state=None,
            players_data={player: PlayerData(coordinates=Point(x=x_norm[i], y=y_norm[i]))},
            ball_coordinates=None,
            other_data={}
        ))
        
    return TrackingDataset(metadata=metadata, records=frames)


def main():
    parser = argparse.ArgumentParser(description="Player Load Tracking & Fatigue Analysis Script")
    parser.add_argument("--file", type=str, default="match_tracking_data.dat", help="Path to tracking data file")
    parser.add_argument("--provider", type=str, default="statsperform", help="Tracking data provider")
    parser.add_argument("--player", type=str, default="Player_09", help="Target player ID")
    parser.add_argument("--use-metrica", action="store_true", help="Download and use remote Metrica open tracking dataset")
    args = parser.parse_args()
    
    target_player = args.player
    
    # --- 1. DATA LOADING ---
    dataset = None
    if args.use_metrica:
        print("Loading remote Metrica open tracking data...")
        from kloppy import metrica
        # Load match 1 (default)
        dataset = metrica.load_open_data(match_id=1)
        # Metrica target player could be e.g. "home_11" or "away_25". Adjust to default if target_player doesn't exist
        available_players = [p.player_id for p in dataset.metadata.teams[0].players] + \
                            [p.player_id for p in dataset.metadata.teams[1].players]
        if target_player not in available_players:
            target_player = available_players[0]
            print(f"Target player not in Metrica. Switched to '{target_player}'")
    else:
        try:
            dataset = load_tracking_data(args.file, provider=args.provider)
        except Exception as e:
            print(f"Unable to load tracking file: {e}")
            dataset = generate_synthetic_dataset(target_player)
            
    # --- 2. COORDINATE STANDARDIZATION ---
    # Standardize coordinate system to meters (105m x 68m pitch)
    print("Standardizing coordinate system to meters (105m x 68m)...")
    to_pitch_dimensions = MetricPitchDimensions(
        x_dim=Dimension(0, 105),
        y_dim=Dimension(0, 68),
        standardized=False,
        pitch_length=105.0,
        pitch_width=68.0
    )
    dataset = dataset.transform(to_pitch_dimensions=to_pitch_dimensions)
    
    # Extract frame rate from dataset
    frame_rate = dataset.metadata.frame_rate
    if not frame_rate:
        frame_rate = 25.0
    delta_time = 1.0 / frame_rate
    print(f"Dataset frame rate: {frame_rate} FPS (delta_time = {delta_time:.4f} seconds)")
    
    # --- 3. EXPORT TO DF & DATA FILTERING ---
    print("Converting dataset to Pandas DataFrame...")
    df = dataset.to_df()
    
    x_col = f"{target_player}_x"
    y_col = f"{target_player}_y"
    
    if x_col not in df.columns or y_col not in df.columns:
        print(f"Error: Target player columns '{x_col}' / '{y_col}' not found in DataFrame.")
        print(f"Available columns: {df.columns.tolist()[:15]}...")
        return
        
    # Select player's frames and drop coordinates with NaN values (e.g. when player is off pitch)
    player_df = df[['period_id', 'timestamp', 'frame_id', x_col, y_col]].dropna().copy()
    player_df.rename(columns={x_col: 'x', y_col: 'y'}, inplace=True)
    
    # --- 4. KINEMATIC FEATURE ENGINEERING (Vectorized) ---
    print("Calculating kinematic features...")
    
    # Distance (Euclidean)
    player_df['delta_x'] = player_df['x'].diff()
    player_df['delta_y'] = player_df['y'].diff()
    player_df['distance'] = np.sqrt(player_df['delta_x']**2 + player_df['delta_y']**2)
    player_df['distance'] = player_df['distance'].fillna(0.0)
    
    # Velocity (Meters per Second)
    player_df['velocity'] = player_df['distance'] / delta_time
    
    # Acceleration (Meters per Second Squared)
    player_df['delta_v'] = player_df['velocity'].diff()
    player_df['acceleration'] = player_df['delta_v'] / delta_time
    player_df['acceleration'] = player_df['acceleration'].fillna(0.0)
    
    # --- 5. PERFORMANCE SCIENCE: DEFINE LOAD THRESHOLDS ---
    print("Applying sports science load thresholds...")
    
    # Velocity Zones (Sprinting >= 7.0 m/s, High Speed Running >= 5.5 m/s)
    conditions = [
        (player_df['velocity'] >= 7.0),
        (player_df['velocity'] >= 5.5) & (player_df['velocity'] < 7.0)
    ]
    choices = ['Sprinting', 'High Speed Running']
    player_df['zone'] = np.select(conditions, choices, default='Low/Moderate Intensity')
    
    # Hard Decelerations flag (acceleration <= -3.0 m/s^2)
    player_df['hard_deceleration'] = (player_df['acceleration'] <= -3.0).astype(int)
    
    # --- 6. AGGREGATION & FATIGUE ANALYSIS ---
    total_distance_m = player_df['distance'].sum()
    total_decelerations = player_df['hard_deceleration'].sum()
    
    print("\n--- Match Summary Statistics ---")
    print(f"Target Player:        {target_player}")
    print(f"Total Distance:       {total_distance_m / 1000.0:.3f} km")
    print(f"Hard Decelerations:   {total_decelerations}")
    
    # Calculate match clock (minutes)
    # Correctly account for periods (1st half vs 2nd half)
    # Convert timedelta column to total seconds
    player_df['timestamp_seconds'] = player_df['timestamp'].dt.total_seconds()
    
    # Calculate elapsed match minutes
    # If period_id == 2, we start from 45.0 minutes
    player_df['match_minutes'] = np.where(
        player_df['period_id'] == 2,
        45.0 + player_df['timestamp_seconds'] / 60.0,
        player_df['timestamp_seconds'] / 60.0
    )
    
    # Bin match minutes into 15-minute intervals
    bins = [0, 15, 30, 45, 60, 75, 90, 120]
    labels = ['0-15', '15-30', '30-45', '45-60', '60-75', '75-90', '90+']
    player_df['time_interval'] = pd.cut(player_df['match_minutes'], bins=bins, labels=labels, right=False)
    
    # Sprint distance aggregate
    sprint_volume = player_df[player_df['zone'] == 'Sprinting'].groupby('time_interval', observed=False)['distance'].sum().reset_index()
    sprint_volume.rename(columns={'distance': 'sprint_distance'}, inplace=True)
    
    # Print interval table
    print("\n--- Sprint Distance per 15 Min ---")
    for _, row in sprint_volume.iterrows():
        print(f"  {row['time_interval']}: {row['sprint_distance']:.1f} m")
    print("---------------------------------")
    
    # --- 7. PREMIUM VISUALIZATION ---
    print("\nGenerating fatigue profile visualization...")
    
    # Design colors
    bg_color = '#0B0F19'      # Deep premium dark background
    card_color = '#131B2E'    # Slightly lighter dark blue for cards
    accent_green = '#10B981'  # Fresh teal/green
    accent_yellow = '#F59E0B' # Alert yellow
    accent_red = '#EF4444'    # Warning red
    text_color = '#F3F4F6'    # Soft white for readability
    muted_text = '#9CA3AF'    # Light gray for labels
    
    fig, ax = plt.subplots(figsize=(10, 6.5), facecolor=bg_color)
    ax.set_facecolor(bg_color)
    
    # Define bar colors indicating fatigue decline (Green -> Yellow -> Red)
    # The categories are: 0-15, 15-30, 30-45, 45-60, 60-75, 75-90, 90+
    bar_colors = [
        accent_green,  # 0-15
        accent_green,  # 15-30
        accent_green,  # 30-45
        accent_yellow, # 45-60
        accent_yellow, # 60-75
        accent_red,    # 75-90
        accent_red     # 90+
    ]
    
    # Plot bars
    bars = ax.bar(
        sprint_volume['time_interval'],
        sprint_volume['sprint_distance'],
        color=bar_colors[:len(sprint_volume)],
        edgecolor=bg_color,
        width=0.6,
        zorder=3
    )
    
    # Add values on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}m",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 6),  # 6 points vertical offset
            textcoords="offset points",
            ha='center', va='bottom',
            color=text_color,
            fontsize=10,
            weight='semibold'
        )
        
    # Title & Labels
    ax.set_title(
        f"Fatigue Profile: Sprint Distance per 15 Min ({target_player})",
        color=text_color,
        fontsize=16,
        pad=24,
        weight='bold',
        loc='left'
    )
    
    # Subtitle overlay using subtitle
    ax.text(
        -0.5, ax.get_ylim()[1] * 1.05,
        "Identifies late-game athletic decline by tracking metric meters covered in high-intensity velocity zones",
        color=muted_text,
        fontsize=10.5,
        style='italic'
    )
    
    ax.set_ylabel("Sprint Distance (Meters)", color=muted_text, fontsize=12, labelpad=12)
    ax.set_xlabel("Match Minutes", color=muted_text, fontsize=12, labelpad=12)
    
    # Styling Axes
    ax.tick_params(colors=muted_text, labelsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#1F2937')
    ax.spines['bottom'].set_color('#1F2937')
    
    # Grid lines (horizontal only, behind bars)
    ax.yaxis.grid(True, linestyle='--', alpha=0.1, color='#FFFFFF', zorder=0)
    
    # Add summary statistics text card on the top right
    summary_text = (
        f"MATCH REPORT\n"
        f"Player: {target_player}\n"
        f"Total Distance: {total_distance_m / 1000.0:.2f} km\n"
        f"Sprinting Distance: {player_df[player_df['zone'] == 'Sprinting']['distance'].sum():.0f} m\n"
        f"High Speed Running: {player_df[player_df['zone'] == 'High Speed Running']['distance'].sum():.0f} m\n"
        f"Hard Decelerations: {total_decelerations}"
    )
    
    ax.text(
        0.96, 0.94, summary_text,
        transform=ax.transAxes,
        color=text_color,
        fontsize=9.5,
        weight='medium',
        va='top', ha='right',
        bbox=dict(
            boxstyle='round,pad=0.8',
            facecolor=card_color,
            edgecolor='#1F2937',
            alpha=0.85
        )
    )
    
    # Tight layout and save
    plt.tight_layout()
    output_image = "player_fatigue_profile.png"
    plt.savefig(output_image, dpi=300, facecolor=bg_color)
    print(f"Fatigue profile chart successfully saved to: {output_image}")
    plt.close()

if __name__ == "__main__":
    main()
