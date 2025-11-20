#!/usr/bin/env python3
"""
Batch process camera understanding for all scenes processed by Pi3 pipeline.
Updates processing_metadata.json files with natural language camera motion descriptions.
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from tqdm import tqdm


def describe_camera_motion(extr1: np.ndarray, extr2: np.ndarray) -> str:
    """
    Describe camera motion between two views using world-space camera centers.

    Args:
        extr1, extr2: 4x4 or 3x4 camera-to-world matrices [R|t] (OpenCV convention)

    Returns:
        Direction string describing the two most significant motion axes
    """
    # Handle both 4x4 and 3x4 formats
    if extr1.shape[0] == 4:
        R1, t1 = extr1[:3, :3], extr1[:3, 3]
        R2, t2 = extr2[:3, :3], extr2[:3, 3]
    else:
        R1, t1 = extr1[:, 0:3], extr1[:, 3]
        R2, t2 = extr2[:, 0:3], extr2[:, 3]

    # Recover camera centres in world coords
    # For camera-to-world matrices [R|t], the camera center is simply t
    C1_world = t1
    C2_world = t2

    # World-space displacement between the two views
    d_world = C2_world - C1_world  # vector from cam 1 → cam 2

    # Express displacement in the first-camera's local frame
    # R1 is camera-to-world rotation, so R1.T transforms world to camera
    d_cam1 = R1.T @ d_world

    # Extract all three components
    dx = d_cam1[0]  # +x = right, -x = left
    dy = d_cam1[1]  # +y = down, -y = up (OpenCV convention)
    dz = d_cam1[2]  # +z = forward, -z = backward

    # Create list of (magnitude, direction_name) tuples
    motion_components = []
    
    if abs(dx) > 0.001:
        motion_components.append((abs(dx), "right" if dx > 0 else "left"))
    
    if abs(dy) > 0.001:
        motion_components.append((abs(dy), "down" if dy > 0 else "up"))
    
    if abs(dz) > 0.001:
        motion_components.append((abs(dz), "forward" if dz > 0 else "backward"))

    # Sort by magnitude in descending order and take top 2
    motion_components.sort(key=lambda x: x[0], reverse=True)
    movements = [direction for _, direction in motion_components[:2]]
    
    # Build the description string
    if not movements:
        return "No significant movement"
    
    if len(movements) == 1:
        return f"The camera moved {movements[0]}"
    else:  # len(movements) == 2
        return f"From the first frame to the second frame, the camera moved majorly in the direction of {movements[0]} and minorly in the direction of {movements[1]}"


def generate_camera_descriptions(metadata: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Generate natural language descriptions for camera motion between consecutive frames.

    Args:
        metadata: Processing metadata dictionary containing camera poses

    Returns:
        List of motion descriptions between consecutive camera pairs
    """
    extrinsics = metadata["camera_poses"]["extrinsic"]

    if len(extrinsics) < 2:
        return []

    descriptions = []

    # Process consecutive pairs
    for i in range(len(extrinsics) - 1):
        extr1 = np.asarray(extrinsics[i], dtype=float)
        extr2 = np.asarray(extrinsics[i + 1], dtype=float)

        motion_desc = describe_camera_motion(extr1, extr2)

        descriptions.append({
            "from_frame": i,
            "to_frame": i + 1,
            "motion_description": motion_desc,
            "camera_pair": f"{i} -> {i+1}"
        })

    return descriptions


def process_scene_metadata(scene_id: str, base_output_path: str, force_update: bool = False) -> bool:
    """
    Process a single scene's metadata and add camera understanding descriptions.

    Args:
        scene_id: Scene identifier
        base_output_path: Base path for processed data
        force_update: Force update even if camera_in_language already exists

    Returns:
        True if successful, False otherwise
    """
    
    base_out_path = "/data/Datasets/MindCube/mmsi-bench/scripts/results/reconstruction"
    metadata_path = Path(base_out_path) / (str(scene_id) + "/processing_metadata.json")

    if not metadata_path.exists():
        print(f"Warning: Metadata file not found for scene {scene_id}: {metadata_path}")
        return False

    try:
        # Load existing metadata
        with metadata_path.open('r') as f:
            metadata = json.load(f)

        # Check if camera understanding already exists
        if "camera_in_language" in metadata and not force_update:
            return True

        # Generate camera descriptions
        camera_descriptions = generate_camera_descriptions(metadata)

        if not camera_descriptions:
            print(f"Scene {scene_id}: Insufficient camera poses for motion analysis")
            return False

        # Add camera understanding to metadata
        summary = f"Camera motion analysis for {len(camera_descriptions)} consecutive frame pairs"

        metadata["camera_in_language"] = {
            "num_motions": len(camera_descriptions),
            "motion_descriptions": camera_descriptions,
            "summary": summary
        }

        # Save updated metadata
        with metadata_path.open('w') as f:
            json.dump(metadata, f, indent=2)

        return True

    except Exception as e:
        print(f"✗ Scene {scene_id}: Error processing metadata - {str(e)}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Add camera motion descriptions to Pi3 processed scenes")
    parser.add_argument("--parquet_path", type=str,
                       default="/data/zhanpeng/weight/hub/datasets--RunsenXu--MMSI-Bench/snapshots/ec7c92bfaf7728fcca1d61e3e224e190af309436/MMSI_Bench.parquet",
                       help="Path to MMSI-Bench parquet file")
    parser.add_argument("--base_output_path", type=str,
                       default="/data/Datasets/MindCube/mmsi-bench/scripts/results/reconstruction",
                       help="Base path for processed data (Pi3 output)")
    parser.add_argument("--start_idx", type=int, default=0,
                       help="Starting index for processing")
    parser.add_argument("--end_idx", type=int, default=None,
                       help="Ending index for processing (None for all)")
    parser.add_argument("--force_update", action="store_true", default =True,
                       help="Force update even if camera_in_language already exists")

    args = parser.parse_args()

    if not os.path.exists(args.parquet_path):
        raise ValueError(f"Parquet file not found: {args.parquet_path}")

    print(f"Processing parquet file: {args.parquet_path}")
    print(f"Base output path: {args.base_output_path}")
    print(f"Force update: {args.force_update}")
    print("="*60)

    # Load dataset
    df = pd.read_parquet(args.parquet_path)
    print(f"Loaded dataset with {len(df)} samples")

    # Apply index filtering
    if args.end_idx is None:
        args.end_idx = len(df)
    df_subset = df.iloc[args.start_idx:args.end_idx]
    print(f"Processing samples {args.start_idx} to {args.end_idx-1} ({len(df_subset)} samples)")

    # Process scenes
    successful_count = 0
    skipped_count = 0
    failed_count = 0

    pbar = tqdm(total=len(df_subset), desc="Adding camera descriptions", unit="scene")

    for idx, row in df_subset.iterrows():
        scene_id = row['id']

        # Check if metadata file exists
        metadata_path = Path(args.base_output_path) / (str(scene_id) + "/processing_metadata.json")
        if not metadata_path.exists():
            failed_count += 1
            pbar.update(1)
            continue

        # Check if already processed (when not forcing update)
        if not args.force_update:
            with metadata_path.open('r') as f:
                existing_metadata = json.load(f)
            if "camera_in_language" in existing_metadata:
                skipped_count += 1
                pbar.update(1)
                continue

        success = process_scene_metadata(scene_id, args.base_output_path, args.force_update)

        if success:
            successful_count += 1
            pbar.set_postfix({
                'Success': successful_count,
                'Skipped': skipped_count,
                'Failed': failed_count
            })
        else:
            failed_count += 1

        pbar.update(1)

    pbar.close()

    print(f"\n=== Camera Understanding Complete ===")
    print(f"Total scenes processed: {len(df_subset)}")
    print(f"Successfully updated: {successful_count}")
    print(f"Skipped (already exists): {skipped_count}")
    print(f"Failed: {failed_count}")


if __name__ == "__main__":
    main()
