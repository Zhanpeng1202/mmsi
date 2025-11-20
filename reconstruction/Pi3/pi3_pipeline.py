#!/usr/bin/env python3

import os
import glob
import json
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
import argparse
from datetime import datetime
import threading
import queue
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from PIL import Image
from io import BytesIO
import pandas as pd

from pi3.models.pi3 import Pi3
from pi3.utils.basic import load_images_as_tensor, write_ply
from pi3.utils.geometry import depth_edge


class Pi3Processor:
    def __init__(self, device="cuda", seed=42, ckpt=None):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.seed = seed
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

        # Set seeds
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # Initialize model
        print(f"Loading Pi3 model...")
        if ckpt is not None:
            self.model = Pi3().to(self.device).eval()
            if ckpt.endswith('.safetensors'):
                from safetensors.torch import load_file
                weight = load_file(ckpt)
            else:
                weight = torch.load(ckpt, map_location=self.device, weights_only=False)
            self.model.load_state_dict(weight)
        else:
            self.model = Pi3.from_pretrained("yyfz233/Pi3").to(self.device).eval()

        print(f"Pi3 Processor initialized on {self.device}")

    def process_images_from_bytes(self, images_data, output_dir=None, conf_threshold=0.1,
                                  depth_edge_rtol=0.03, interval=1, pixel_limit=255000,
                                  sample_id=None):
        """
        Process a list of image bytes with Pi3 and return camera poses and point cloud.

        Args:
            images_data: List of image bytes
            output_dir: Directory to save outputs (optional)
            conf_threshold: Confidence threshold for point filtering
            depth_edge_rtol: Relative tolerance for depth edge detection
            interval: Sampling interval for images
            pixel_limit: Maximum number of pixels (controls image resolution)
            sample_id: Sample ID for metadata

        Returns:
            dict: Contains camera poses, point cloud data, and metadata
        """
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        print(f"Processing {len(images_data)} images from bytes with interval={interval}")

        # Create temporary directory and save image bytes to files
        temp_dir = tempfile.mkdtemp()
        try:
            # Save image bytes to temporary files
            temp_image_paths = []
            for i, img_bytes in enumerate(images_data):
                # Detect image format
                img = Image.open(BytesIO(img_bytes))
                format_lower = img.format.lower() if img.format else 'png'
                ext = f".{format_lower}"

                # Save to temp file
                temp_path = os.path.join(temp_dir, f"{i:06d}{ext}")
                with open(temp_path, 'wb') as f:
                    f.write(img_bytes)
                temp_image_paths.append(temp_path)

            # Apply interval sampling
            sampled_paths = temp_image_paths[::interval]

            # Load images as tensor
            images = load_images_as_tensor(temp_dir, interval=interval, PIXEL_LIMIT=pixel_limit).to(self.device)

            if len(images) == 0:
                raise ValueError("No images loaded")

            # Run Pi3 inference
            camera_poses, points_3d, points_rgb, local_points, conf = self._run_pi3(
                images, conf_threshold, depth_edge_rtol
            )

            # Check for zero points and raise exception if found
            if len(points_3d) == 0:
                raise ValueError("Scene failed: Zero valid 3D points after unprojection and filtering")

            # Extract intrinsics from local points and camera poses
            intrinsics = self._extract_intrinsics(local_points, images.shape[-2:])

            # Prepare results dictionary
            results = {
                'timestamp': datetime.now().isoformat(),
                'sample_id': sample_id,
                'num_images': len(camera_poses),
                'camera_poses': {
                    'extrinsic': camera_poses.tolist(),  # Camera-to-world matrices
                    'intrinsic': intrinsics.tolist()
                },
                'point_cloud': None,
                'point_cloud_path': None,
                'processing_params': {
                    'conf_threshold': conf_threshold,
                    'depth_edge_rtol': depth_edge_rtol,
                    'interval': interval,
                    'pixel_limit': pixel_limit
                }
            }

            # Save outputs if output directory is provided
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)

                # Save camera matrices
                camera_path = os.path.join(output_dir, "camera_matrices.npz")
                np.savez(camera_path,
                        extrinsic=camera_poses,
                        intrinsic=intrinsics,
                        image_names=[f"{i:06d}" for i in range(len(camera_poses))])

                # Save point cloud
                point_cloud_path = os.path.join(output_dir, "points.ply")
                write_ply(points_3d, points_rgb, point_cloud_path)
                results['point_cloud_path'] = point_cloud_path

                # Save metadata
                metadata_path = os.path.join(output_dir, "processing_metadata.json")
                with open(metadata_path, 'w') as f:
                    json.dump(results, f, indent=2)

                print(f"Results saved to {output_dir}")
                print(f"Camera matrices saved to: {camera_path}")
                print(f"Point cloud saved to: {point_cloud_path}")

            # Add point cloud data to results
            results['point_cloud'] = {
                'points': points_3d.tolist(),
                'colors': points_rgb.tolist() if points_rgb is not None else None,
                'num_points': len(points_3d)
            }

            return results

        finally:
            # Clean up temporary directory
            if os.path.exists(temp_dir):
                import shutil
                shutil.rmtree(temp_dir)

    def process_images(self, image_paths, output_dir=None, conf_threshold=0.1,
                      depth_edge_rtol=0.03, interval=1, pixel_limit=255000):
        """
        Process a list of image paths with Pi3 and return camera poses and point cloud.

        Args:
            image_paths: List of paths to images
            output_dir: Directory to save outputs (optional)
            conf_threshold: Confidence threshold for point filtering
            depth_edge_rtol: Relative tolerance for depth edge detection
            interval: Sampling interval for images
            pixel_limit: Maximum number of pixels (controls image resolution)

        Returns:
            dict: Contains camera poses, point cloud data, and metadata
        """
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        print(f"Processing {len(image_paths)} images with interval={interval}")

        # Load and preprocess images using Pi3's utility
        # Create a temporary directory with symlinks for interval sampling
        temp_dir = None
        if interval > 1:
            import tempfile
            temp_dir = tempfile.mkdtemp()
            sampled_paths = image_paths[::interval]
            for i, img_path in enumerate(sampled_paths):
                link_path = os.path.join(temp_dir, f"{i:06d}{Path(img_path).suffix}")
                os.symlink(os.path.abspath(img_path), link_path)
            load_path = temp_dir
        else:
            # If all images are in same directory and interval=1, use the directory
            parent_dirs = set([os.path.dirname(p) for p in image_paths])
            if len(parent_dirs) == 1:
                load_path = list(parent_dirs)[0]
            else:
                # Create temp directory with symlinks
                import tempfile
                temp_dir = tempfile.mkdtemp()
                for i, img_path in enumerate(image_paths):
                    link_path = os.path.join(temp_dir, f"{i:06d}{Path(img_path).suffix}")
                    os.symlink(os.path.abspath(img_path), link_path)
                load_path = temp_dir

        try:
            # Load images as tensor (automatically handles resizing)
            images = load_images_as_tensor(load_path, interval=1, PIXEL_LIMIT=pixel_limit).to(self.device)

            if len(images) == 0:
                raise ValueError("No images loaded")

            # Run Pi3 inference
            camera_poses, points_3d, points_rgb, local_points, conf = self._run_pi3(
                images, conf_threshold, depth_edge_rtol
            )

            # Check for zero points and raise exception if found
            if len(points_3d) == 0:
                raise ValueError("Scene failed: Zero valid 3D points after unprojection and filtering")

            # Extract intrinsics from local points and camera poses
            intrinsics = self._extract_intrinsics(local_points, images.shape[-2:])

            # Prepare results dictionary
            results = {
                'timestamp': datetime.now().isoformat(),
                'image_paths': image_paths[::interval] if interval > 1 else image_paths,
                'num_images': len(camera_poses),
                'camera_poses': {
                    'extrinsic': camera_poses.tolist(),  # Camera-to-world matrices
                    'intrinsic': intrinsics.tolist()
                },
                'point_cloud': None,
                'point_cloud_path': None,
                'processing_params': {
                    'conf_threshold': conf_threshold,
                    'depth_edge_rtol': depth_edge_rtol,
                    'interval': interval,
                    'pixel_limit': pixel_limit
                }
            }

            # Save outputs if output directory is provided
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)

                # Save camera matrices
                camera_path = os.path.join(output_dir, "camera_matrices.npz")
                np.savez(camera_path,
                        extrinsic=camera_poses,
                        intrinsic=intrinsics,
                        image_names=[os.path.basename(p) for p in (image_paths[::interval] if interval > 1 else image_paths)])

                # Save point cloud
                point_cloud_path = os.path.join(output_dir, "points.ply")
                write_ply(points_3d, points_rgb, point_cloud_path)
                results['point_cloud_path'] = point_cloud_path

                # Save metadata
                metadata_path = os.path.join(output_dir, "processing_metadata.json")
                with open(metadata_path, 'w') as f:
                    json.dump(results, f, indent=2)

                print(f"Results saved to {output_dir}")
                print(f"Camera matrices saved to: {camera_path}")
                print(f"Point cloud saved to: {point_cloud_path}")

            # Add point cloud data to results
            results['point_cloud'] = {
                'points': points_3d.tolist(),
                'colors': points_rgb.tolist() if points_rgb is not None else None,
                'num_points': len(points_3d)
            }

            return results

        finally:
            # Clean up temporary directory
            if temp_dir and os.path.exists(temp_dir):
                import shutil
                shutil.rmtree(temp_dir)

    def _run_pi3(self, images, conf_threshold, depth_edge_rtol):
        """Run Pi3 model inference"""
        print("Running Pi3 model inference...")

        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=self.dtype):
                # Add batch dimension: (N, 3, H, W) -> (1, N, 3, H, W)
                res = self.model(images[None])

        # Extract results
        points = res['points'][0]  # (N, H, W, 3)
        local_points = res['local_points'][0]  # (N, H, W, 3)
        conf = res['conf'][0]  # (N, H, W, 1)
        camera_poses = res['camera_poses'][0]  # (N, 4, 4)

        # Process mask for point cloud filtering
        masks = torch.sigmoid(conf[..., 0]) > conf_threshold
        non_edge = ~depth_edge(local_points[..., 2], rtol=depth_edge_rtol)
        masks = torch.logical_and(masks, non_edge)

        # Get RGB colors for points (resize images to match point resolution)
        H, W = points.shape[1:3]
        points_rgb = F.interpolate(
            images, size=(H, W),
            mode="bilinear", align_corners=False
        )
        points_rgb = points_rgb.permute(0, 2, 3, 1)  # (N, H, W, 3)

        # Filter points using mask
        points_3d = points[masks].cpu().numpy()
        points_rgb = points_rgb[masks].cpu().numpy()

        return (camera_poses.cpu().numpy(),
                points_3d,
                points_rgb,
                local_points.cpu().numpy(),
                conf.cpu().numpy())

    def _extract_intrinsics(self, local_points, image_size):
        """
        Extract intrinsic matrices from local points.
        This creates a rough estimate based on the local point maps.

        Args:
            local_points: (N, H, W, 3) local point maps
            image_size: (H, W) original image size

        Returns:
            intrinsics: (N, 3, 3) intrinsic matrices
        """
        N = local_points.shape[0]
        H, W = local_points.shape[1:3]

        # Create intrinsic matrices
        # Using a simple pinhole camera model assumption
        # focal length is estimated as the image diagonal
        focal_length = np.sqrt(H**2 + W**2)

        intrinsics = np.zeros((N, 3, 3))
        for i in range(N):
            intrinsics[i] = np.array([
                [focal_length, 0, W / 2],
                [0, focal_length, H / 2],
                [0, 0, 1]
            ])

        return intrinsics


def process_dataset_row(processor, row, base_output_path,
                        conf_threshold, depth_edge_rtol, interval, pixel_limit):
    """Process a single dataset row from HuggingFace dataset"""
    sample_id = row['id']
    images_data = row['images']  # This is a list of image bytes
    question = row.get('question', '')
    question_type = row.get('question_type', '')
    answer = row.get('answer', '')
    thought = row.get('thought', '')

    if images_data is None or len(images_data) == 0:
        print(f"No valid images found for sample {sample_id}")
        return {
            'sample_id': sample_id,
            'status': 'failed',
            'reason': 'No valid images found',
            'question': question,
            'question_type': question_type
        }

    # Create output directory for this sample
    output_dir = os.path.join(base_output_path, str(sample_id))

    try:
        print(f"Processing sample {sample_id} with {len(images_data)} images")
        results = processor.process_images_from_bytes(
            images_data, output_dir,
            conf_threshold=conf_threshold,
            depth_edge_rtol=depth_edge_rtol,
            interval=interval,
            pixel_limit=pixel_limit,
            sample_id=sample_id
        )
        results['sample_id'] = sample_id
        results['question'] = question
        results['question_type'] = question_type
        results['answer'] = answer
        results['thought'] = thought
        results['status'] = 'success'
        return results
    except Exception as e:
        error_msg = str(e)
        print(f"Error processing sample {sample_id}: {error_msg}")
        # Mark as failed with specific reason
        return {
            'sample_id': sample_id,
            'status': 'failed',
            'reason': error_msg,
            'question': question,
            'question_type': question_type
        }


def worker_thread(gpu_id, task_queue, result_queue, base_output_path,
                 conf_threshold, depth_edge_rtol, interval, pixel_limit, seed, ckpt):
    """Worker thread function that processes dataset rows on a specific GPU"""
    device = f"cuda:{gpu_id}"
    print(f"Worker thread started on {device}")

    try:
        processor = Pi3Processor(device=device, seed=seed + gpu_id, ckpt=ckpt)
    except Exception as e:
        print(f"Failed to initialize processor on {device}: {e}")
        return

    while True:
        try:
            row = task_queue.get(timeout=1)
            if row is None:
                break

            print(f"[GPU {gpu_id}] Processing sample: {row['id']}")
            result = process_dataset_row(
                processor, row, base_output_path,
                conf_threshold, depth_edge_rtol, interval, pixel_limit
            )
            result['gpu_id'] = gpu_id
            result_queue.put(result)
            task_queue.task_done()

        except queue.Empty:
            continue
        except Exception as e:
            print(f"[GPU {gpu_id}] Error processing sample: {e}")
            if 'row' in locals():
                error_result = {
                    'sample_id': row.get('id', 'unknown'),
                    'status': 'failed',
                    'reason': str(e),
                    'gpu_id': gpu_id
                }
                result_queue.put(error_result)
            task_queue.task_done()


def process_batch_multithreaded(parquet_path, base_output_path,
                               gpu_ids, conf_threshold, depth_edge_rtol, interval,
                               pixel_limit, seed, ckpt, start_idx=0, end_idx=None):
    """Process HuggingFace dataset using multiple threads on different GPUs"""

    if not gpu_ids:
        gpu_ids = [0]

    print(f"Starting multi-threaded processing on GPUs: {gpu_ids}")

    # Load dataset
    df = pd.read_parquet(parquet_path)
    print(f"Loaded dataset with {len(df)} samples")

    # Apply index filtering
    if end_idx is None:
        end_idx = len(df)
    df_subset = df.iloc[start_idx:end_idx]
    print(f"Processing samples {start_idx} to {end_idx-1} ({len(df_subset)} samples)")

    task_queue = queue.Queue()
    result_queue = queue.Queue()

    # Load samples into queue
    for idx, row in df_subset.iterrows():
        task_queue.put(row)

    total_samples = len(df_subset)
    print(f"Loaded {total_samples} samples for processing")

    threads = []
    for gpu_id in gpu_ids:
        for _ in range(gpu_ids.count(gpu_id)):
            thread = threading.Thread(
                target=worker_thread,
                args=(gpu_id, task_queue, result_queue,
                     base_output_path, conf_threshold, depth_edge_rtol,
                     interval, pixel_limit, seed, ckpt)
            )
            thread.daemon = True
            thread.start()
            threads.append(thread)

    print(f"Started {len(threads)} worker threads")

    processed_count = 0
    successful_count = 0
    failed_results = []

    # Initialize progress bar
    pbar = tqdm(total=total_samples, desc="Processing samples", unit="sample")

    while processed_count < total_samples:
        try:
            result = result_queue.get(timeout=30)
            processed_count += 1

            if result['status'] == 'success':
                successful_count += 1
                pbar.set_postfix({
                    'Success': successful_count,
                    'Failed': processed_count - successful_count,
                    f'GPU{result["gpu_id"]}': f'{result["point_cloud"]["num_points"]} pts'
                })
                pbar.write(f"[GPU {result['gpu_id']}] ✓ {result['sample_id']} - "
                          f"{result['point_cloud']['num_points']} points")
            else:
                failed_results.append(result)
                pbar.set_postfix({
                    'Success': successful_count,
                    'Failed': processed_count - successful_count,
                    f'GPU{result["gpu_id"]}': 'Failed'
                })
                pbar.write(f"[GPU {result['gpu_id']}] ✗ {result['sample_id']}: {result['reason']}")

            pbar.update(1)

        except queue.Empty:
            pbar.write("Warning: Timeout waiting for results")
            break

    pbar.close()

    for _ in gpu_ids:
        task_queue.put(None)

    for thread in threads:
        thread.join(timeout=5)

    return processed_count, successful_count, failed_results


def main():
    parser = argparse.ArgumentParser(description="Pi3 3D Reconstruction Pipeline for MMSI-Bench")
    parser.add_argument("--parquet_path", type=str,
                       default="/data/zhanpeng/weight/hub/datasets--RunsenXu--MMSI-Bench/snapshots/ec7c92bfaf7728fcca1d61e3e224e190af309436/MMSI_Bench.parquet",
                       help="Path to HuggingFace dataset parquet file")
    parser.add_argument("--output_dir", type=str,
                       default="/data/Datasets/MindCube/mmsi-bench/scripts/results/reconstruction",
                       help="Directory to save reconstruction outputs")
    parser.add_argument("--start_idx", type=int, default=0,
                       help="Starting index for processing")
    parser.add_argument("--end_idx", type=int, default=None,
                       help="Ending index for processing (None for all)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--conf_threshold", type=float, default=0.0,
                       help="Confidence threshold for point filtering")
    parser.add_argument("--depth_edge_rtol", type=float, default=0.03,
                       help="Relative tolerance for depth edge detection")
    parser.add_argument("--interval", type=int, default=1,
                       help="Interval to sample images (1 = use all images)")
    parser.add_argument("--pixel_limit", type=int, default=255000,
                       help="Maximum number of pixels (controls resolution)")
    parser.add_argument("--gpu_ids", type=str, default="0,1",
                       help="Comma-separated list of GPU IDs to use (e.g., '0,1,2,3')")
    parser.add_argument("--num_threads", type=int, default=1,
                       help="Number of threads per GPU (default: 1)")
    parser.add_argument("--multithreaded", default=False, action="store_true",
                       help="Enable multi-threaded processing across multiple GPUs")
    parser.add_argument("--ckpt", type=str, default=None,
                       help="Path to model checkpoint file (optional)")

    args = parser.parse_args()

    # Parse GPU IDs
    gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(',')]

    # Validate GPU availability
    if torch.cuda.is_available():
        available_gpus = torch.cuda.device_count()
        for gpu_id in gpu_ids:
            if gpu_id >= available_gpus:
                print(f"Warning: GPU {gpu_id} not available. Available GPUs: 0-{available_gpus-1}")
                gpu_ids = [x for x in gpu_ids if x < available_gpus]
        if not gpu_ids:
            print("No valid GPUs found, falling back to GPU 0")
            gpu_ids = [0]
    else:
        print("CUDA not available, using CPU")
        gpu_ids = [0]

    print(f"Using GPUs: {gpu_ids} with {args.num_threads} threads per GPU")

    # Validate parquet file exists
    if not os.path.exists(args.parquet_path):
        raise ValueError(f"Parquet file not found: {args.parquet_path}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Processing HuggingFace dataset: {args.parquet_path}")
    print(f"Output directory: {args.output_dir}")
    print(f"Sample range: {args.start_idx} to {args.end_idx if args.end_idx else 'end'}")

    if args.multithreaded and (len(gpu_ids) > 1 or args.num_threads > 1):
        # Multi-threaded processing
        total_threads = len(gpu_ids) * args.num_threads
        print(f"Starting multi-threaded processing with {total_threads} threads across {len(gpu_ids)} GPUs")

        # Expand GPU list based on threads per GPU
        expanded_gpu_ids = []
        for gpu_id in gpu_ids:
            expanded_gpu_ids.extend([gpu_id] * args.num_threads)

        processed_count, successful_count, failed_results = process_batch_multithreaded(
            args.parquet_path, args.output_dir,
            expanded_gpu_ids, args.conf_threshold, args.depth_edge_rtol,
            args.interval, args.pixel_limit, args.seed, args.ckpt,
            args.start_idx, args.end_idx
        )

    else:
        # Single-threaded processing
        if args.multithreaded:
            print("Multi-threading requested but only one GPU/thread, using single-threaded mode")

        # Load dataset
        df = pd.read_parquet(args.parquet_path)
        print(f"Loaded dataset with {len(df)} samples")

        # Apply index filtering
        if args.end_idx is None:
            args.end_idx = len(df)
        df_subset = df.iloc[args.start_idx:args.end_idx]
        print(f"Processing samples {args.start_idx} to {args.end_idx-1} ({len(df_subset)} samples)")

        # Use first GPU from the list
        device = f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu"
        processor = Pi3Processor(device=device, seed=args.seed, ckpt=args.ckpt)

        # Process samples
        processed_count = 0
        successful_count = 0
        failed_results = []

        # Initialize progress bar
        pbar = tqdm(total=len(df_subset), desc="Processing samples (single-threaded)", unit="sample")

        for idx, row in df_subset.iterrows():
            processed_count += 1

            pbar.set_description(f"Processing {row['id']}")

            result = process_dataset_row(
                processor, row, args.output_dir,
                args.conf_threshold, args.depth_edge_rtol,
                args.interval, args.pixel_limit
            )

            if result['status'] == 'success':
                successful_count += 1
                pbar.set_postfix({
                    'Success': successful_count,
                    'Failed': processed_count - successful_count,
                    'Points': f'{result["point_cloud"]["num_points"]}'
                })
                pbar.write(f"✓ Successfully processed {row['id']} - "
                          f"{result['point_cloud']['num_points']} 3D points")
            else:
                failed_results.append(result)
                pbar.set_postfix({
                    'Success': successful_count,
                    'Failed': processed_count - successful_count,
                    'Status': 'Failed'
                })
                pbar.write(f"✗ Failed to process {row['id']}: {result['reason']}")

            pbar.update(1)

        pbar.close()

    print(f"\n=== Processing Complete ===")
    print(f"Total samples processed: {processed_count}")
    print(f"Successfully processed: {successful_count}")
    print(f"Failed: {processed_count - successful_count}")

    # Save failed samples report
    if failed_results:
        failed_report_path = os.path.join(args.output_dir, "failed_samples_report.json")
        with open(failed_report_path, 'w') as f:
            json.dump(failed_results, f, indent=2)
        print(f"\nFailed samples report saved to: {failed_report_path}")
        print("\nFailure reasons:")
        for result in failed_results:
            print(f"  {result['sample_id']}: {result['reason']}")


if __name__ == "__main__":
    main()