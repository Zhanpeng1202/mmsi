#!/usr/bin/env python3

import json
import os
import base64
import argparse
import time
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Any, Union, Literal
from io import BytesIO

from huggingface_hub import hf_hub_download
import pandas as pd
from PIL import Image
from tqdm import tqdm
import backoff
from openai import OpenAI
from pydantic import BaseModel


# Rate limiting globals
last_request_time = 0
min_request_interval = 0.1  # Minimum time between requests (100ms)
request_lock = threading.Lock()



class MultiChoiceAnswer(BaseModel):
    reasoning: str
    answer: Literal["A", "B", "C", "D"]


def rate_limit():
    """Apply rate limiting between API requests"""
    global last_request_time

    with request_lock:
        current_time = time.time()
        time_since_last = current_time - last_request_time
        if time_since_last < min_request_interval:
            time.sleep(min_request_interval - time_since_last)
        last_request_time = time.time()


def encode_image_to_base64(image_data: bytes) -> tuple[str, str]:
    """Encode image bytes to base64 for OpenAI API.

    Args:
        image_data: Raw image bytes

    Returns:
        tuple: (base64_string, mime_type)
    """
    # Detect image format using PIL
    img = Image.open(BytesIO(image_data))
    format_lower = img.format.lower() if img.format else 'jpeg'

    # Map PIL format to MIME type
    mime_type_map = {
        'jpeg': 'image/jpeg',
        'jpg': 'image/jpeg',
        'png': 'image/png',
        'gif': 'image/gif',
        'bmp': 'image/bmp',
        'webp': 'image/webp'
    }

    mime_type = mime_type_map.get(format_lower, 'image/jpeg')  # Default to jpeg
    base64_string = base64.b64encode(image_data).decode('utf-8')

    return base64_string, mime_type


def get_prompt(question: str, question_type: str, camera_motion_info: str = None) -> str:
    base_prompt = """
        You are asked to solve a spatial reasoning question.
        Try to utilize the information in the question and then give your best guess for the final answer.

        Here are some useful tips to solve some questions:
        if you can not get confident enough reasoning from the image, try your best to utilize the camera motion information to help you make a better guess.
        If the image 1 is in the north, from image 1 to image 2, moving forward, the image 2 is south, if moving backward, the image 2 is north. if moving left, the image 2 is east, if moving right, the image 2 is west.

        if you see Figure 1 shows something and we wan to decide Which side of the stuff is shown in Figure 2, we need to fully utilize the camera motion information and notice the trick
        if the camera is from figure 1 to figure 2 majorly left, then the answer should be right (from the perspective in the Figure 2)
        if the camera is from figure 1 to figure 2 majorly forward, then the answer should be back(from the perspective in the Figure 2)
    """

    if camera_motion_info:
        base_prompt += f"\n\nCamera Motion Information:\n{camera_motion_info}\n"

    return base_prompt + question



def load_camera_motion_description(scene_id: int, base_reconstruction_path: str = "/data/Datasets/MindCube/mmsi-bench/scripts/results/reconstruction") -> str:
    """Load camera motion description from processing metadata.

    Args:
        scene_id: Scene identifier
        base_reconstruction_path: Base path to reconstruction results

    Returns:
        Camera motion description string, or None if not available
    """
    metadata_path = Path(base_reconstruction_path) / str(scene_id) / "processing_metadata.json"

    if not metadata_path.exists():
        return None

    try:
        with metadata_path.open('r') as f:
            metadata = json.load(f)

        camera_info = metadata.get('camera_in_language', {})
        motion_descriptions = camera_info.get('motion_descriptions', [])

        if not motion_descriptions:
            return None

        # Format all motion descriptions into a readable string
        motion_text = []
        for desc in motion_descriptions:
            motion_text.append(f"From frame {desc['from_frame']} to frame {desc['to_frame']}: {desc['motion_description']}")

        return "\n".join(motion_text)

    except Exception as e:
        print(f"Warning: Could not load camera motion for scene {scene_id}: {e}")
        return None


@backoff.on_exception(
    backoff.expo,
    Exception,
    max_tries=5,
    factor=2,
    jitter=backoff.full_jitter,
    on_backoff=lambda details: print(f"Retrying API call (attempt {details['tries']}/{details['max_tries']})...")
)
def query_chatgpt_vision_with_retry(images_data: List[bytes], question: str, api_key: str,
                                    model: str = "gpt-4o", question_type: str = "str", camera_motion_info: str = None) -> tuple[str, str]:
    """Query ChatGPT Vision API with retry logic and rate limiting.

    Args:
        images_data: List of raw image bytes
        question: Question text
        api_key: OpenAI API key
        model: Model to use
        question_type: Type of question
    """
    rate_limit()

    try:
        return query_chatgpt_vision(images_data, question, api_key, model, question_type, camera_motion_info)
    except Exception as e:
        error_msg = str(e)

        # Handle rate limit specifically
        if "rate_limit" in error_msg.lower() or "429" in error_msg:
            print(f"Rate limit hit, waiting before retry...")
            time.sleep(60)
            raise
        elif "tokens per min" in error_msg.lower():
            print(f"Token rate limit hit, waiting before retry...")
            time.sleep(60)
            raise
        else:
            # For other errors, re-raise without modification
            print(f"Error during API call: {e}")
            raise


def query_chatgpt_vision(images_data: List[bytes], question: str, api_key: str,
                        model: str = "gpt-4o", question_type: str = "str", camera_motion_info: str = None) -> tuple[str, str]:
    """Query ChatGPT Vision API with multiple images and question using structured output.

    Args:
        images_data: List of raw image bytes
        question: Question text
        api_key: OpenAI API key
        model: Model to use (default: gpt-4o)
        question_type: Type of question (multi_choice, true_or_false, int, float, str)
        camera_motion_info: Camera motion description (optional)

    Returns:
        tuple: (answer, reasoning) where answer is the parsed response and reasoning is the model's reasoning
    """

    # Initialize OpenAI client
    client = OpenAI(api_key=api_key)

    # Build content list with text prompt followed by all images
    content = [
        {
            "type": "text",
            "text": get_prompt(question, question_type, camera_motion_info)
        }
    ]

    # Add all images to the content
    for img_data in images_data:
        base64_image, mime_type = encode_image_to_base64(img_data)
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime_type};base64,{base64_image}"
            }
        })

    # Create the message with all images and text
    messages = [
        {
            "role": "user",
            "content": content
        }
    ]


    response_model = MultiChoiceAnswer

    try:
        if response_model:
            # Use structured output for specific question types
            response = client.beta.chat.completions.parse(
                model=model,
                messages=messages,
                response_format=response_model,
                max_tokens=1000,
                temperature=0.1
            )

            parsed_response = response.choices[0].message.parsed
            if not parsed_response:
                raise Exception("Failed to parse structured response")

            # Return both answer and reasoning
            print(f"Parsed Answer: {parsed_response.answer}")
            return str(parsed_response.answer), parsed_response.reasoning
        else:
            # Fallback to regular completion for non-structured types
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=1000,
                temperature=0.1
            )

            content = response.choices[0].message.content.strip()
            if not content:
                raise Exception("Empty response from API")

            # For non-structured responses, return content as both answer and reasoning
            return content, "No structured reasoning available"

    except Exception as e:
        # Re-raise to allow backoff to work
        raise Exception(f"OpenAI API error: {str(e)}")


def process_sample(row, api_key: str, model: str) -> Dict[str, Any]:
    """Process a single sample.

    Args:
        row: DataFrame row containing sample data
        api_key: OpenAI API key
        model: Model to use

    Returns:
        Dictionary containing the result
    """
    id_val = row['id']
    images = row['images']
    question_type = row['question_type']
    question = row['question']
    ground_truth_answer = row['answer']
    thought = row['thought']

    print(f"Processing sample {id_val}...")
    print(f"Ground Truth Answer: {ground_truth_answer}")

    # Load camera motion description for this scene
    camera_motion_info = load_camera_motion_description(id_val)
    if camera_motion_info:
        print(f"Loaded camera motion info for scene {id_val}")

    # Process all images together in the sample
    sample_result = {
        'id': id_val,
        'question_type': question_type,
        'question': question,
        'ground_truth_answer': ground_truth_answer,
        'thought': thought,
        'num_images': len(images) if images is not None else 0,
        'camera_motion_info': camera_motion_info,
        'prediction': None
    }

    if images is not None and len(images) > 0:
        try:
            # Query ChatGPT Vision API with all images at once
            answer, reasoning = query_chatgpt_vision_with_retry(
                images_data=images,
                question=question,
                api_key=api_key,
                model=model,
                question_type=question_type,
                camera_motion_info=camera_motion_info
            )

            sample_result['prediction'] = {
                'predicted_answer': answer,
                'reasoning': reasoning,
                'status': 'success',
                'camera_motion_info': camera_motion_info
            }

            print(f"Sample {id_val} ({len(images)} images): Answer = {answer}")

        except Exception as e:
            print(f"Error processing sample {id_val}: {e}")
            sample_result['prediction'] = {
                'predicted_answer': None,
                'reasoning': None,
                'status': 'error',
                'error_message': str(e)
            }
    else:
        print(f"Sample {id_val} has no images, skipping")
        sample_result['prediction'] = {
            'predicted_answer': None,
            'reasoning': None,
            'status': 'no_images'
        }

    return sample_result


def is_answer_correct(predicted_answer: str, ground_truth_answer: str, question_type: str) -> bool:
    """Compare predicted answer with ground truth.

    Args:
        predicted_answer: The predicted answer
        ground_truth_answer: The ground truth answer
        question_type: Type of question

    Returns:
        True if answers match, False otherwise
    """
    if predicted_answer is None or ground_truth_answer is None:
        return False

    # Convert both to strings and strip whitespace
    pred = str(predicted_answer).strip()
    truth = str(ground_truth_answer).strip()

    if question_type == "multi_choice":
        # Case-insensitive exact match for multi-choice (A, B, C, D)
        return pred.upper() == truth.upper()
    elif question_type == "true_or_false":
        # Normalize yes/no, true/false variations
        pred_normalized = pred.lower()
        truth_normalized = truth.lower()
        # Handle various true/false, yes/no representations
        true_vals = ['yes', 'true', '1', 'correct']
        false_vals = ['no', 'false', '0', 'incorrect']

        if truth_normalized in true_vals:
            return pred_normalized in true_vals
        elif truth_normalized in false_vals:
            return pred_normalized in false_vals
        else:
            return pred_normalized == truth_normalized
    elif question_type == "int":
        # Exact integer match
        try:
            return int(pred) == int(truth)
        except ValueError:
            return False
    elif question_type == "float":
        # Float comparison with tolerance
        try:
            return abs(float(pred) - float(truth)) < 0.01
        except ValueError:
            return False
    else:
        # String comparison - case-insensitive exact match
        return pred.lower() == truth.lower()


def calculate_accuracy_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate accuracy metrics from results.

    Args:
        results: List of result dictionaries

    Returns:
        Dictionary containing accuracy metrics
    """
    # Initialize counters
    total_correct = 0
    total_samples = 0
    type_stats = {}

    # Process each result
    for result in results:
        question_type = result['question_type']
        ground_truth = result['ground_truth_answer']
        prediction_data = result.get('prediction', {})

        # Skip if no prediction or prediction failed
        if prediction_data is None or prediction_data.get('status') != 'success':
            continue

        predicted_answer = prediction_data.get('predicted_answer')

        # Initialize type stats if needed
        if question_type not in type_stats:
            type_stats[question_type] = {
                'correct': 0,
                'total': 0,
                'accuracy': 0.0
            }

        # Check if answer is correct
        is_correct = is_answer_correct(predicted_answer, ground_truth, question_type)

        # Update counters
        total_samples += 1
        type_stats[question_type]['total'] += 1

        if is_correct:
            total_correct += 1
            type_stats[question_type]['correct'] += 1

    # Calculate accuracy percentages
    overall_accuracy = (total_correct / total_samples * 100) if total_samples > 0 else 0.0

    for question_type in type_stats:
        stats = type_stats[question_type]
        stats['accuracy'] = (stats['correct'] / stats['total'] * 100) if stats['total'] > 0 else 0.0

    return {
        'overall_accuracy': overall_accuracy,
        'total_correct': total_correct,
        'total_samples': total_samples,
        'accuracy_by_type': type_stats
    }


def evaluate_dataset(api_key: str, model: str = "gpt-4o", output_dir: str = "results",
                     start_idx: int = 0, end_idx: int = None, num_threads: int = 4):
    """Evaluate the MMSI-Bench dataset using ChatGPT Vision API with multi-threading.

    Args:
        api_key: OpenAI API key
        model: Model to use (default: gpt-4o)
        output_dir: Directory to save experiment result JSON file
        start_idx: Starting index for evaluation
        end_idx: Ending index for evaluation (None for all)
        num_threads: Number of threads to use for parallel processing
    """

    parquet_path ="/data/zhanpeng/weight/hub/datasets--RunsenXu--MMSI-Bench/snapshots/ec7c92bfaf7728fcca1d61e3e224e190af309436/MMSI_Bench.parquet"

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Generate timestamp for this experiment
    experiment_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"results_{experiment_timestamp}.json")
    print(f"Results will be saved to: {output_file}")

    # Load dataset
    df = pd.read_parquet(parquet_path)
    print(f"Loaded dataset with {len(df)} samples")

    # Apply index filtering
    if end_idx is None:
        end_idx = len(df)
    df_subset = df.iloc[start_idx:end_idx]
    print(f"Evaluating samples {start_idx} to {end_idx-1} ({len(df_subset)} samples)")
    print(f"Using {num_threads} threads for parallel processing")

    # Process samples in parallel using ThreadPoolExecutor
    results = []
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        # Submit all tasks
        future_to_row = {
            executor.submit(process_sample, row, api_key, model): idx
            for idx, row in df_subset.iterrows()
        }

        # Process completed tasks with progress bar
        with tqdm(total=len(df_subset), desc="Evaluating") as pbar:
            for future in as_completed(future_to_row):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    idx = future_to_row[future]
                    print(f"Error processing sample at index {idx}: {e}")
                finally:
                    pbar.update(1)

    # Calculate accuracy metrics
    print("\nCalculating accuracy metrics...")
    metrics = calculate_accuracy_metrics(results)

    # Save all results to a single timestamped file
    experiment_data = {
        'experiment_timestamp': experiment_timestamp,
        'model': model,
        'start_idx': start_idx,
        'end_idx': end_idx,
        'num_threads': num_threads,
        'total_samples': len(results),
        'metrics': metrics,
        'results': results
    }

    with open(output_file, 'w') as f:
        json.dump(experiment_data, f, indent=2)

    print(f"\nEvaluation complete! Results saved to {output_file}")
    print(f"Total samples processed: {len(results)}")
    print(f"\n{'='*50}")
    print(f"ACCURACY METRICS")
    print(f"{'='*50}")
    print(f"Overall Accuracy: {metrics['overall_accuracy']:.2f}% ({metrics['total_correct']}/{metrics['total_samples']})")
    print(f"\nAccuracy by Question Type:")
    for qtype, stats in metrics['accuracy_by_type'].items():
        print(f"  {qtype}: {stats['accuracy']:.2f}% ({stats['correct']}/{stats['total']})")
    print(f"{'='*50}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate MMSI-Bench using ChatGPT Vision API with multi-threading")
    parser.add_argument("--api-key", type=str, default=os.getenv("OPENAI_API_KEY"), help="OpenAI API key")
    parser.add_argument("--model", type=str, default="gpt-4.1", help="Model to use (default: gpt-4o)")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory for result JSON files")
    parser.add_argument("--start-idx", type=int, default=0, help="Starting index for evaluation")
    parser.add_argument("--end-idx", type=int, default=None, help="Ending index for evaluation")
    parser.add_argument("--num-threads", type=int, default=16, help="Number of threads for parallel processing (default: 4)")

    args = parser.parse_args()

    evaluate_dataset(
        api_key=args.api_key,
        model=args.model,
        output_dir=args.output_dir,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
        num_threads=args.num_threads
    )


if __name__ == "__main__":
    main()
