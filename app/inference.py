import asyncio
import numpy as np
from typing import List, Dict, Tuple
from PIL import Image
import io
import logging
from ultralytics import YOLO

# Configure logging
logger = logging.getLogger(__name__)

class YOLOInferenceEngine:
    def __init__(self, model_path: str = "yolo26n.pt"):
        """
        Initialize the YOLO26 inference engine.

        Args:
            model_path: Path to the YOLO26 model file
        """
        self.model_path = model_path
        self.model = None
        self.is_loaded = False

    async def load_model(self):
        """
        Load the YOLO26 model asynchronously.
        """
        try:
            logger.info(f"Loading YOLO26 model from {self.model_path}")
            self.model = YOLO(self.model_path, device="cpu")
            self.is_loaded = True
            logger.info("YOLO26 model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load YOLO26 model: {str(e)}")
            raise

    async def preprocess_image(self, image_data: bytes) -> np.ndarray:
        """
        Preprocess image data for YOLO26 inference.

        Args:
            image_data: Raw image bytes (JPEG/PNG)

        Returns:
            Preprocessed numpy array ready for model inference
        """
        try:
            # Convert bytes to PIL Image
            image = Image.open(io.BytesIO(image_data))

            # Validate image dimensions
            if image.width < 32 or image.height < 32:
                raise ValueError("Image dimensions too small for YOLO26")

            # Resize to model input size (640x640 for YOLO26)
            target_size = (640, 640)
            image_resized = image.resize(target_size, Image.Resampling.LANCZOS)

            # Convert to numpy array and normalize
            image_array = np.array(image_resized) / 255.0

            # Add batch dimension
            image_batch = np.expand_dims(image_array, axis=0)

            return image_batch

        except Exception as e:
            logger.error(f"Image preprocessing failed: {str(e)}")
            raise

    async def run_inference(self, image_data: bytes) -> List[Dict]:
        """
        Run YOLO26 inference on image data.

        Args:
            image_data: Raw image bytes

        Returns:
            List of detections with class, confidence, and bounding box
        """
        if not self.is_loaded:
            raise RuntimeError("YOLO26 model not loaded")

        try:
            # Preprocess image
            image_batch = await self.preprocess_image(image_data)

            # Run inference
            results = self.model(image_batch, verbose=False)

            # YOLO26 returns results in a specific format
            # Extract detections from the first (and only) batch
            detections = results[0].boxes.data

            # Process detections
            processed_detections = []
            for i in range(detections.shape[0]):
                class_id = int(detections[i, 5])
                confidence = float(detections[i, 4])
                bbox = detections[i, :4].tolist()

                # Convert bbox from normalized to pixel coordinates
                bbox = [
                    int(bbox[0] * 640),
                    int(bbox[1] * 640),
                    int(bbox[2] * 640),
                    int(bbox[3] * 640)
                ]

                processed_detections.append({
                    "class": str(class_id),
                    "confidence": confidence,
                    "bbox": bbox
                })

            return processed_detections

        except Exception as e:
            logger.error(f"Inference failed: {str(e)}")
            raise

    def validate_detections(self, detections: List[Dict]) -> List[Dict]:
        """
        Validate and filter detections.

        Args:
            detections: List of raw detections

        Returns:
            Filtered list of valid detections
        """
        valid_detections = []
        for detection in detections:
            # Filter by confidence threshold
            if detection["confidence"] < 0.3:
                continue

            # Filter by valid bounding box
            x1, y1, x2, y2 = detection["bbox"]
            if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
                continue

            valid_detections.append(detection)

        return valid_detections

    async def process_image(self, image_data: bytes) -> List[Dict]:
        """
        Complete image processing pipeline.

        Args:
            image_data: Raw image bytes

        Returns:
            List of validated detections
        """
        try:
            detections = await self.run_inference(image_data)
            valid_detections = self.validate_detections(detections)
            return valid_detections

        except Exception as e:
            logger.error(f"Image processing failed: {str(e)}")
            return []