from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import logging
from typing import List
import asyncio

# Initialize FastAPI app
app = FastAPI(title="Traffic Object Detection System")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "traffic-object-detection"}

# Info endpoint
@app.get("/info")
async def info():
    return {
        "service": "traffic-object-detection",
        "version": "1.0.0",
        "description": "Real-time traffic object detection system using YOLO26-nano"
    }

# WebSocket endpoint for real-time inference
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("New WebSocket connection established")
    
    try:
        while True:
            # Receive image data from client
            data = await websocket.receive_bytes()
            logger.info(f"Received image data of size: {len(data)} bytes")
            
            # TODO: Process image with YOLO26 inference
            # detections = await process_image(data)
            
            # For now, return mock response
            mock_detections = [
                {"class": "car", "confidence": 0.95, "bbox": [100, 150, 200, 300]},
                {"class": "person", "confidence": 0.88, "bbox": [120, 180, 180, 250]}
            ]
            
            # Send detections back to client
            response = {
                "success": True,
                "detections": mock_detections,
                "timestamp": asyncio.get_event_loop().time()
            }
            await websocket.send_json(response)
            
    except WebSocketDisconnect:
        logger.info("WebSocket connection closed")
    except Exception as e:
        logger.error(f"WebSocket error: {str(e)}")
        await websocket.close(code=1000)