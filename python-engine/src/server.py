import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'proto'))
sys.path.insert(0, os.path.dirname(__file__))

import grpc
from concurrent import futures
import logging
import time
import threading
import numpy as np
import cv2

import detection_pb2
import detection_pb2_grpc

from config import Config
from deepfake_detector import FrequencyDomainDetector
from adversarial_noise import AdversarialNoiseGenerator
from api_server import create_app

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DeepfakeDetectionService(detection_pb2_grpc.DeepfakeDetectionServicer):
    def __init__(self, config: Config, enable_watermark: bool = True):
        self.config = config
        det_cfg = config.detection

        self.detector = FrequencyDomainDetector(
            fft_threshold=det_cfg.get('fft_threshold', 0.15),
            edge_sensitivity=det_cfg.get('edge_sensitivity', 2.0),
            min_face_size=det_cfg.get('min_face_size', 64)
        )

        self.enable_watermark = enable_watermark
        if enable_watermark:
            self.noise_generator = AdversarialNoiseGenerator(
                strength=det_cfg.get('watermark_strength', 0.02),
                frequency_range=(8, 64),
                use_saliency_mask=True
            )
            logger.info("Adversarial watermark enabled")

        logger.info("DeepfakeDetectionService initialized")

    def DetectFrame(self, request, context):
        logger.debug(f"Received frame: stream={request.stream_id}, frame={request.frame_id}")

        start_time = time.time()

        result = self.detector.detect(
            image_data=request.frame_data,
            width=request.width,
            height=request.height
        )

        faces = [
            detection_pb2.BoundingBox(
                x=face.x,
                y=face.y,
                width=face.width,
                height=face.height,
                confidence=face.confidence
            )
            for face in result.faces
        ]

        artifacts = [
            detection_pb2.ArtifactInfo(
                type=art.type,
                score=art.score,
                location=art.location,
                features=art.features
            )
            for art in result.artifacts
        ]

        watermarked_frame = b''
        watermark_applied = False
        watermark_strength = 0.0

        if self.enable_watermark and not result.is_deepfake and len(result.faces) > 0:
            try:
                nparr = np.frombuffer(request.frame_data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if img is not None:
                    face_regions = [(f.x, f.y, f.width, f.height) for f in result.faces]

                    watermarked, actual_strength = self.noise_generator.apply_watermark(img)

                    psnr, mae, max_diff = self.noise_generator.verify_imperceptibility(img, watermarked)

                    logger.debug(
                        f"Watermark applied: stream={request.stream_id}, "
                        f"strength={actual_strength:.4f}, PSNR={psnr:.2f}dB"
                    )

                    _, encoded = cv2.imencode('.jpg', watermarked)
                    watermarked_frame = encoded.tobytes()
                    watermark_applied = True
                    watermark_strength = float(actual_strength)

            except Exception as e:
                logger.warning(f"Watermark application failed: {e}")

        response = detection_pb2.DetectionResponse(
            stream_id=request.stream_id,
            frame_id=request.frame_id,
            is_deepfake=result.is_deepfake,
            confidence=result.confidence,
            faces=faces,
            artifacts=artifacts,
            processing_time_ms=result.processing_time_ms,
            model_version=self.detector.model_version,
            watermarked_frame=watermarked_frame,
            watermark_applied=watermark_applied,
            watermark_strength=watermark_strength
        )

        if result.is_deepfake:
            logger.warning(
                f"DEEPFAKE DETECTED: stream={request.stream_id}, "
                f"frame={request.frame_id}, confidence={result.confidence:.3f}"
            )
        elif watermark_applied:
            logger.info(
                f"Watermark applied: stream={request.stream_id}, "
                f"frame={request.frame_id}, strength={watermark_strength:.4f}"
            )

        return response

    def StreamDetect(self, request_iterator, context):
        logger.info("Starting stream detection")

        for request in request_iterator:
            result = self.DetectFrame(request, context)
            yield result

        logger.info("Stream detection completed")


def start_grpc_server(config: Config, enable_watermark: bool = True):
    server_cfg = config.server
    host = server_cfg.get('host', '0.0.0.0')
    port = server_cfg.get('port', 50051)
    max_workers = server_cfg.get('max_workers', 10)

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    detection_pb2_grpc.add_DeepfakeDetectionServicer_to_server(
        DeepfakeDetectionService(config, enable_watermark),
        server
    )

    server.add_insecure_port(f'{host}:{port}')
    server.start()

    logger.info(f"gRPC Server started on {host}:{port}")
    logger.info(f"  - Watermark: {'ENABLED' if enable_watermark else 'DISABLED'}")
    logger.info(f"  - Model version: fft-v1.0")

    return server


def start_http_server(config: Config):
    app = create_app()
    api_port = config.server.get('api_port', 5000)

    logger.info(f"HTTP API Server starting on port {api_port}")
    app.run(host='0.0.0.0', port=api_port, threaded=True, debug=False)


def serve():
    config = Config("config.yaml")

    enable_watermark = config.get('enable_watermark', True)

    grpc_server = start_grpc_server(config, enable_watermark)

    if enable_watermark:
        http_thread = threading.Thread(target=start_http_server, args=(config,), daemon=True)
        http_thread.start()

    try:
        while True:
            time.sleep(86400)
    except KeyboardInterrupt:
        grpc_server.stop(0)
        logger.info("Server stopped")


if __name__ == '__main__':
    serve()
