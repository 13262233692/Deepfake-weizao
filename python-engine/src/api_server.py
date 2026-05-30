import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import cv2
from flask import Flask, request, jsonify, send_file
from io import BytesIO
import logging
from typing import Dict, Any
import time

from adversarial_noise import AdversarialNoiseGenerator
from deepfake_detector import FrequencyDomainDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

noise_generator = AdversarialNoiseGenerator(
    strength=0.02,
    frequency_range=(8, 64),
    use_saliency_mask=True
)

detector = FrequencyDomainDetector()


@app.route('/api/v1/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'ok',
        'service': 'adversarial-watermark',
        'version': '1.0.0',
        'model_version': 'fft-v1.0'
    })


@app.route('/api/v1/watermark', methods=['POST'])
def apply_watermark():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400

        file = request.files['image']
        strength = float(request.form.get('strength', noise_generator.strength))
        apply_detection = request.form.get('detect', 'true').lower() == 'true'

        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            return jsonify({'error': 'Invalid image format'}), 400

        is_safe = True
        detection_result = None

        if apply_detection:
            detection_result = detector.detect(file_bytes.tobytes(), image.shape[1], image.shape[0])
            is_safe = not detection_result.is_deepfake
            detection_info = {
                'is_deepfake': detection_result.is_deepfake,
                'confidence': float(detection_result.confidence),
                'faces_count': len(detection_result.faces),
                'artifacts_count': len(detection_result.artifacts)
            }
        else:
            detection_info = None

        if is_safe:
            start_time = time.time()
            watermarked, actual_strength = noise_generator.apply_watermark(image, strength)
            process_time = int((time.time() - start_time) * 1000)

            psnr, mae, max_diff = noise_generator.verify_imperceptibility(image, watermarked)

            _, encoded = cv2.imencode('.jpg', watermarked)

            response = {
                'success': True,
                'watermark_applied': True,
                'requested_strength': strength,
                'actual_strength': float(actual_strength),
                'processing_time_ms': process_time,
                'imperceptibility': {
                    'psnr': float(psnr),
                    'mae': float(mae),
                    'max_diff': float(max_diff)
                },
                'detection': detection_info,
                'image_info': {
                    'width': int(image.shape[1]),
                    'height': int(image.shape[0]),
                    'channels': int(image.shape[2])
                }
            }

            buf = BytesIO(encoded.tobytes())
            buf.seek(0)

            return send_file(
                buf,
                mimetype='image/jpeg',
                as_attachment=False,
                download_name='watermarked.jpg',
                headers={
                    'X-Watermark-Info': jsonify(response).get_data(as_text=True)
                }
            )
        else:
            _, encoded = cv2.imencode('.jpg', image)
            buf = BytesIO(encoded.tobytes())
            buf.seek(0)

            return send_file(
                buf,
                mimetype='image/jpeg',
                as_attachment=False,
                download_name='original.jpg',
                headers={
                    'X-Watermark-Warning': 'Deepfake detected, watermark skipped'
                }
            )

    except Exception as e:
        logger.error(f"Watermark API error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/v1/watermark/batch', methods=['POST'])
def apply_watermark_batch():
    try:
        data = request.get_json()
        if not data or 'images' not in data:
            return jsonify({'error': 'No images provided'}), 400

        strength = float(data.get('strength', noise_generator.strength))
        apply_detection = data.get('detect', True)

        results = []
        for idx, img_data in enumerate(data['images']):
            try:
                img_bytes = np.frombuffer(img_data.encode('latin1'), np.uint8)
                image = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

                if image is None:
                    results.append({'index': idx, 'error': 'Invalid image'})
                    continue

                is_safe = True
                if apply_detection:
                    det_result = detector.detect(img_bytes.tobytes(), image.shape[1], image.shape[0])
                    is_safe = not det_result.is_deepfake

                if is_safe:
                    watermarked, actual_strength = noise_generator.apply_watermark(image, strength)
                    _, encoded = cv2.imencode('.jpg', watermarked)

                    results.append({
                        'index': idx,
                        'success': True,
                        'watermark_applied': True,
                        'actual_strength': float(actual_strength),
                        'watermarked_image': encoded.tobytes().decode('latin1')
                    })
                else:
                    results.append({
                        'index': idx,
                        'success': True,
                        'watermark_applied': False,
                        'reason': 'Deepfake detected'
                    })

            except Exception as e:
                results.append({'index': idx, 'error': str(e)})

        return jsonify({
            'success': True,
            'total': len(data['images']),
            'results': results
        })

    except Exception as e:
        logger.error(f"Batch watermark API error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/v1/watermark/info', methods=['GET'])
def watermark_info():
    return jsonify({
        'generator': {
            'type': 'frequency_domain_adversarial',
            'default_strength': noise_generator.strength,
            'frequency_range': [noise_generator.freq_min, noise_generator.freq_max],
            'use_saliency_mask': noise_generator.use_saliency_mask
        },
        'features': [
            'Frequency domain perturbation',
            'Visual saliency masking',
            'Face landmark targeting',
            'Imperceptibility verification',
            'Deepfake detection integration'
        ],
        'api_endpoints': {
            'POST /api/v1/watermark': 'Apply watermark to single image',
            'POST /api/v1/watermark/batch': 'Batch watermark processing',
            'GET /api/v1/health': 'Health check',
            'GET /api/v1/watermark/info': 'Watermark information'
        }
    })


def create_app() -> Flask:
    return app


if __name__ == '__main__':
    port = int(os.environ.get('API_PORT', 5000))
    logger.info(f"Starting Adversarial Watermark API on port {port}")
    app.run(host='0.0.0.0', port=port, threaded=True)
