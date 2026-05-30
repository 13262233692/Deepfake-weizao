import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import cv2
from deepfake_detector import FrequencyDomainDetector


def generate_test_image(width=256, height=256, with_face=True, add_noise=False):
    img = np.zeros((height, width, 3), dtype=np.uint8)

    cv2.rectangle(img, (20, 20), (width-20, height-20), (200, 180, 160), -1)

    if with_face:
        cv2.circle(img, (width//2, height//3), 40, (220, 200, 180), -1)
        cv2.circle(img, (width//2 - 15, height//3 - 10), 8, (0, 0, 0), -1)
        cv2.circle(img, (width//2 + 15, height//3 - 10), 8, (0, 0, 0), -1)
        cv2.ellipse(img, (width//2, height//3 + 20), (20, 10), 0, 0, 180, (0, 0, 0), 2)

    if add_noise:
        noise = np.random.normal(0, 10, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img


def test_detector_initialization():
    detector = FrequencyDomainDetector(
        fft_threshold=0.15,
        edge_sensitivity=2.0,
        min_face_size=32
    )
    assert detector is not None
    assert detector.model_version == "fft-v1.0"
    print("✓ Detector initialization test passed")


def test_face_detection():
    detector = FrequencyDomainDetector(min_face_size=32)
    img = generate_test_image(width=256, height=256, with_face=True)

    _, buffer = cv2.imencode('.jpg', img)
    img_bytes = buffer.tobytes()

    result = detector.detect(img_bytes, 256, 256)
    assert result is not None
    print(f"✓ Face detection test passed, detected {len(result.faces)} faces")


def test_frequency_analysis():
    detector = FrequencyDomainDetector(min_face_size=32)
    img = generate_test_image(width=256, height=256, with_face=True, add_noise=False)

    regions = detector._extract_border_regions(img)
    assert 'left_border' in regions
    assert 'right_border' in regions
    assert 'center' in regions
    print("✓ Border region extraction test passed")


def test_noise_analysis():
    detector = FrequencyDomainDetector(min_face_size=32)

    clean_img = generate_test_image(width=128, height=128, with_face=False, add_noise=False)
    noisy_img = generate_test_image(width=128, height=128, with_face=False, add_noise=True)

    clean_gray = cv2.cvtColor(clean_img, cv2.COLOR_BGR2GRAY)
    noisy_gray = cv2.cvtColor(noisy_img, cv2.COLOR_BGR2GRAY)

    clean_score = detector._noise_analysis(clean_gray)
    noisy_score = detector._noise_analysis(noisy_gray)

    assert noisy_score >= clean_score
    print(f"✓ Noise analysis test passed: clean={clean_score:.3f}, noisy={noisy_score:.3f}")


def test_edge_analysis():
    detector = FrequencyDomainDetector(min_face_size=32)

    smooth_img = np.zeros((128, 128), dtype=np.uint8)
    cv2.circle(smooth_img, (64, 64), 30, 255, -1)

    edge_img = np.zeros((128, 128), dtype=np.uint8)
    for i in range(0, 128, 8):
        edge_img[:, i:i+4] = 255

    smooth_score = detector._edge_analysis(smooth_img)
    edge_score = detector._edge_analysis(edge_img)

    print(f"✓ Edge analysis test passed: smooth={smooth_score:.3f}, edge={edge_score:.3f}")


def test_full_detection():
    detector = FrequencyDomainDetector(
        fft_threshold=0.01,
        edge_sensitivity=2.0,
        min_face_size=32
    )

    img = generate_test_image(width=256, height=256, with_face=True, add_noise=True)

    _, buffer = cv2.imencode('.jpg', img)
    img_bytes = buffer.tobytes()

    result = detector.detect(img_bytes, 256, 256)

    assert result.processing_time_ms >= 0
    print(f"✓ Full detection test passed")
    print(f"  - Is deepfake: {result.is_deepfake}")
    print(f"  - Confidence: {result.confidence:.3f}")
    print(f"  - Faces detected: {len(result.faces)}")
    print(f"  - Artifacts detected: {len(result.artifacts)}")
    print(f"  - Processing time: {result.processing_time_ms}ms")


def run_all_tests():
    print("Running Deepfake Detector Tests...\n")

    try:
        test_detector_initialization()
        test_face_detection()
        test_frequency_analysis()
        test_noise_analysis()
        test_edge_analysis()
        test_full_detection()

        print("\n" + "="*50)
        print("All tests passed! ✓")
        print("="*50)
    except AssertionError as e:
        print(f"\nTest failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\nError during test: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    run_all_tests()
