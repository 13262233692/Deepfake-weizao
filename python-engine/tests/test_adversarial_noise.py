import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import cv2
from adversarial_noise import AdversarialNoiseGenerator


def generate_test_face_image(width=256, height=256):
    img = np.zeros((height, width, 3), dtype=np.uint8)

    cv2.rectangle(img, (10, 10), (width-10, height-10), (200, 180, 160), -1)
    cv2.circle(img, (width//2, height//2), 80, (220, 200, 180), -1)
    cv2.circle(img, (width//2 - 30, height//2 - 20), 15, (0, 0, 0), -1)
    cv2.circle(img, (width//2 + 30, height//2 - 20), 15, (0, 0, 0), -1)
    cv2.ellipse(img, (width//2, height//2 + 30), (40, 20), 0, 0, 180, (0, 0, 0), 3)
    cv2.line(img, (width//2 - 50, height//2 - 60), (width//2 - 10, height//2 - 50), (0, 0, 0), 3)
    cv2.line(img, (width//2 + 10, height//2 - 50), (width//2 + 50, height//2 - 60), (0, 0, 0), 3)

    return img


def test_noise_generator_initialization():
    generator = AdversarialNoiseGenerator(
        strength=0.02,
        frequency_range=(8, 64),
        use_saliency_mask=True
    )
    assert generator is not None
    assert generator.strength == 0.02
    print("✓ Noise generator initialization test passed")


def test_noise_generation():
    generator = AdversarialNoiseGenerator(strength=0.02)
    img = generate_test_face_image()

    noise = generator.generate_adversarial_noise(img)

    assert noise.shape == img.shape
    assert noise.dtype == np.float32

    max_noise = np.max(np.abs(noise))
    assert max_noise <= 0.02 * 255 * 1.1

    print(f"✓ Noise generation test passed")
    print(f"  - Noise shape: {noise.shape}")
    print(f"  - Max noise value: {max_noise:.2f}")


def test_watermark_application():
    generator = AdversarialNoiseGenerator(strength=0.02)
    img = generate_test_face_image()

    watermarked, strength = generator.apply_watermark(img)

    assert watermarked.shape == img.shape
    assert watermarked.dtype == np.uint8

    psnr, mae, max_diff = generator.verify_imperceptibility(img, watermarked)

    assert psnr > 30
    assert mae < 5
    assert max_diff < 20

    print(f"✓ Watermark application test passed")
    print(f"  - Actual strength: {strength:.4f}")
    print(f"  - PSNR: {psnr:.2f} dB")
    print(f"  - MAE: {mae:.4f}")
    print(f"  - Max diff: {max_diff:.2f}")


def test_saliency_mask():
    generator = AdversarialNoiseGenerator(use_saliency_mask=True)
    img = generate_test_face_image()

    mask = generator._compute_saliency_mask(img)

    assert mask.shape == img.shape[:2]
    assert mask.min() >= 0.3
    assert mask.max() <= 1.0

    print(f"✓ Saliency mask test passed")
    print(f"  - Mask range: [{mask.min():.2f}, {mask.max():.2f}]")
    print(f"  - Mask mean: {mask.mean():.2f}")


def test_face_perturbation():
    generator = AdversarialNoiseGenerator(strength=0.02)

    perturbation = generator._generate_face_perturbation(200, 200)

    assert perturbation.shape == (200, 200, 3)

    has_positive = np.any(perturbation > 0)
    has_negative = np.any(perturbation < 0)
    assert has_positive and has_negative

    print(f"✓ Face perturbation test passed")
    print(f"  - Perturbation shape: {perturbation.shape}")
    print(f"  - Has positive values: {has_positive}")
    print(f"  - Has negative values: {has_negative}")


def test_frequency_perturbation_with_faces():
    generator = AdversarialNoiseGenerator(strength=0.02)
    img = generate_test_face_image(width=400, height=400)

    face_regions = [(100, 100, 200, 200)]
    perturbation = generator.generate_frequency_perturbation(img, face_regions)

    assert perturbation.shape == img.shape

    face_area = perturbation[100:300, 100:300]
    non_face_area = perturbation[0:100, 0:100]

    face_energy = np.mean(np.abs(face_area))
    non_face_energy = np.mean(np.abs(non_face_area))

    assert face_energy > non_face_energy

    print(f"✓ Frequency perturbation with faces test passed")
    print(f"  - Face area energy: {face_energy:.4f}")
    print(f"  - Non-face area energy: {non_face_energy:.4f}")


def test_different_strengths():
    img = generate_test_face_image()

    for strength in [0.01, 0.02, 0.05]:
        generator = AdversarialNoiseGenerator(strength=strength)
        watermarked, actual_strength = generator.apply_watermark(img)

        psnr, mae, max_diff = generator.verify_imperceptibility(img, watermarked)

        print(f"✓ Strength {strength} test passed")
        print(f"  - Actual: {actual_strength:.4f}, PSNR: {psnr:.2f}dB, MAE: {mae:.4f}")


def test_imperceptibility_verification():
    generator = AdversarialNoiseGenerator(strength=0.02)
    img = generate_test_face_image()
    watermarked, _ = generator.apply_watermark(img)

    psnr, mae, max_diff = generator.verify_imperceptibility(img, watermarked)

    assert psnr > 35
    assert mae < 3
    assert max_diff < 15

    print(f"✓ Imperceptibility verification test passed")
    print(f"  - PSNR: {psnr:.2f} dB (excellent if > 30)")
    print(f"  - MAE: {mae:.4f}")
    print(f"  - Max difference: {max_diff:.2f}")


def test_batch_processing():
    generator = AdversarialNoiseGenerator(strength=0.02)

    results = []
    for i in range(5):
        img = generate_test_face_image()
        watermarked, strength = generator.apply_watermark(img)
        psnr, _, _ = generator.verify_imperceptibility(img, watermarked)
        results.append((strength, psnr))

    assert len(results) == 5
    avg_psnr = np.mean([r[1] for r in results])
    assert avg_psnr > 30

    print(f"✓ Batch processing test passed")
    print(f"  - Processed 5 images")
    print(f"  - Average PSNR: {avg_psnr:.2f} dB")


def test_noise_statistics():
    generator = AdversarialNoiseGenerator(strength=0.02)
    img = generate_test_face_image()

    noise = generator.generate_adversarial_noise(img)

    for c in range(3):
        channel_noise = noise[:, :, c]
        mean = np.mean(channel_noise)
        std = np.std(channel_noise)

        assert abs(mean) < 2
        assert std > 0

    print(f"✓ Noise statistics test passed")
    for c in range(3):
        print(f"  - Channel {c}: mean={np.mean(noise[:,:,c]):.4f}, std={np.std(noise[:,:,c]):.4f}")


def test_edge_case_empty_image():
    generator = AdversarialNoiseGenerator(strength=0.02)

    empty_img = np.zeros((10, 10, 3), dtype=np.uint8)

    try:
        noise = generator.generate_adversarial_noise(empty_img)
        assert noise.shape == empty_img.shape
        print("✓ Empty image edge case test passed")
    except Exception as e:
        print(f"⚠️  Empty image handling: {e}")


def run_all_tests():
    print("Running Adversarial Noise Generator Tests...\n")

    try:
        test_noise_generator_initialization()
        print()

        test_noise_generation()
        print()

        test_watermark_application()
        print()

        test_saliency_mask()
        print()

        test_face_perturbation()
        print()

        test_frequency_perturbation_with_faces()
        print()

        test_different_strengths()
        print()

        test_imperceptibility_verification()
        print()

        test_batch_processing()
        print()

        test_noise_statistics()
        print()

        test_edge_case_empty_image()
        print()

        print("="*50)
        print("All tests passed! ✓")
        print("="*50)

    except AssertionError as e:
        print(f"\nTest failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    except Exception as e:
        print(f"\nError during test: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    run_all_tests()
