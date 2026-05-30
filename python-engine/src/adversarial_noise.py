import numpy as np
import cv2
from scipy import fftpack
from typing import Tuple, Optional, List
import logging

logger = logging.getLogger(__name__)


class AdversarialNoiseGenerator:
    def __init__(
        self,
        strength: float = 0.02,
        frequency_range: Tuple[int, int] = (8, 64),
        use_saliency_mask: bool = True
    ):
        self.strength = strength
        self.freq_min, self.freq_max = frequency_range
        self.use_saliency_mask = use_saliency_mask
        self._rng = np.random.RandomState(42)

    def generate_adversarial_noise(
        self,
        image: np.ndarray,
        strength: Optional[float] = None
    ) -> np.ndarray:
        if strength is None:
            strength = self.strength

        h, w = image.shape[:2]
        noise = np.zeros((h, w, 3), dtype=np.float32)

        for channel in range(3):
            channel_noise = self._generate_channel_noise(h, w, strength)
            noise[:, :, channel] = channel_noise

        if self.use_saliency_mask:
            mask = self._compute_saliency_mask(image)
            noise = noise * mask[:, :, np.newaxis]

        return noise

    def _generate_channel_noise(
        self,
        height: int,
        width: int,
        strength: float
    ) -> np.ndarray:
        h, w = height, width

        freq_noise = np.zeros((h, w), dtype=np.complex128)

        cy, cx = h // 2, w // 2

        for y in range(h):
            for x in range(w):
                dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
                if self.freq_min <= dist <= self.freq_max:
                    phase = self._rng.uniform(0, 2 * np.pi)
                    magnitude = strength * 255 * np.exp(-dist / (self.freq_max * 0.5))
                    freq_noise[y, x] = magnitude * np.exp(1j * phase)

        freq_noise = freq_noise + np.conj(np.flipud(np.fliplr(freq_noise)))

        spatial_noise = np.real(fftpack.ifft2(fftpack.ifftshift(freq_noise)))

        spatial_noise = (spatial_noise - spatial_noise.min()) / (spatial_noise.max() - spatial_noise.min() + 1e-8)
        spatial_noise = (spatial_noise - 0.5) * 2 * strength * 255

        return spatial_noise.astype(np.float32)

    def _compute_saliency_mask(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edge_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        texture = np.abs(laplacian)

        saliency = edge_magnitude * 0.7 + texture * 0.3

        saliency = cv2.GaussianBlur(saliency, (15, 15), 0)

        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)

        saliency = 0.3 + saliency * 0.7

        return saliency.astype(np.float32)

    def apply_watermark(
        self,
        image: np.ndarray,
        strength: Optional[float] = None
    ) -> Tuple[np.ndarray, float]:
        if strength is None:
            strength = self.strength

        noise = self.generate_adversarial_noise(image, strength)

        watermarked = image.astype(np.float32) + noise
        watermarked = np.clip(watermarked, 0, 255).astype(np.uint8)

        actual_strength = np.mean(np.abs(watermarked.astype(np.float32) - image.astype(np.float32))) / 255

        return watermarked, actual_strength

    def generate_frequency_perturbation(
        self,
        image: np.ndarray,
        face_regions: Optional[List[Tuple[int, int, int, int]]] = None
    ) -> np.ndarray:
        h, w = image.shape[:2]
        perturbation = np.zeros((h, w, 3), dtype=np.float32)

        if face_regions:
            for (x, y, fw, fh) in face_regions:
                region_noise = self._generate_face_perturbation(fw, fh)

                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(w, x + fw)
                y2 = min(h, y + fh)

                nx1 = x1 - x
                ny1 = y1 - y
                nx2 = nx1 + (x2 - x1)
                ny2 = ny1 + (y2 - y1)

                perturbation[y1:y2, x1:x2] += region_noise[ny1:ny2, nx1:nx2]
        else:
            perturbation = self.generate_adversarial_noise(image)

        return perturbation

    def _generate_face_perturbation(self, width: int, height: int) -> np.ndarray:
        perturbation = np.zeros((height, width, 3), dtype=np.float32)

        landmark_points = [
            (width * 0.3, height * 0.35),
            (width * 0.7, height * 0.35),
            (width * 0.5, height * 0.5),
            (width * 0.5, height * 0.65),
            (width * 0.35, height * 0.75),
            (width * 0.65, height * 0.75),
        ]

        for (px, py) in landmark_points:
            gaussian = self._create_2d_gaussian(width, height, px, py, min(width, height) * 0.15)
            for c in range(3):
                direction = 1 if c % 2 == 0 else -1
                perturbation[:, :, c] += gaussian * direction * self.strength * 255

        return perturbation

    def _create_2d_gaussian(
        self,
        width: int,
        height: int,
        center_x: float,
        center_y: float,
        sigma: float
    ) -> np.ndarray:
        x = np.arange(width)
        y = np.arange(height)
        x, y = np.meshgrid(x, y)

        gaussian = np.exp(-((x - center_x) ** 2 + (y - center_y) ** 2) / (2 * sigma ** 2))
        return gaussian.astype(np.float32)

    def verify_imperceptibility(
        self,
        original: np.ndarray,
        watermarked: np.ndarray
    ) -> Tuple[float, float, float]:
        original_float = original.astype(np.float32)
        watermarked_float = watermarked.astype(np.float32)

        mse = np.mean((original_float - watermarked_float) ** 2)
        psnr = 10 * np.log10((255 ** 2) / (mse + 1e-10))

        mae = np.mean(np.abs(original_float - watermarked_float))

        max_diff = np.max(np.abs(original_float - watermarked_float))

        return psnr, mae, max_diff

    def optimize_for_model(
        self,
        image: np.ndarray,
        iterations: int = 10,
        learning_rate: float = 0.01
    ) -> np.ndarray:
        perturbation = np.zeros_like(image, dtype=np.float32)

        for i in range(iterations):
            perturbed = np.clip(image.astype(np.float32) + perturbation, 0, 255)

            gradient = self._estimate_gradient(perturbed)

            perturbation += learning_rate * gradient

            perturbation = np.clip(perturbation, -self.strength * 255, self.strength * 255)

        return perturbation

    def _estimate_gradient(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_BGR2GRAY)

        dx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        dy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

        gradient_magnitude = np.sqrt(dx ** 2 + dy ** 2)

        gradient_3d = np.stack([gradient_magnitude, -gradient_magnitude, gradient_magnitude * 0.5], axis=-1)

        gradient_3d = gradient_3d / (np.max(np.abs(gradient_3d)) + 1e-8)

        return gradient_3d.astype(np.float32)
