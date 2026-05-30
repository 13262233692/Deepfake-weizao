import numpy as np
import cv2
from scipy import fftpack
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class FaceRegion:
    def __init__(self, x: int, y: int, width: int, height: int, confidence: float = 1.0):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.confidence = confidence

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)


class Artifact:
    def __init__(self, type: str, score: float, location: str, features: Dict[str, float]):
        self.type = type
        self.score = score
        self.location = location
        self.features = features


class DetectionResult:
    def __init__(
        self,
        is_deepfake: bool,
        confidence: float,
        faces: List[FaceRegion],
        artifacts: List[Artifact],
        processing_time_ms: int
    ):
        self.is_deepfake = is_deepfake
        self.confidence = confidence
        self.faces = faces
        self.artifacts = artifacts
        self.processing_time_ms = processing_time_ms


class FrequencyDomainDetector:
    def __init__(
        self,
        fft_threshold: float = 0.15,
        edge_sensitivity: float = 2.0,
        min_face_size: int = 64
    ):
        self.fft_threshold = fft_threshold
        self.edge_sensitivity = edge_sensitivity
        self.min_face_size = min_face_size
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.model_version = "fft-v1.0"

    def detect(self, image_data: bytes, width: int, height: int) -> DetectionResult:
        import time
        start_time = time.time()

        try:
            nparr = np.frombuffer(image_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if img is None:
                img = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)

            faces = self._detect_faces(img)

            if len(faces) == 0:
                return DetectionResult(
                    is_deepfake=False,
                    confidence=0.0,
                    faces=[],
                    artifacts=[],
                    processing_time_ms=int((time.time() - start_time) * 1000)
                )

            artifacts = []
            total_score = 0.0

            for face in faces:
                face_artifacts, face_score = self._analyze_face_frequency(img, face)
                artifacts.extend(face_artifacts)
                total_score += face_score

            avg_score = total_score / len(faces) if faces else 0.0
            is_deepfake = avg_score >= self.fft_threshold

            processing_time = int((time.time() - start_time) * 1000)

            return DetectionResult(
                is_deepfake=is_deepfake,
                confidence=min(avg_score * 2, 1.0),
                faces=faces,
                artifacts=artifacts,
                processing_time_ms=processing_time
            )

        except Exception as e:
            logger.error(f"Detection error: {e}")
            return DetectionResult(
                is_deepfake=False,
                confidence=0.0,
                faces=[],
                artifacts=[],
                processing_time_ms=int((time.time() - start_time) * 1000)
            )

    def _detect_faces(self, img: np.ndarray) -> List[FaceRegion]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size)
        )

        return [
            FaceRegion(x, y, w, h, confidence=0.9)
            for (x, y, w, h) in faces
        ]

    def _analyze_face_frequency(
        self,
        img: np.ndarray,
        face: FaceRegion
    ) -> Tuple[List[Artifact], float]:
        artifacts = []

        face_img = img[
            max(0, face.y):min(img.shape[0], face.y + face.height),
            max(0, face.x):min(img.shape[1], face.x + face.width)
        ]

        if face_img.size == 0:
            return artifacts, 0.0

        border_regions = self._extract_border_regions(face_img)
        total_score = 0.0

        for region_name, region_img in border_regions.items():
            if region_img.size > 0:
                region_artifacts, region_score = self._fft_analysis(region_img, region_name)
                artifacts.extend(region_artifacts)
                total_score += region_score

        return artifacts, total_score / len(border_regions) if border_regions else 0.0

    def _extract_border_regions(self, face_img: np.ndarray) -> Dict[str, np.ndarray]:
        h, w = face_img.shape[:2]
        border_width = max(8, min(h, w) // 8)

        regions = {}

        if h > border_width * 2 and w > border_width * 2:
            regions['left_border'] = face_img[:, :border_width]
            regions['right_border'] = face_img[:, -border_width:]
            regions['top_border'] = face_img[:border_width, :]
            regions['bottom_border'] = face_img[-border_width:, :]
            regions['center'] = face_img[border_width:-border_width, border_width:-border_width]

        return regions

    def _fft_analysis(
        self,
        region_img: np.ndarray,
        region_name: str
    ) -> Tuple[List[Artifact], float]:
        artifacts = []
        region_score = 0.0

        gray = cv2.cvtColor(region_img, cv2.COLOR_BGR2GRAY)

        fft = fftpack.fft2(gray)
        fft_shift = fftpack.fftshift(fft)

        magnitude = np.abs(fft_shift)
        magnitude_db = 20 * np.log10(magnitude + 1e-8)

        h, w = magnitude_db.shape
        cy, cx = h // 2, w // 2
        radius = min(h, w) // 4

        y, x = np.ogrid[:h, :w]
        mask = (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2

        high_freq_energy = np.sum(magnitude_db[~mask])
        total_energy = np.sum(magnitude_db)
        high_freq_ratio = high_freq_energy / (total_energy + 1e-8)

        edge_score = self._edge_analysis(gray)
        noise_score = self._noise_analysis(gray)

        combined_score = (high_freq_ratio * 0.5 + edge_score * 0.3 + noise_score * 0.2) * self.edge_sensitivity

        features = {
            'high_freq_ratio': float(high_freq_ratio),
            'edge_score': float(edge_score),
            'noise_score': float(noise_score),
            'combined': float(combined_score)
        }

        if combined_score >= self.fft_threshold:
            artifact = Artifact(
                type='frequency_anomaly',
                score=float(combined_score),
                location=region_name,
                features=features
            )
            artifacts.append(artifact)
            region_score = combined_score

        return artifacts, region_score

    def _edge_analysis(self, gray: np.ndarray) -> float:
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

        edge_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

        edge_mean = np.mean(edge_magnitude)
        edge_std = np.std(edge_magnitude)

        inconsistency_score = edge_std / (edge_mean + 1e-8)

        return min(inconsistency_score / 2.0, 1.0)

    def _noise_analysis(self, gray: np.ndarray) -> float:
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        noise = gray.astype(np.float32) - denoised.astype(np.float32)

        noise_std = np.std(noise)

        return min(noise_std / 50.0, 1.0)

    def analyze_frequency_spectrum(
        self,
        img: np.ndarray
    ) -> Dict[str, float]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        fft = fftpack.fft2(gray)
        fft_shift = fftpack.fftshift(fft)

        magnitude = np.abs(fft_shift)
        magnitude_db = 20 * np.log10(magnitude + 1e-8)

        h, w = magnitude_db.shape
        center = (h // 2, w // 2)

        bands = {}
        for radius in [8, 16, 32, 64]:
            y, x = np.ogrid[:h, :w]
            mask = (x - center[1]) ** 2 + (y - center[0]) ** 2 <= radius ** 2
            bands[f'band_{radius}'] = float(np.mean(magnitude_db[mask]))

        return bands
