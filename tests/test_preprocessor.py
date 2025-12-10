"""
Тесты для модуля предобработки изображений.
"""

import pytest
import numpy as np
import cv2
import sys
from pathlib import Path

# Добавляем путь к src
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessor import ImagePreprocessor, PreprocessConfig


class TestPreprocessConfig:
    """Тесты для PreprocessConfig."""
    
    def test_default_config(self):
        """Проверка значений по умолчанию."""
        config = PreprocessConfig()
        
        assert config.denoise_strength == 10
        assert config.binarize_method == "adaptive"
        assert config.morph_kernel_size == 3
        assert config.max_dimension == 2000
    
    def test_custom_config(self):
        """Проверка кастомной конфигурации."""
        config = PreprocessConfig(
            denoise_strength=20,
            binarize_method="otsu"
        )
        
        assert config.denoise_strength == 20
        assert config.binarize_method == "otsu"


class TestImagePreprocessor:
    """Тесты для ImagePreprocessor."""
    
    @pytest.fixture
    def preprocessor(self):
        """Создание экземпляра препроцессора."""
        return ImagePreprocessor()
    
    @pytest.fixture
    def sample_image(self):
        """Создание тестового изображения."""
        # Создаем простое изображение 100x100 с белым фоном и черными линиями
        image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        
        # Рисуем горизонтальную линию
        cv2.line(image, (10, 50), (90, 50), (0, 0, 0), 2)
        
        # Рисуем вертикальную линию
        cv2.line(image, (50, 10), (50, 90), (0, 0, 0), 2)
        
        return image
    
    def test_to_grayscale_bgr(self, preprocessor, sample_image):
        """Тест конвертации BGR в grayscale."""
        gray = preprocessor.to_grayscale(sample_image)
        
        assert len(gray.shape) == 2
        assert gray.shape == (100, 100)
    
    def test_to_grayscale_already_gray(self, preprocessor):
        """Тест конвертации уже grayscale изображения."""
        gray_input = np.zeros((50, 50), dtype=np.uint8)
        gray_output = preprocessor.to_grayscale(gray_input)
        
        assert np.array_equal(gray_input, gray_output)
    
    def test_resize_image_no_resize_needed(self, preprocessor, sample_image):
        """Тест ресайза когда он не нужен."""
        resized = preprocessor.resize_image(sample_image, max_dim=200)
        
        assert resized.shape == sample_image.shape
    
    def test_resize_image_downscale(self, preprocessor):
        """Тест уменьшения изображения."""
        large_image = np.zeros((1000, 2000, 3), dtype=np.uint8)
        resized = preprocessor.resize_image(large_image, max_dim=500)
        
        assert max(resized.shape[:2]) <= 500
    
    def test_binarize_adaptive(self, preprocessor, sample_image):
        """Тест адаптивной бинаризации."""
        gray = preprocessor.to_grayscale(sample_image)
        binary = preprocessor.binarize(gray, method="adaptive")
        
        assert binary.dtype == np.uint8
        assert set(np.unique(binary)).issubset({0, 255})
    
    def test_binarize_otsu(self, preprocessor, sample_image):
        """Тест бинаризации Otsu."""
        gray = preprocessor.to_grayscale(sample_image)
        binary = preprocessor.binarize(gray, method="otsu")
        
        assert binary.dtype == np.uint8
        assert set(np.unique(binary)).issubset({0, 255})
    
    def test_binarize_invalid_method(self, preprocessor, sample_image):
        """Тест ошибки при неверном методе бинаризации."""
        gray = preprocessor.to_grayscale(sample_image)
        
        with pytest.raises(ValueError):
            preprocessor.binarize(gray, method="invalid")
    
    def test_clean_morphology(self, preprocessor, sample_image):
        """Тест морфологических операций."""
        gray = preprocessor.to_grayscale(sample_image)
        binary = preprocessor.binarize(gray)
        cleaned = preprocessor.clean_morphology(binary)
        
        assert cleaned.shape == binary.shape
        assert cleaned.dtype == np.uint8
    
    def test_denoise(self, preprocessor, sample_image):
        """Тест денойзинга."""
        gray = preprocessor.to_grayscale(sample_image)
        denoised = preprocessor.denoise(gray)
        
        assert denoised.shape == gray.shape
        assert denoised.dtype == np.uint8
    
    def test_enhance_contrast(self, preprocessor, sample_image):
        """Тест улучшения контраста."""
        gray = preprocessor.to_grayscale(sample_image)
        enhanced = preprocessor.enhance_contrast(gray)
        
        assert enhanced.shape == gray.shape
        assert enhanced.dtype == np.uint8


class TestImagePreprocessorFileOps:
    """Тесты для операций с файлами."""
    
    @pytest.fixture
    def preprocessor(self):
        return ImagePreprocessor()
    
    def test_load_image_not_found(self, preprocessor):
        """Тест ошибки при отсутствии файла."""
        with pytest.raises(FileNotFoundError):
            preprocessor.load_image("nonexistent_file.png")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
