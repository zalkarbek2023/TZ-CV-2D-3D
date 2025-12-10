"""
Модуль предобработки изображений архитектурных планов.

Включает операции:
- Загрузка и конвертация изображений
- Денойзинг (удаление шума)
- Бинаризация (адаптивная и Otsu)
- Морфологические операции
- Коррекция перспективы
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class PreprocessConfig:
    """Конфигурация параметров предобработки."""
    
    # Денойзинг
    denoise_strength: int = 10
    denoise_template_window: int = 7
    denoise_search_window: int = 21
    
    # Бинаризация
    binarize_method: str = "adaptive"  # "adaptive" или "otsu"
    adaptive_block_size: int = 11
    adaptive_c: int = 2
    
    # Морфология
    morph_kernel_size: int = 3
    morph_iterations: int = 1
    
    # Контраст
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    
    # Ресайз
    max_dimension: Optional[int] = 2000  # Максимальный размер стороны


class ImagePreprocessor:
    """
    Класс для предобработки изображений архитектурных планов.
    
    Пайплайн предобработки:
    1. Загрузка изображения
    2. Ресайз (опционально)
    3. Конвертация в grayscale
    4. Улучшение контраста (CLAHE)
    5. Денойзинг
    6. Бинаризация
    7. Морфологические операции
    
    Example:
        >>> preprocessor = ImagePreprocessor()
        >>> binary_image = preprocessor.preprocess_pipeline("floor_plan.png")
    """
    
    def __init__(self, config: Optional[PreprocessConfig] = None):
        """
        Инициализация препроцессора.
        
        Args:
            config: Конфигурация параметров. Если None, используются значения по умолчанию.
        """
        self.config = config or PreprocessConfig()
        logger.info(f"ImagePreprocessor инициализирован с конфигурацией: {self.config}")
    
    def load_image(self, path: str) -> np.ndarray:
        """
        Загрузка изображения из файла.
        
        Args:
            path: Путь к файлу изображения (JPG, PNG, BMP и др.)
        
        Returns:
            Изображение в формате BGR (numpy array)
        
        Raises:
            FileNotFoundError: Если файл не найден
            ValueError: Если файл не является валидным изображением
        """
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Файл не найден: {path}")
        
        image = cv2.imread(str(path))
        
        if image is None:
            raise ValueError(f"Не удалось загрузить изображение: {path}")
        
        logger.info(f"Загружено изображение: {path}, размер: {image.shape}")
        return image
    
    def resize_image(self, image: np.ndarray, max_dim: Optional[int] = None) -> np.ndarray:
        """
        Ресайз изображения с сохранением пропорций.
        
        Args:
            image: Входное изображение
            max_dim: Максимальный размер большей стороны. 
                     Если None, используется значение из конфига.
        
        Returns:
            Ресайзнутое изображение или оригинал, если ресайз не нужен
        """
        max_dim = max_dim or self.config.max_dimension
        
        if max_dim is None:
            return image
        
        h, w = image.shape[:2]
        max_current = max(h, w)
        
        if max_current <= max_dim:
            return image
        
        scale = max_dim / max_current
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        logger.debug(f"Изображение ресайзнуто: {w}x{h} -> {new_w}x{new_h}")
        
        return resized
    
    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Конвертация изображения в оттенки серого.
        
        Args:
            image: Входное изображение (BGR или уже grayscale)
        
        Returns:
            Grayscale изображение
        """
        if len(image.shape) == 2:
            return image
        
        if len(image.shape) == 3 and image.shape[2] == 1:
            return image.squeeze()
        
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Улучшение контраста с помощью CLAHE.
        
        CLAHE (Contrast Limited Adaptive Histogram Equalization) улучшает
        локальный контраст, что помогает выделить стены на планах с
        неравномерным освещением.
        
        Args:
            image: Grayscale изображение
        
        Returns:
            Изображение с улучшенным контрастом
        """
        clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=self.config.clahe_tile_grid_size
        )
        return clahe.apply(image)
    
    def denoise(self, image: np.ndarray, strength: Optional[int] = None) -> np.ndarray:
        """
        Удаление шума с изображения.
        
        Использует Non-Local Means Denoising - алгоритм, который усредняет
        похожие патчи изображения, эффективно удаляя шум при сохранении границ.
        
        Args:
            image: Grayscale изображение
            strength: Сила денойзинга. Больше значение = сильнее сглаживание.
                     Если None, используется значение из конфига.
        
        Returns:
            Изображение с удаленным шумом
        """
        strength = strength or self.config.denoise_strength
        
        denoised = cv2.fastNlMeansDenoising(
            image,
            None,
            h=strength,
            templateWindowSize=self.config.denoise_template_window,
            searchWindowSize=self.config.denoise_search_window
        )
        
        logger.debug(f"Применен денойзинг с силой {strength}")
        return denoised
    
    def binarize(
        self, 
        image: np.ndarray, 
        method: Optional[str] = None,
        invert: bool = True
    ) -> np.ndarray:
        """
        Бинаризация изображения (преобразование в черно-белое).
        
        Два метода:
        - "adaptive": Адаптивная бинаризация, учитывает локальное окружение пикселя.
                      Лучше работает при неравномерном освещении.
        - "otsu": Автоматический подбор порога по методу Otsu.
                  Работает лучше при равномерном освещении.
        
        Args:
            image: Grayscale изображение
            method: Метод бинаризации ("adaptive" или "otsu")
            invert: Инвертировать результат (стены белые, фон черный)
        
        Returns:
            Бинарное изображение (0 и 255)
        """
        method = method or self.config.binarize_method
        
        if method == "adaptive":
            # Адаптивная бинаризация - вычисляет порог для каждого региона отдельно
            binary = cv2.adaptiveThreshold(
                image,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY,
                self.config.adaptive_block_size,
                self.config.adaptive_c
            )
        elif method == "otsu":
            # Метод Otsu - автоматически определяет оптимальный порог
            thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
            _, binary = cv2.threshold(
                image, 
                0, 
                255, 
                thresh_type + cv2.THRESH_OTSU
            )
        else:
            raise ValueError(f"Неизвестный метод бинаризации: {method}")
        
        logger.debug(f"Применена бинаризация методом '{method}'")
        return binary
    
    def clean_morphology(
        self, 
        image: np.ndarray, 
        kernel_size: Optional[int] = None,
        iterations: Optional[int] = None
    ) -> np.ndarray:
        """
        Морфологические операции для очистки изображения.
        
        Последовательность операций:
        1. Closing (дилатация -> эрозия): заполняет маленькие дыры и соединяет
           близкие объекты. Помогает объединить прерывистые линии стен.
        2. Opening (эрозия -> дилатация): удаляет мелкий шум и тонкие выступы.
           Помогает убрать артефакты сканирования.
        
        Args:
            image: Бинарное изображение
            kernel_size: Размер ядра морфологических операций
            iterations: Количество итераций
        
        Returns:
            Очищенное бинарное изображение
        """
        kernel_size = kernel_size or self.config.morph_kernel_size
        iterations = iterations or self.config.morph_iterations
        
        # Создаем структурирующий элемент (ядро)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, 
            (kernel_size, kernel_size)
        )
        
        # Closing - соединяем прерывистые линии стен
        closed = cv2.morphologyEx(
            image, 
            cv2.MORPH_CLOSE, 
            kernel, 
            iterations=iterations
        )
        
        # Opening - удаляем мелкий шум
        opened = cv2.morphologyEx(
            closed, 
            cv2.MORPH_OPEN, 
            kernel, 
            iterations=iterations
        )
        
        logger.debug(f"Применены морфологические операции: kernel={kernel_size}, iterations={iterations}")
        return opened
    
    def correct_perspective(self, image: np.ndarray) -> np.ndarray:
        """
        Коррекция перспективы изображения.
        
        Автоматически определяет углы документа и выполняет перспективную
        трансформацию для выравнивания изображения.
        
        Args:
            image: Входное изображение (BGR)
        
        Returns:
            Выровненное изображение
        
        Note:
            Если углы документа не найдены, возвращается оригинальное изображение.
        """
        gray = self.to_grayscale(image.copy())
        
        # Размытие для уменьшения шума
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Детекция краев
        edges = cv2.Canny(blurred, 50, 150)
        
        # Находим контуры
        contours, _ = cv2.findContours(
            edges, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            logger.warning("Контуры документа не найдены, пропускаем коррекцию перспективы")
            return image
        
        # Ищем самый большой контур (предполагаем, что это документ)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Аппроксимируем контур до 4 точек
        epsilon = 0.02 * cv2.arcLength(largest_contour, True)
        approx = cv2.approxPolyDP(largest_contour, epsilon, True)
        
        if len(approx) != 4:
            logger.warning(f"Найдено {len(approx)} углов вместо 4, пропускаем коррекцию")
            return image
        
        # Упорядочиваем точки: top-left, top-right, bottom-right, bottom-left
        pts = approx.reshape(4, 2).astype(np.float32)
        rect = self._order_points(pts)
        
        # Вычисляем размеры нового изображения
        (tl, tr, br, bl) = rect
        width_a = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        width_b = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        max_width = max(int(width_a), int(width_b))
        
        height_a = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        height_b = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        max_height = max(int(height_a), int(height_b))
        
        # Точки назначения
        dst = np.array([
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1]
        ], dtype=np.float32)
        
        # Выполняем перспективную трансформацию
        matrix = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(image, matrix, (max_width, max_height))
        
        logger.info("Коррекция перспективы выполнена успешно")
        return warped
    
    def _order_points(self, pts: np.ndarray) -> np.ndarray:
        """
        Упорядочивание 4 точек в порядке: TL, TR, BR, BL.
        
        Args:
            pts: Массив из 4 точек
        
        Returns:
            Упорядоченный массив точек
        """
        rect = np.zeros((4, 2), dtype=np.float32)
        
        # Сумма координат: TL минимальна, BR максимальна
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]  # Top-left
        rect[2] = pts[np.argmax(s)]  # Bottom-right
        
        # Разность координат: TR минимальна, BL максимальна
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]  # Top-right
        rect[3] = pts[np.argmax(diff)]  # Bottom-left
        
        return rect
    
    def preprocess_pipeline(
        self, 
        path: str,
        apply_perspective_correction: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Полный пайплайн предобработки изображения.
        
        Этапы:
        1. Загрузка изображения
        2. Ресайз (если необходимо)
        3. Коррекция перспективы (опционально)
        4. Конвертация в grayscale
        5. Улучшение контраста (CLAHE)
        6. Денойзинг
        7. Бинаризация
        8. Морфологические операции
        
        Args:
            path: Путь к изображению
            apply_perspective_correction: Применять ли коррекцию перспективы
        
        Returns:
            Tuple из:
            - binary_image: Обработанное бинарное изображение
            - original_image: Оригинальное изображение (для визуализации)
            - metadata: Словарь с метаданными (размеры, параметры)
        """
        logger.info(f"Запуск пайплайна предобработки для: {path}")
        
        # 1. Загрузка
        original = self.load_image(path)
        
        # 2. Ресайз
        resized = self.resize_image(original)
        
        # 3. Коррекция перспективы (опционально)
        if apply_perspective_correction:
            resized = self.correct_perspective(resized)
        
        # 4. Grayscale
        gray = self.to_grayscale(resized)
        
        # 5. Улучшение контраста
        enhanced = self.enhance_contrast(gray)
        
        # 6. Денойзинг
        denoised = self.denoise(enhanced)
        
        # 7. Бинаризация
        binary = self.binarize(denoised)
        
        # 8. Морфология
        cleaned = self.clean_morphology(binary)
        
        # Метаданные
        metadata = {
            "original_size": original.shape[:2],
            "processed_size": cleaned.shape[:2],
            "config": {
                "binarize_method": self.config.binarize_method,
                "denoise_strength": self.config.denoise_strength,
                "morph_kernel_size": self.config.morph_kernel_size,
            }
        }
        
        logger.info(f"Предобработка завершена. Размер: {cleaned.shape}")
        return cleaned, resized, metadata
