"""
Валидаторы и обработчики ошибок для Floor Plan Parser.

Включает:
- Валидация входных изображений
- Валидация конфигурации
- Пользовательские исключения
- Обёртки для безопасного выполнения
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Any, Callable
from functools import wraps
import logging

logger = logging.getLogger(__name__)


# ============ Пользовательские исключения ============

class FloorPlanParserError(Exception):
    """Базовое исключение для Floor Plan Parser."""
    pass


class ImageLoadError(FloorPlanParserError):
    """Ошибка при загрузке изображения."""
    def __init__(self, path: str, reason: str = "Unknown"):
        self.path = path
        self.reason = reason
        super().__init__(f"Не удалось загрузить изображение '{path}': {reason}")


class ImageValidationError(FloorPlanParserError):
    """Ошибка валидации изображения."""
    def __init__(self, path: str, reason: str):
        self.path = path
        self.reason = reason
        super().__init__(f"Изображение '{path}' не прошло валидацию: {reason}")


class ConfigValidationError(FloorPlanParserError):
    """Ошибка валидации конфигурации."""
    def __init__(self, field: str, value: Any, reason: str):
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__(f"Неверное значение конфигурации '{field}={value}': {reason}")


class ProcessingError(FloorPlanParserError):
    """Ошибка во время обработки."""
    def __init__(self, stage: str, reason: str):
        self.stage = stage
        self.reason = reason
        super().__init__(f"Ошибка на этапе '{stage}': {reason}")


# ============ Валидаторы ============

class ImageValidator:
    """Валидатор изображений."""
    
    # Поддерживаемые форматы
    SUPPORTED_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp'}
    
    # Ограничения
    MIN_DIMENSION = 100  # Минимальный размер
    MAX_DIMENSION = 10000  # Максимальный размер
    MIN_FILE_SIZE = 1024  # 1 KB
    MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB
    
    @classmethod
    def validate_path(cls, path: str) -> Path:
        """
        Валидация пути к файлу.
        
        Args:
            path: Путь к файлу
        
        Returns:
            Объект Path
        
        Raises:
            ImageLoadError: Если файл не существует или недоступен
        """
        path_obj = Path(path)
        
        if not path_obj.exists():
            raise ImageLoadError(path, "Файл не существует")
        
        if not path_obj.is_file():
            raise ImageLoadError(path, "Путь не является файлом")
        
        if path_obj.suffix.lower() not in cls.SUPPORTED_EXTENSIONS:
            raise ImageLoadError(
                path, 
                f"Неподдерживаемый формат. Поддерживаются: {', '.join(cls.SUPPORTED_EXTENSIONS)}"
            )
        
        # Проверка размера файла
        file_size = path_obj.stat().st_size
        if file_size < cls.MIN_FILE_SIZE:
            raise ImageLoadError(path, f"Файл слишком маленький ({file_size} байт)")
        if file_size > cls.MAX_FILE_SIZE:
            raise ImageLoadError(path, f"Файл слишком большой ({file_size / 1024 / 1024:.1f} MB)")
        
        return path_obj
    
    @classmethod
    def validate_image(cls, image: np.ndarray, path: str = "unknown") -> None:
        """
        Валидация загруженного изображения.
        
        Args:
            image: Numpy массив изображения
            path: Путь (для сообщений об ошибках)
        
        Raises:
            ImageValidationError: Если изображение невалидно
        """
        if image is None:
            raise ImageValidationError(path, "Изображение не было загружено (None)")
        
        if not isinstance(image, np.ndarray):
            raise ImageValidationError(path, f"Неверный тип данных: {type(image)}")
        
        if len(image.shape) < 2:
            raise ImageValidationError(path, f"Неверная размерность: {image.shape}")
        
        height, width = image.shape[:2]
        
        if width < cls.MIN_DIMENSION or height < cls.MIN_DIMENSION:
            raise ImageValidationError(
                path, 
                f"Изображение слишком маленькое: {width}x{height} (минимум {cls.MIN_DIMENSION})"
            )
        
        if width > cls.MAX_DIMENSION or height > cls.MAX_DIMENSION:
            raise ImageValidationError(
                path,
                f"Изображение слишком большое: {width}x{height} (максимум {cls.MAX_DIMENSION})"
            )
        
        # Проверка на пустое изображение
        if np.all(image == 0) or np.all(image == 255):
            raise ImageValidationError(path, "Изображение полностью черное или белое")
    
    @classmethod
    def validate_binary(cls, binary_image: np.ndarray, path: str = "unknown") -> None:
        """
        Валидация бинарного изображения.
        
        Args:
            binary_image: Бинарное изображение
            path: Путь (для сообщений)
        
        Raises:
            ImageValidationError: Если изображение невалидно
        """
        if binary_image is None:
            raise ImageValidationError(path, "Бинарное изображение None")
        
        if len(binary_image.shape) != 2:
            raise ImageValidationError(
                path, 
                f"Бинарное изображение должно быть 2D, получено: {binary_image.shape}"
            )
        
        unique_values = np.unique(binary_image)
        if len(unique_values) > 2:
            logger.warning(f"Бинарное изображение содержит {len(unique_values)} уникальных значений")


class ConfigValidator:
    """Валидатор конфигурации."""
    
    @staticmethod
    def validate_positive_int(value: Any, field: str, min_val: int = 1, max_val: int = 10000) -> int:
        """Валидация положительного целого числа."""
        try:
            int_val = int(value)
        except (TypeError, ValueError):
            raise ConfigValidationError(field, value, "Должно быть целым числом")
        
        if int_val < min_val:
            raise ConfigValidationError(field, value, f"Должно быть >= {min_val}")
        if int_val > max_val:
            raise ConfigValidationError(field, value, f"Должно быть <= {max_val}")
        
        return int_val
    
    @staticmethod
    def validate_positive_float(value: Any, field: str, min_val: float = 0.0, max_val: float = 1000.0) -> float:
        """Валидация положительного числа с плавающей точкой."""
        try:
            float_val = float(value)
        except (TypeError, ValueError):
            raise ConfigValidationError(field, value, "Должно быть числом")
        
        if float_val < min_val:
            raise ConfigValidationError(field, value, f"Должно быть >= {min_val}")
        if float_val > max_val:
            raise ConfigValidationError(field, value, f"Должно быть <= {max_val}")
        
        return float_val
    
    @staticmethod
    def validate_choice(value: Any, field: str, choices: List[str]) -> str:
        """Валидация значения из списка допустимых."""
        str_val = str(value)
        if str_val not in choices:
            raise ConfigValidationError(
                field, value, 
                f"Должно быть одним из: {', '.join(choices)}"
            )
        return str_val


# ============ Декораторы ============

def safe_execution(stage: str, default: Any = None):
    """
    Декоратор для безопасного выполнения функции.
    
    Args:
        stage: Название этапа (для логирования)
        default: Значение по умолчанию при ошибке
    """
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except FloorPlanParserError:
                raise  # Пробрасываем наши исключения
            except Exception as e:
                logger.error(f"Ошибка на этапе '{stage}': {e}")
                if default is not None:
                    logger.warning(f"Возвращаем значение по умолчанию: {default}")
                    return default
                raise ProcessingError(stage, str(e))
        return wrapper
    return decorator


def retry(max_attempts: int = 3, delay: float = 0.5):
    """
    Декоратор для повторных попыток выполнения.
    
    Args:
        max_attempts: Максимальное число попыток
        delay: Задержка между попытками (секунды)
    """
    import time
    
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_error = e
                    if attempt < max_attempts - 1:
                        logger.warning(f"Попытка {attempt + 1}/{max_attempts} не удалась: {e}")
                        time.sleep(delay)
            raise last_error
        return wrapper
    return decorator


# ============ Утилиты валидации результатов ============

def validate_detection_results(
    walls: List[Any],
    doors: List[Any],
    windows: List[Any],
    rooms: List[Any]
) -> List[str]:
    """
    Валидация результатов детекции.
    
    Returns:
        Список предупреждений
    """
    warnings = []
    
    # Проверка стен
    if len(walls) == 0:
        warnings.append("Стены не обнаружены - возможно неверная бинаризация")
    elif len(walls) < 4:
        warnings.append(f"Обнаружено мало стен ({len(walls)}) - проверьте параметры")
    
    # Проверка комнат
    if len(rooms) == 0:
        warnings.append("Комнаты не обнаружены")
    elif len(rooms) == 1 and len(walls) > 4:
        warnings.append("Обнаружена только 1 комната при наличии нескольких стен")
    
    # Соотношение дверей к комнатам
    if len(rooms) > 0 and len(doors) == 0:
        warnings.append("Двери не обнаружены (обычно есть хотя бы одна на комнату)")
    
    return warnings


def load_image_safe(path: str) -> Tuple[np.ndarray, dict]:
    """
    Безопасная загрузка изображения с валидацией.
    
    Args:
        path: Путь к файлу
    
    Returns:
        Кортеж (изображение, метаданные)
    
    Raises:
        ImageLoadError, ImageValidationError
    """
    # Валидация пути
    path_obj = ImageValidator.validate_path(path)
    
    # Загрузка
    image = cv2.imread(str(path_obj))
    
    if image is None:
        # Попробуем с другими флагами
        image = cv2.imread(str(path_obj), cv2.IMREAD_UNCHANGED)
    
    if image is None:
        raise ImageLoadError(path, "OpenCV не смог прочитать файл")
    
    # Валидация изображения
    ImageValidator.validate_image(image, path)
    
    # Метаданные
    metadata = {
        "path": str(path_obj.absolute()),
        "filename": path_obj.name,
        "size_bytes": path_obj.stat().st_size,
        "dimensions": (image.shape[1], image.shape[0]),
        "channels": image.shape[2] if len(image.shape) > 2 else 1,
        "dtype": str(image.dtype)
    }
    
    return image, metadata
