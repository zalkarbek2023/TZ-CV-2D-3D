"""
Floor Plan Parser - модуль для извлечения геометрии из архитектурных планов.

Основные компоненты:
- ImagePreprocessor: предобработка изображений
- WallDetector: детекция стен
- FeatureDetector: детекция дверей/окон (бонус)
- RoomSegmenter: выделение контуров комнат (бонус)
- RoomClassifier: классификация типов комнат
- FloorPlanPipeline: главный пайплайн обработки
- MetricsCalculator: метрики качества
- MultiFormatExporter: экспорт в различные форматы
"""

from .preprocessor import ImagePreprocessor
from .wall_detector import WallDetector, Line, Wall, Polyline
from .feature_detector import FeatureDetector
from .room_segmenter import RoomSegmenter
from .room_classifier import RoomClassifier, RoomType
from .pipeline import FloorPlanPipeline
from .metrics import MetricsCalculator, DetectionMetrics
from .exporters import MultiFormatExporter, SVGExporter, GeoJSONExporter
from .logger import setup_logging, get_logger

__version__ = "1.1.0"
__author__ = "Floor Plan Parser Team"

__all__ = [
    "ImagePreprocessor",
    "WallDetector",
    "FeatureDetector",
    "RoomSegmenter",
    "RoomClassifier",
    "RoomType",
    "FloorPlanPipeline",
    "MetricsCalculator",
    "DetectionMetrics",
    "MultiFormatExporter",
    "SVGExporter",
    "GeoJSONExporter",
    "Line",
    "Wall",
    "Polyline",
    "setup_logging",
    "get_logger",
]
