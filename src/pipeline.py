"""
Главный пайплайн обработки архитектурных планов.

Оркестратор, объединяющий все этапы:
- Предобработка изображений
- Детекция стен
- Детекция дверей/окон (опционально)
- Сегментация комнат (опционально)
- Классификация комнат
- Экспорт в JSON/SVG/GeoJSON
- Визуализация результатов
- Метрики качества
"""

import cv2
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
import logging
import time
import yaml

from .preprocessor import ImagePreprocessor, PreprocessConfig
from .wall_detector import WallDetector, WallDetectorConfig, Wall
from .feature_detector import FeatureDetector, FeatureDetectorConfig, Door, Window
from .room_segmenter import RoomSegmenter, RoomSegmenterConfig, Room
from .room_classifier import RoomClassifier
from .metrics import MetricsCalculator, DetectionMetrics
from .exporters import MultiFormatExporter, ExportConfig

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Полная конфигурация пайплайна."""
    
    # Включение/выключение модулей
    detect_walls: bool = True
    detect_doors: bool = True
    detect_windows: bool = True
    detect_rooms: bool = True
    classify_rooms: bool = True  # Новый параметр
    calculate_metrics: bool = True  # Новый параметр
    
    # Конфигурации модулей
    preprocessor: Optional[PreprocessConfig] = None
    wall_detector: Optional[WallDetectorConfig] = None
    feature_detector: Optional[FeatureDetectorConfig] = None
    room_segmenter: Optional[RoomSegmenterConfig] = None
    
    # Визуализация
    save_visualization: bool = True
    visualization_line_thickness: int = 2
    
    # Вывод
    output_format: str = "json"  # json или geojson
    pretty_print: bool = True
    
    @classmethod
    def from_yaml(cls, path: str) -> 'PipelineConfig':
        """Загрузка конфигурации из YAML файла."""
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        config = cls()
        
        # Обновляем поля из YAML
        for key, value in data.items():
            if hasattr(config, key):
                if key == 'preprocessor' and value:
                    config.preprocessor = PreprocessConfig(**value)
                elif key == 'wall_detector' and value:
                    config.wall_detector = WallDetectorConfig(**value)
                elif key == 'feature_detector' and value:
                    config.feature_detector = FeatureDetectorConfig(**value)
                elif key == 'room_segmenter' and value:
                    config.room_segmenter = RoomSegmenterConfig(**value)
                else:
                    setattr(config, key, value)
        
        return config
    
    def to_yaml(self, path: str):
        """Сохранение конфигурации в YAML файл."""
        data = {
            'detect_walls': self.detect_walls,
            'detect_doors': self.detect_doors,
            'detect_windows': self.detect_windows,
            'detect_rooms': self.detect_rooms,
            'classify_rooms': self.classify_rooms,
            'calculate_metrics': self.calculate_metrics,
            'save_visualization': self.save_visualization,
            'visualization_line_thickness': self.visualization_line_thickness,
            'output_format': self.output_format,
            'pretty_print': self.pretty_print,
        }
        
        if self.preprocessor:
            data['preprocessor'] = asdict(self.preprocessor)
        if self.wall_detector:
            data['wall_detector'] = asdict(self.wall_detector)
        if self.feature_detector:
            data['feature_detector'] = asdict(self.feature_detector)
        if self.room_segmenter:
            data['room_segmenter'] = asdict(self.room_segmenter)
        
        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)


@dataclass
class ProcessingResult:
    """Результат обработки одного изображения."""
    source: str
    image_size: Tuple[int, int]
    walls: List[Dict[str, Any]]
    doors: List[Dict[str, Any]]
    windows: List[Dict[str, Any]]
    rooms: List[Dict[str, Any]]
    processing_time: float
    metrics: Optional[Dict[str, Any]] = None  # Новое поле для метрик
    
    def to_dict(self) -> Dict[str, Any]:
        """Конвертация в словарь для JSON."""
        result = {
            "meta": {
                "source": self.source,
                "image_size": list(self.image_size),
                "processing_time_seconds": round(self.processing_time, 3)
            },
            "walls": self.walls,
            "doors": self.doors,
            "windows": self.windows,
            "rooms": self.rooms
        }
        
        if self.metrics:
            result["quality_metrics"] = self.metrics
        
        return result


class FloorPlanPipeline:
    """
    Главный пайплайн обработки архитектурных планов.
    
    Объединяет все этапы обработки:
    1. Предобработка (бинаризация, денойзинг, морфология)
    2. Детекция стен (Hough Transform)
    3. Детекция дверей и окон (опционально)
    4. Сегментация комнат (опционально)
    5. Экспорт результатов
    
    Example:
        >>> pipeline = FloorPlanPipeline()
        >>> result = pipeline.process_single("floor_plan.png")
        >>> pipeline.export_json(result, "output.json")
        
        >>> # Пакетная обработка
        >>> results = pipeline.process_batch(["plan1.png", "plan2.png"])
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Инициализация пайплайна.
        
        Args:
            config: Конфигурация пайплайна. Если None, используются значения по умолчанию.
        """
        self.config = config or PipelineConfig()
        
        # Инициализация модулей
        self.preprocessor = ImagePreprocessor(self.config.preprocessor)
        self.wall_detector = WallDetector(self.config.wall_detector)
        self.feature_detector = FeatureDetector(self.config.feature_detector)
        self.room_segmenter = RoomSegmenter(self.config.room_segmenter)
        self.room_classifier = RoomClassifier()
        self.metrics_calculator = MetricsCalculator()
        
        logger.info("FloorPlanPipeline инициализирован")
    
    def process_single(
        self, 
        image_path: str,
        apply_perspective_correction: bool = False
    ) -> ProcessingResult:
        """
        Обработка одного изображения.
        
        Args:
            image_path: Путь к изображению плана
            apply_perspective_correction: Применять ли коррекцию перспективы
        
        Returns:
            Результат обработки
        """
        start_time = time.time()
        
        image_path = Path(image_path)
        logger.info(f"Обработка изображения: {image_path}")
        
        # 1. Предобработка
        binary_image, original_image, metadata = self.preprocessor.preprocess_pipeline(
            str(image_path),
            apply_perspective_correction=apply_perspective_correction
        )
        
        image_size = metadata["processed_size"]
        
        # 2. Детекция стен
        walls: List[Wall] = []
        walls_json: List[Dict] = []
        
        if self.config.detect_walls:
            walls = self.wall_detector.detect(binary_image)
            walls_json = self.wall_detector.to_json_format(walls)
        
        # 3. Детекция дверей и окон
        doors_json: List[Dict] = []
        windows_json: List[Dict] = []
        
        if self.config.detect_doors or self.config.detect_windows:
            doors, windows = self.feature_detector.detect(binary_image, walls)
            
            if self.config.detect_doors:
                doors_json = [d.to_dict() for d in doors]
            if self.config.detect_windows:
                windows_json = [w.to_dict() for w in windows]
        
        # 4. Сегментация комнат
        rooms_json: List[Dict] = []
        
        if self.config.detect_rooms:
            rooms = self.room_segmenter.segment(binary_image)
            rooms_json = self.room_segmenter.to_json_format(rooms)
            
            # 5. Классификация комнат
            if self.config.classify_rooms and rooms_json:
                rooms_json = self.room_classifier.classify(
                    rooms_json,
                    doors=doors_json,
                    windows=windows_json,
                    image_size=(image_size[1], image_size[0])
                )
        
        # 6. Расчет метрик качества
        metrics_dict = None
        if self.config.calculate_metrics:
            metrics = self.metrics_calculator.calculate(
                binary_image, walls_json, doors_json, windows_json, rooms_json
            )
            metrics_dict = metrics.to_dict()
        
        processing_time = time.time() - start_time
        
        result = ProcessingResult(
            source=image_path.name,
            image_size=(image_size[1], image_size[0]),  # width, height
            walls=walls_json,
            doors=doors_json,
            windows=windows_json,
            rooms=rooms_json,
            processing_time=processing_time,
            metrics=metrics_dict
        )
        
        logger.info(
            f"Обработка завершена за {processing_time:.2f}с. "
            f"Найдено: {len(walls_json)} стен, {len(doors_json)} дверей, "
            f"{len(windows_json)} окон, {len(rooms_json)} комнат"
        )
        
        return result
    
    def process_batch(
        self, 
        image_paths: List[str],
        continue_on_error: bool = True
    ) -> List[ProcessingResult]:
        """
        Пакетная обработка нескольких изображений.
        
        Args:
            image_paths: Список путей к изображениям
            continue_on_error: Продолжать ли обработку при ошибке
        
        Returns:
            Список результатов обработки
        """
        results = []
        total = len(image_paths)
        
        for i, path in enumerate(image_paths, 1):
            logger.info(f"Обработка {i}/{total}: {path}")
            
            try:
                result = self.process_single(path)
                results.append(result)
            except Exception as e:
                logger.error(f"Ошибка при обработке {path}: {e}")
                if not continue_on_error:
                    raise
        
        logger.info(f"Пакетная обработка завершена: {len(results)}/{total} успешно")
        return results
    
    def export_json(
        self, 
        result: Union[ProcessingResult, List[ProcessingResult]], 
        output_path: str
    ):
        """
        Экспорт результатов в JSON файл.
        
        Args:
            result: Результат или список результатов
            output_path: Путь для сохранения JSON
        """
        from .utils import ensure_int_coords
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if isinstance(result, list):
            data = [r.to_dict() for r in result]
        else:
            data = result.to_dict()
        
        # Преобразуем numpy типы в стандартные Python типы
        data = ensure_int_coords(data)
        
        indent = 2 if self.config.pretty_print else None
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=False)
        
        logger.info(f"Результаты сохранены в {output_path}")
    
    def visualize(
        self, 
        image_path: str, 
        result: ProcessingResult,
        output_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Визуализация результатов обработки.
        
        Отрисовывает на оригинальном изображении:
        - Стены (синим цветом)
        - Двери (зеленым цветом)
        - Окна (голубым цветом)
        - Комнаты (полупрозрачная заливка)
        
        Args:
            image_path: Путь к оригинальному изображению
            result: Результат обработки
            output_path: Путь для сохранения визуализации (опционально)
        
        Returns:
            Изображение с визуализацией
        """
        # Загружаем оригинальное изображение
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Не удалось загрузить изображение: {image_path}")
        
        # Ресайзим до размера обработки если нужно
        h, w = result.image_size[1], result.image_size[0]
        if image.shape[:2] != (h, w):
            image = cv2.resize(image, (w, h))
        
        thickness = self.config.visualization_line_thickness
        
        # Рисуем стены (синий)
        for wall in result.walls:
            points = wall.get("points", [])
            if len(points) >= 2:
                for i in range(len(points) - 1):
                    pt1 = tuple(points[i])
                    pt2 = tuple(points[i + 1])
                    cv2.line(image, pt1, pt2, (255, 0, 0), thickness)
        
        # Рисуем двери (зеленый)
        for door in result.doors:
            bbox = door.get("bbox", [])
            if len(bbox) == 4:
                x, y, w_box, h_box = bbox
                cv2.rectangle(image, (x, y), (x + w_box, y + h_box), (0, 255, 0), thickness)
                
                # Подпись
                center = door.get("center", [x + w_box // 2, y])
                cv2.putText(
                    image, "Door", 
                    (center[0] - 15, center[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1
                )
        
        # Рисуем окна (голубой)
        for window in result.windows:
            bbox = window.get("bbox", [])
            if len(bbox) == 4:
                x, y, w_box, h_box = bbox
                cv2.rectangle(image, (x, y), (x + w_box, y + h_box), (255, 255, 0), thickness)
                
                center = window.get("center", [x + w_box // 2, y])
                cv2.putText(
                    image, "Win", 
                    (center[0] - 10, center[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1
                )
        
        # Рисуем комнаты (полупрозрачная заливка)
        overlay = image.copy()
        colors = [
            (255, 200, 200),  # Светло-синий
            (200, 255, 200),  # Светло-зеленый
            (200, 200, 255),  # Светло-красный
            (255, 255, 200),  # Светло-голубой
            (255, 200, 255),  # Светло-пурпурный
            (200, 255, 255),  # Светло-желтый
        ]
        
        for i, room in enumerate(result.rooms):
            polygon = room.get("polygon", [])
            if len(polygon) >= 3:
                pts = np.array(polygon, dtype=np.int32)
                color = colors[i % len(colors)]
                cv2.fillPoly(overlay, [pts], color)
                
                # Подпись комнаты
                centroid = room.get("centroid", polygon[0])
                label = room.get("label") or room.get("id", f"R{i+1}")
                cv2.putText(
                    image, label,
                    (centroid[0] - 20, centroid[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
                )
        
        # Смешиваем overlay с оригиналом
        alpha = 0.3
        image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
        
        # Сохраняем если указан путь
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), image)
            logger.info(f"Визуализация сохранена в {output_path}")
        
        return image
    
    def process_and_save(
        self,
        image_path: str,
        output_dir: str,
        save_visualization: Optional[bool] = None
    ) -> ProcessingResult:
        """
        Обработка изображения с автоматическим сохранением результатов.
        
        Args:
            image_path: Путь к изображению
            output_dir: Директория для результатов
            save_visualization: Сохранять ли визуализацию
        
        Returns:
            Результат обработки
        """
        image_path = Path(image_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Обработка
        result = self.process_single(str(image_path))
        
        # Сохранение JSON
        json_path = output_dir / f"{image_path.stem}.json"
        self.export_json(result, str(json_path))
        
        # Сохранение визуализации
        save_viz = save_visualization if save_visualization is not None else self.config.save_visualization
        if save_viz:
            viz_path = output_dir / f"{image_path.stem}_visualization.png"
            self.visualize(str(image_path), result, str(viz_path))
        
        return result
