"""
Интеграционные тесты для Floor Plan Parser.

Проверяет полный пайплайн обработки.
"""

import pytest
import numpy as np
import cv2
import json
from pathlib import Path
import sys

# Добавляем путь к модулям
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import FloorPlanPipeline, PipelineConfig, ProcessingResult
from src.room_classifier import RoomClassifier, RoomType
from src.metrics import MetricsCalculator, DetectionMetrics
from src.validators import ImageValidator, ConfigValidator, ImageLoadError
from src.exporters import SVGExporter, GeoJSONExporter


class TestPipeline:
    """Тесты для FloorPlanPipeline."""
    
    @pytest.fixture
    def sample_image(self, tmp_path):
        """Создает тестовое изображение плана."""
        # Белый фон
        image = np.ones((600, 800, 3), dtype=np.uint8) * 255
        
        # Внешние стены
        cv2.rectangle(image, (50, 50), (750, 550), (0, 0, 0), 3)
        
        # Внутренняя стена
        cv2.line(image, (400, 50), (400, 400), (0, 0, 0), 3)
        
        # Горизонтальная стена
        cv2.line(image, (50, 300), (350, 300), (0, 0, 0), 3)
        
        # Сохраняем
        image_path = tmp_path / "test_plan.png"
        cv2.imwrite(str(image_path), image)
        
        return str(image_path)
    
    def test_pipeline_initialization(self):
        """Тест инициализации пайплайна."""
        pipeline = FloorPlanPipeline()
        
        assert pipeline.config is not None
        assert pipeline.preprocessor is not None
        assert pipeline.wall_detector is not None
        assert pipeline.room_segmenter is not None
    
    def test_pipeline_process_single(self, sample_image):
        """Тест обработки одного изображения."""
        pipeline = FloorPlanPipeline()
        result = pipeline.process_single(sample_image)
        
        assert isinstance(result, ProcessingResult)
        assert result.source == "test_plan.png"
        assert len(result.walls) > 0
        assert result.processing_time > 0
    
    def test_pipeline_with_custom_config(self, sample_image):
        """Тест с пользовательской конфигурацией."""
        config = PipelineConfig(
            detect_walls=True,
            detect_doors=False,
            detect_windows=False,
            detect_rooms=True
        )
        
        pipeline = FloorPlanPipeline(config)
        result = pipeline.process_single(sample_image)
        
        assert len(result.doors) == 0
        assert len(result.windows) == 0
    
    def test_result_to_dict(self, sample_image):
        """Тест преобразования результата в словарь."""
        pipeline = FloorPlanPipeline()
        result = pipeline.process_single(sample_image)
        
        data = result.to_dict()
        
        assert "meta" in data
        assert "walls" in data
        assert "doors" in data
        assert "windows" in data
        assert "rooms" in data
        
        assert data["meta"]["source"] == "test_plan.png"


class TestRoomClassifier:
    """Тесты для классификатора комнат."""
    
    def test_classifier_initialization(self):
        """Тест инициализации классификатора."""
        classifier = RoomClassifier()
        assert classifier.thresholds is not None
    
    def test_classify_rooms(self):
        """Тест классификации комнат."""
        classifier = RoomClassifier()
        
        rooms = [
            {
                "id": "room1",
                "polygon": [[100, 100], [500, 100], [500, 400], [100, 400]],
                "area": 120000,
                "centroid": [300, 250]
            },
            {
                "id": "room2",
                "polygon": [[100, 100], [200, 100], [200, 200], [100, 200]],
                "area": 10000,
                "centroid": [150, 150]
            }
        ]
        
        result = classifier.classify(rooms, [], [], (1000, 1000))
        
        assert len(result) == 2
        assert "room_type" in result[0]
        assert "classification_confidence" in result[0]
        assert "geometry" in result[0]
    
    def test_room_type_enum(self):
        """Тест типов комнат."""
        assert RoomType.LIVING_ROOM.value == "living_room"
        assert RoomType.BEDROOM.value == "bedroom"
        assert RoomType.BATHROOM.value == "bathroom"


class TestMetrics:
    """Тесты для метрик качества."""
    
    def test_metrics_calculator(self):
        """Тест калькулятора метрик."""
        calculator = MetricsCalculator()
        
        # Создаем тестовое бинарное изображение
        binary = np.ones((500, 500), dtype=np.uint8) * 255
        cv2.rectangle(binary, (100, 100), (400, 400), 0, 2)
        
        walls = [
            {"points": [[100, 100], [400, 100]], "length": 300},
            {"points": [[400, 100], [400, 400]], "length": 300},
        ]
        
        rooms = [
            {"polygon": [[100, 100], [400, 100], [400, 400], [100, 400]], "area": 90000}
        ]
        
        metrics = calculator.calculate(binary, walls, [], [], rooms)
        
        assert isinstance(metrics, DetectionMetrics)
        assert 0 <= metrics.quality_score <= 100
        assert metrics.quality_grade is not None
    
    def test_metrics_to_dict(self):
        """Тест преобразования метрик в словарь."""
        metrics = DetectionMetrics(
            wall_coverage_percent=50.0,
            room_coverage_percent=60.0,
            quality_score=75.0,
            quality_grade="B (Хорошо)"
        )
        
        data = metrics.to_dict()
        
        assert "coverage" in data
        assert "quality" in data
        assert data["quality"]["score"] == 75.0


class TestValidators:
    """Тесты для валидаторов."""
    
    def test_validate_nonexistent_file(self):
        """Тест валидации несуществующего файла."""
        with pytest.raises(ImageLoadError):
            ImageValidator.validate_path("/nonexistent/path/image.png")
    
    def test_validate_positive_int(self):
        """Тест валидации положительного целого."""
        result = ConfigValidator.validate_positive_int(10, "test_field")
        assert result == 10
        
        with pytest.raises(Exception):
            ConfigValidator.validate_positive_int(-5, "test_field")
    
    def test_validate_choice(self):
        """Тест валидации выбора из списка."""
        result = ConfigValidator.validate_choice("json", "format", ["json", "svg"])
        assert result == "json"
        
        with pytest.raises(Exception):
            ConfigValidator.validate_choice("xml", "format", ["json", "svg"])


class TestExporters:
    """Тесты для экспортеров."""
    
    @pytest.fixture
    def sample_data(self):
        """Тестовые данные для экспорта."""
        return {
            "meta": {
                "source": "test.png",
                "image_size": [800, 600],
                "processing_time_seconds": 0.5
            },
            "walls": [
                {"id": "w1", "points": [[100, 100], [400, 100]], "length": 300}
            ],
            "doors": [
                {"id": "d1", "center": [200, 100], "bbox": [180, 90, 40, 20]}
            ],
            "windows": [],
            "rooms": [
                {
                    "id": "r1",
                    "polygon": [[100, 100], [400, 100], [400, 300], [100, 300]],
                    "area": 60000,
                    "centroid": [250, 200],
                    "label": "Room 1"
                }
            ]
        }
    
    def test_svg_exporter(self, sample_data, tmp_path):
        """Тест SVG экспорта."""
        exporter = SVGExporter()
        output_path = tmp_path / "test_output.svg"
        
        exporter.export(sample_data, str(output_path))
        
        assert output_path.exists()
        content = output_path.read_text()
        assert "<svg" in content
        assert "</svg>" in content
    
    def test_geojson_exporter(self, sample_data, tmp_path):
        """Тест GeoJSON экспорта."""
        exporter = GeoJSONExporter()
        output_path = tmp_path / "test_output.geojson"
        
        exporter.export(sample_data, str(output_path))
        
        assert output_path.exists()
        
        with open(output_path) as f:
            geojson = json.load(f)
        
        assert geojson["type"] == "FeatureCollection"
        assert len(geojson["features"]) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
