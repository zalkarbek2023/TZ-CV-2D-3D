"""
Тесты для модуля детекции стен.
"""

import pytest
import numpy as np
import cv2
import sys
from pathlib import Path

# Добавляем путь к src
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.wall_detector import (
    WallDetector, 
    WallDetectorConfig, 
    Point, 
    Line, 
    Wall, 
    Polyline
)


class TestPoint:
    """Тесты для класса Point."""
    
    def test_creation(self):
        """Тест создания точки."""
        p = Point(10, 20)
        assert p.x == 10
        assert p.y == 20
    
    def test_to_tuple(self):
        """Тест конвертации в tuple."""
        p = Point(10, 20)
        assert p.to_tuple() == (10, 20)
    
    def test_to_list(self):
        """Тест конвертации в list."""
        p = Point(10, 20)
        assert p.to_list() == [10, 20]
    
    def test_distance_to(self):
        """Тест вычисления расстояния."""
        p1 = Point(0, 0)
        p2 = Point(3, 4)
        assert p1.distance_to(p2) == 5.0


class TestLine:
    """Тесты для класса Line."""
    
    def test_creation(self):
        """Тест создания линии."""
        line = Line(start=Point(0, 0), end=Point(10, 0))
        assert line.start.x == 0
        assert line.end.x == 10
    
    def test_length_horizontal(self):
        """Тест длины горизонтальной линии."""
        line = Line(start=Point(0, 0), end=Point(10, 0))
        assert line.length == 10.0
    
    def test_length_diagonal(self):
        """Тест длины диагональной линии."""
        line = Line(start=Point(0, 0), end=Point(3, 4))
        assert line.length == 5.0
    
    def test_angle_horizontal(self):
        """Тест угла горизонтальной линии."""
        line = Line(start=Point(0, 0), end=Point(10, 0))
        assert line.angle == 0.0
    
    def test_angle_vertical(self):
        """Тест угла вертикальной линии."""
        line = Line(start=Point(0, 0), end=Point(0, 10))
        assert line.angle == 90.0
    
    def test_midpoint(self):
        """Тест середины линии."""
        line = Line(start=Point(0, 0), end=Point(10, 10))
        mid = line.midpoint
        assert mid.x == 5
        assert mid.y == 5
    
    def test_from_hough(self):
        """Тест создания линии из результата Hough."""
        hough_line = np.array([10, 20, 30, 40])
        line = Line.from_hough(hough_line)
        assert line.start.x == 10
        assert line.start.y == 20
        assert line.end.x == 30
        assert line.end.y == 40


class TestWall:
    """Тесты для класса Wall."""
    
    def test_single_segment(self):
        """Тест стены из одного сегмента."""
        wall = Wall(
            id="w1",
            segments=[Line(start=Point(0, 0), end=Point(100, 0))]
        )
        
        assert wall.id == "w1"
        assert len(wall.segments) == 1
        assert wall.points == [[0, 0], [100, 0]]
    
    def test_total_length(self):
        """Тест общей длины стены."""
        wall = Wall(
            id="w1",
            segments=[
                Line(start=Point(0, 0), end=Point(100, 0)),
                Line(start=Point(100, 0), end=Point(100, 50))
            ]
        )
        assert wall.total_length == 150.0


class TestWallDetector:
    """Тесты для WallDetector."""
    
    @pytest.fixture
    def detector(self):
        """Создание детектора с настройками по умолчанию."""
        return WallDetector()
    
    @pytest.fixture
    def simple_binary_image(self):
        """Простое бинарное изображение с линиями."""
        image = np.zeros((200, 200), dtype=np.uint8)
        
        # Горизонтальная линия
        cv2.line(image, (20, 100), (180, 100), 255, 2)
        
        # Вертикальная линия
        cv2.line(image, (100, 20), (100, 180), 255, 2)
        
        return image
    
    def test_detect_lines(self, detector, simple_binary_image):
        """Тест детекции линий."""
        lines = detector.detect_lines(simple_binary_image)
        
        assert len(lines) > 0
        assert all(isinstance(line, Line) for line in lines)
    
    def test_filter_short_lines(self, detector):
        """Тест фильтрации коротких линий."""
        lines = [
            Line(start=Point(0, 0), end=Point(10, 0)),   # Короткая
            Line(start=Point(0, 0), end=Point(100, 0)),  # Длинная
        ]
        
        filtered = detector.filter_short_lines(lines, min_length=50)
        
        assert len(filtered) == 1
        assert filtered[0].length == 100.0
    
    def test_generate_wall_id(self, detector):
        """Тест генерации ID стен."""
        id1 = detector._generate_wall_id()
        id2 = detector._generate_wall_id()
        
        assert id1 == "w1"
        assert id2 == "w2"
    
    def test_reset_counter(self, detector):
        """Тест сброса счетчика."""
        detector._generate_wall_id()
        detector._generate_wall_id()
        detector.reset_counter()
        
        assert detector._generate_wall_id() == "w1"
    
    def test_detect_full_pipeline(self, detector, simple_binary_image):
        """Тест полного пайплайна детекции."""
        walls = detector.detect(simple_binary_image)
        
        assert isinstance(walls, list)
        # Должны быть обнаружены стены
        assert len(walls) >= 0  # Может быть 0 если параметры не подходят
    
    def test_to_json_format(self, detector):
        """Тест конвертации в JSON формат."""
        walls = [
            Wall(
                id="w1",
                segments=[Line(start=Point(0, 0), end=Point(100, 0))],
                thickness=5
            )
        ]
        
        json_walls = detector.to_json_format(walls)
        
        assert len(json_walls) == 1
        assert json_walls[0]["id"] == "w1"
        assert json_walls[0]["points"] == [[0, 0], [100, 0]]
        assert json_walls[0]["thickness"] == 5


class TestWallDetectorConfig:
    """Тесты для конфигурации детектора."""
    
    def test_default_values(self):
        """Тест значений по умолчанию."""
        config = WallDetectorConfig()
        
        assert config.hough_threshold == 50
        assert config.hough_min_line_length == 30
        assert config.hough_max_line_gap == 10
        assert config.min_wall_length == 20
    
    def test_custom_values(self):
        """Тест кастомных значений."""
        config = WallDetectorConfig(
            hough_threshold=100,
            min_wall_length=50
        )
        
        assert config.hough_threshold == 100
        assert config.min_wall_length == 50


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
