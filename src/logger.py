"""
Настройка логирования для Floor Plan Parser.

Предоставляет единую конфигурацию логирования для всех модулей.
Поддерживает вывод в консоль и файл с ротацией.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from logging.handlers import RotatingFileHandler


# Форматы логов
CONSOLE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
FILE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s"
DATE_FORMAT = "%H:%M:%S"


class ColoredFormatter(logging.Formatter):
    """Форматтер с цветным выводом для консоли."""
    
    # ANSI цвета
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[41m',  # Red background
    }
    RESET = '\033[0m'
    
    def format(self, record: logging.LogRecord) -> str:
        """Форматирование записи с цветом."""
        # Проверяем, поддерживает ли терминал цвета
        if sys.stdout.isatty():
            color = self.COLORS.get(record.levelname, '')
            record.levelname = f"{color}{record.levelname}{self.RESET}"
        
        return super().format(record)


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    log_file_level: int = logging.DEBUG,
    max_bytes: int = 10 * 1024 * 1024,  # 10 MB
    backup_count: int = 3
) -> logging.Logger:
    """
    Настройка логирования для всего приложения.
    
    Args:
        level: Уровень логирования для консоли
        log_file: Путь к файлу лога (опционально)
        log_file_level: Уровень логирования для файла
        max_bytes: Максимальный размер файла лога
        backup_count: Количество резервных копий
    
    Returns:
        Корневой логгер
    """
    root_logger = logging.getLogger("floor_plan_parser")
    root_logger.setLevel(logging.DEBUG)  # Минимальный уровень
    
    # Удаляем существующие обработчики
    root_logger.handlers = []
    
    # Консольный обработчик
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(
        ColoredFormatter(CONSOLE_FORMAT, DATE_FORMAT)
    )
    root_logger.addHandler(console_handler)
    
    # Файловый обработчик (если указан)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding='utf-8'
        )
        file_handler.setLevel(log_file_level)
        file_handler.setFormatter(
            logging.Formatter(FILE_FORMAT, DATE_FORMAT)
        )
        root_logger.addHandler(file_handler)
    
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Получение логгера для модуля.
    
    Args:
        name: Имя модуля (обычно __name__)
    
    Returns:
        Логгер для модуля
    
    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Processing started")
    """
    return logging.getLogger(f"floor_plan_parser.{name}")


# Пример использования
if __name__ == "__main__":
    # Настройка
    setup_logging(
        level=logging.DEBUG,
        log_file="logs/floor_plan_parser.log"
    )
    
    # Тестовый вывод
    logger = get_logger("test")
    logger.debug("Debug message")
    logger.info("Info message")
    logger.warning("Warning message")
    logger.error("Error message")
    logger.critical("Critical message")
