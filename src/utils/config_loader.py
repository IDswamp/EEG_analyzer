"""
Загрузчик конфигурационных файлов
"""

import yaml
import os
from pathlib import Path


class ConfigLoader:
    """Класс для загрузки конфигурационных файлов"""
    
    @staticmethod
    def load_config(config_path="config/config.yaml"):
        """
        Загрузка конфигурации из YAML файла
        
        Parameters:
        -----------
        config_path : str
            Путь к конфигурационному файлу
            
        Returns:
        --------
        dict
            Словарь с параметрами конфигурации
        """
        # Если путь относительный, ищем относительно корня проекта
        if not os.path.isabs(config_path):
            project_root = Path(__file__).parent.parent.parent
            config_path = project_root / config_path
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        return config
    
    @staticmethod
    def get_config_value(config, *keys, default=None):
        """
        Получение значения из вложенного словаря конфигурации
        
        Parameters:
        -----------
        config : dict
            Словарь конфигурации
        *keys : str
            Ключи для доступа к значению
        default : any
            Значение по умолчанию
            
        Returns:
        --------
        any
            Значение из конфигурации или default
        """
        value = config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        return value

