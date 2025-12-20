"""
Модуль группировки компонентов
"""

import numpy as np


class ComponentGrouper:
    """Класс для группировки компонентов с близкими частотами"""
    
    def __init__(self, epsilon=0.5):
        """
        Инициализация группировщика
        
        Parameters:
        -----------
        epsilon : float
            Порог группировки (Гц) - максимальная разница частот
        """
        self.epsilon = epsilon
    
    def group_components(self, components, frequencies):
        """
        Группировка компонентов с близкими частотами
        
        Parameters:
        -----------
        components : list
            Список элементарных компонентов
        frequencies : np.ndarray
            Массив частот компонентов
            
        Returns:
        --------
        dict
            Словарь сгруппированных компонентов {group_id: [indices]}
        """
        n = len(components)
        groups = {}
        assigned = np.zeros(n, dtype=bool)
        
        group_id = 0
        for i in range(n):
            if assigned[i] or frequencies[i] is None:
                continue
            
            # Создание новой группы
            groups[group_id] = [i]
            assigned[i] = True
            
            # Поиск компонентов с близкими частотами
            for j in range(i + 1, n):
                if not assigned[j] and frequencies[j] is not None:
                    if abs(frequencies[i] - frequencies[j]) <= self.epsilon:
                        groups[group_id].append(j)
                        assigned[j] = True
            
            group_id += 1
        
        return groups
    
    def sum_grouped_components(self, components, group_indices):
        """
        Суммирование сгруппированных компонентов
        
        Parameters:
        -----------
        components : list
            Список всех компонентов
        group_indices : list
            Индексы компонентов в группе
            
        Returns:
        --------
        np.ndarray
            Суммарный сигнал группы
        """
        if len(group_indices) == 0:
            return None
        
        # Находим минимальную длину
        min_length = min(len(components[i]) for i in group_indices)
        
        # Суммируем компоненты
        summed = np.zeros(min_length)
        for idx in group_indices:
            summed += components[idx][:min_length]
        
        return summed
    
    def get_group_frequency(self, frequencies, group_indices):
        """
        Получение средней частоты группы
        
        Parameters:
        -----------
        frequencies : np.ndarray
            Массив частот
        group_indices : list
            Индексы компонентов в группе
            
        Returns:
        --------
        float
            Средняя частота группы
        """
        group_freqs = [frequencies[i] for i in group_indices 
                      if frequencies[i] is not None]
        
        if len(group_freqs) > 0:
            return np.mean(group_freqs)
        return None

