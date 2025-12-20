"""
Модуль визуализации SSA компонентов
"""

import numpy as np
import matplotlib.pyplot as plt


class SSAComponentVisualizer:
    """Класс для визуализации SSA компонентов"""
    
    def __init__(self, sampling_rate=100):
        """
        Инициализация визуализатора
        
        Parameters:
        -----------
        sampling_rate : float
            Частота дискретизации (Гц)
        """
        self.sampling_rate = sampling_rate
    
    def plot_singular_values(self, singular_values, condition='', save_path=None):
        """
        Построение графика сингулярных значений
        Соответствует Рисунку 3 из статьи
        
        Parameters:
        -----------
        singular_values : np.ndarray
            Массив сингулярных значений
        condition : str
            Состояние
        save_path : str, optional
            Путь для сохранения
        """
        plt.figure(figsize=(10, 6))
        plt.plot(singular_values[:50], 'o-', markersize=4, linewidth=2)
        plt.xlabel('Номер компонента', fontsize=12)
        plt.ylabel('Сингулярное значение', fontsize=12)
        plt.title(f'Сингулярные значения: {condition} глаза', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
    
    def plot_elementary_components(self, components, component_indices, 
                                  condition='', save_path=None):
        """
        Построение графиков элементарных компонентов
        Соответствует Рисункам 4-5 из статьи
        
        Parameters:
        -----------
        components : list
            Список элементарных компонентов
        component_indices : list
            Индексы компонентов для отображения
        condition : str
            Состояние
        save_path : str, optional
            Путь для сохранения
        """
        n_components = len(component_indices)
        n_cols = 5
        n_rows = (n_components + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
        fig.suptitle(f'Элементарные компоненты SSA: {condition} глаза', 
                    fontsize=14)
        
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        time = np.arange(len(components[0])) / self.sampling_rate
        
        for idx, comp_idx in enumerate(component_indices):
            row = idx // n_cols
            col = idx % n_cols
            
            if comp_idx < len(components):
                axes[row, col].plot(time, components[comp_idx], linewidth=1)
                axes[row, col].set_title(f'Компонент {comp_idx+1}', fontsize=10)
                axes[row, col].set_xlabel('Время (с)', fontsize=8)
                axes[row, col].grid(True, alpha=0.3)
        
        # Скрываем лишние подграфики
        for idx in range(n_components, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
    
    def plot_frequency_estimates_boxplot(self, component_frequencies, 
                                        condition='', save_path=None):
        """
        Построение box plot оценок частот
        Соответствует Рисункам 6-7 из статьи
        
        Parameters:
        -----------
        component_frequencies : np.ndarray
            Массив оценок частот компонентов
        condition : str
            Состояние
        save_path : str, optional
            Путь для сохранения
        """
        # Фильтруем None значения
        valid_freqs = [f for f in component_frequencies[:20] if f is not None]
        
        if len(valid_freqs) == 0:
            print("Нет валидных частот для отображения")
            return
        
        plt.figure(figsize=(12, 6))
        plt.boxplot(valid_freqs, vert=True)
        plt.xlabel('Компонент', fontsize=12)
        plt.ylabel('Частота (Гц)', fontsize=12)
        plt.title(f'Оценки частот элементарных компонентов: {condition} глаза', 
                 fontsize=14)
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
    
    def plot_component_comparison(self, open_components, closed_components,
                                 open_freqs, closed_freqs, save_path=None):
        """
        Сравнение компонентов для открытых и закрытых глаз
        
        Parameters:
        -----------
        open_components : list
            Компоненты при открытых глазах
        closed_components : list
            Компоненты при закрытых глазах
        open_freqs : np.ndarray
            Частоты при открытых глазах
        closed_freqs : np.ndarray
            Частоты при закрытых глазах
        save_path : str, optional
            Путь для сохранения
        """
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # График частот
        n_components = min(len(open_freqs), len(closed_freqs), 20)
        component_numbers = np.arange(1, n_components + 1)
        
        axes[0].plot(component_numbers, open_freqs[:n_components], 
                    'o-', label='Открытые глаза', markersize=6)
        axes[0].plot(component_numbers, closed_freqs[:n_components], 
                    's-', label='Закрытые глаза', markersize=6)
        axes[0].set_xlabel('Номер компонента', fontsize=12)
        axes[0].set_ylabel('Частота (Гц)', fontsize=12)
        axes[0].set_title('Сравнение частот компонентов', fontsize=14)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # График разности частот
        freq_diff = []
        for i in range(n_components):
            if (open_freqs[i] is not None and closed_freqs[i] is not None):
                freq_diff.append(abs(open_freqs[i] - closed_freqs[i]))
            else:
                freq_diff.append(None)
        
        axes[1].bar(component_numbers, freq_diff, alpha=0.7, color='coral')
        axes[1].set_xlabel('Номер компонента', fontsize=12)
        axes[1].set_ylabel('Разность частот (Гц)', fontsize=12)
        axes[1].set_title('Разность частот между состояниями', fontsize=14)
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

