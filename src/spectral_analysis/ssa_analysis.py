"""
Реализация сингулярного спектрального анализа (SSA)
по методике из статьи:
"Electroencephalogram Processing Method for More Accurate Determination 
of Cognitive Process Indicators"
"""

import numpy as np
from scipy.interpolate import interp1d
from ..utils.math_utils import MathUtils


class SSAAnalyzer:
    """
    Класс для выполнения SSA анализа согласно методологии статьи
    """
    
    def __init__(self, window_size=100, sampling_rate=100):
        """
        Инициализация SSA анализатора
        
        Parameters:
        -----------
        window_size : int
            Размер окна L для построения траекторной матрицы
        sampling_rate : float
            Частота дискретизации (Гц)
        """
        self.window_size = window_size
        self.sampling_rate = sampling_rate
        self.singular_values = None
        self.U = None
        self.Vt = None
        self.trajectory_matrix = None
    
    def embed_signal(self, signal):
        """
        Шаг 1: Построение траекторной матрицы (Embedding)
        
        Parameters:
        -----------
        signal : np.ndarray
            Входной сигнал
            
        Returns:
        --------
        np.ndarray
            Траекторная матрица X размером (L, K), где K = N - L + 1
        """
        n = len(signal)
        k = n - self.window_size + 1
        
        # Создание траекторной матрицы
        X = np.zeros((self.window_size, k))
        for i in range(k):
            X[:, i] = signal[i:i+self.window_size]
        
        self.trajectory_matrix = X
        return X
    
    def svd_decomposition(self, trajectory_matrix):
        """
        Шаг 2: Сингулярное разложение (SVD)
        
        Parameters:
        -----------
        trajectory_matrix : np.ndarray
            Траекторная матрица
            
        Returns:
        --------
        tuple
            (U, Sigma, Vt) - результат SVD разложения
        """
        U, s, Vt = np.linalg.svd(trajectory_matrix, full_matrices=False)
        
        self.U = U
        self.singular_values = s
        self.Vt = Vt
        
        return U, s, Vt
    
    def extract_elementary_components(self, n_components=None):
        """
        Шаг 3: Выделение элементарных компонентов
        
        Parameters:
        -----------
        n_components : int, optional
            Количество компонентов для извлечения (по умолчанию все)
            
        Returns:
        --------
        list
            Список элементарных компонентов
        """
        if self.U is None or self.singular_values is None or self.Vt is None:
            raise ValueError("Сначала выполните SVD разложение")
        
        if n_components is None:
            n_components = len(self.singular_values)
        
        n_components = min(n_components, len(self.singular_values))
        
        components = []
        for i in range(n_components):
            # Элементарный компонент: X_i = sigma_i * U_i * V_i^T
            component_matrix = (self.singular_values[i] * 
                              np.outer(self.U[:, i], self.Vt[i, :]))
            components.append(component_matrix)
        
        return components
    
    def reconstruct_component(self, component_matrix):
        """
        Восстановление сигнала из элементарного компонента
        
        Parameters:
        -----------
        component_matrix : np.ndarray
            Матрица элементарного компонента
            
        Returns:
        --------
        np.ndarray
            Восстановленный сигнал
        """
        window_size, k = component_matrix.shape
        n = window_size + k - 1
        
        reconstructed = np.zeros(n)
        count = np.zeros(n)
        
        # Диагональное усреднение (Hankelization)
        for i in range(window_size):
            for j in range(k):
                idx = i + j
                if idx < n:
                    reconstructed[idx] += component_matrix[i, j]
                    count[idx] += 1
        
        # Нормализация
        reconstructed = np.where(count > 0, reconstructed / count, 0)
        
        return reconstructed
    
    def decompose(self, signal, n_components=100):
        """
        Полное SSA разложение сигнала
        
        Parameters:
        -----------
        signal : np.ndarray
            Входной сигнал
        n_components : int
            Количество компонентов для извлечения
            
        Returns:
        --------
        list
            Список восстановленных элементарных компонентов
        """
        # Шаг 1: Вложение
        trajectory_matrix = self.embed_signal(signal)
        
        # Шаг 2: SVD разложение
        self.svd_decomposition(trajectory_matrix)
        
        # Шаг 3: Извлечение компонентов
        component_matrices = self.extract_elementary_components(n_components)
        
        # Шаг 4: Восстановление сигналов из компонентов
        reconstructed_components = []
        for comp_matrix in component_matrices:
            reconstructed = self.reconstruct_component(comp_matrix)
            reconstructed_components.append(reconstructed)
        
        return reconstructed_components
    
    def estimate_component_frequency(self, component, method='zero_crossing', 
                                    use_median=True):
        """
        Оценка частоты компонента (метод из статьи)
        
        Parameters:
        -----------
        component : np.ndarray
            Элементарный компонент (восстановленный сигнал)
        method : str
            Метод оценки ('zero_crossing' или 'extrema')
        use_median : bool
            Использовать медиану для оценки
            
        Returns:
        --------
        float
            Оценка частоты в Гц
        """
        if method == 'zero_crossing':
            return MathUtils.estimate_frequency_from_zeros(
                component, self.sampling_rate, use_median=use_median
            )
        elif method == 'extrema':
            return MathUtils.estimate_frequency_from_extrema(
                component, self.sampling_rate, use_median=use_median
            )
        else:
            raise ValueError(f"Неизвестный метод: {method}")
    
    def estimate_frequencies(self, components, method='zero_crossing', 
                            use_median=True):
        """
        Оценка частот для всех компонентов
        
        Parameters:
        -----------
        components : list
            Список элементарных компонентов
        method : str
            Метод оценки частоты
        use_median : bool
            Использовать медиану
            
        Returns:
        --------
        np.ndarray
            Массив оценок частот
        """
        frequencies = []
        for component in components:
            freq = self.estimate_component_frequency(
                component, method=method, use_median=use_median
            )
            frequencies.append(freq)
        
        return np.array(frequencies)
    
    def group_components(self, components, frequencies, epsilon=0.5):
        """
        Группировка компонентов с близкими частотами (метод из статьи)
        
        Parameters:
        -----------
        components : list
            Список элементарных компонентов
        frequencies : np.ndarray
            Массив частот компонентов
        epsilon : float
            Порог группировки (Гц)
            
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
                    if abs(frequencies[i] - frequencies[j]) <= epsilon:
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

