"""
Модуль спектрального анализа
"""

from .fourier_analysis import FourierAnalyzer
from .ssa_analysis import SSAAnalyzer
from .wavelet_analysis import WaveletAnalyzer
from .frequency_estimator import FrequencyEstimator

__all__ = ['FourierAnalyzer', 'SSAAnalyzer', 'WaveletAnalyzer', 'FrequencyEstimator']

