"""
Модуль предобработки данных ЭЭГ
"""

from .eeg_loader import EEGLoader
from .signal_cleaner import SignalPreprocessor

__all__ = ['EEGLoader', 'SignalPreprocessor']

