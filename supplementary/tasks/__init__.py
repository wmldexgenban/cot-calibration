"""Synthetic tasks for the reproduction package."""
from .tokenizer import WhitespaceTokenizer
from .sequence import build_sequence_layout, SequenceLayout
from .modular_deep import ModularDeepTask, TaskExample, make_dataset

__all__ = ["WhitespaceTokenizer", "build_sequence_layout", "SequenceLayout",
           "ModularDeepTask", "TaskExample", "make_dataset"]
