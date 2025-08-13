"""
Helper functions for deep learning projects
"""

import torch
import matplotlib.pyplot as plt
import numpy as np

from torch import nn

import os
import zipfile

from pathlib import Path

import requests


def walk_through_dir(dir_path):
    """
    Walks through dir_path returning its contents

    Args:
    dir_path (str): target directory

    Returns:
    A print out of:
        # subdirectories in dir_path
        # files in each subdirectory
        name of each subdirectory
    """
    for dirpath, dirnames, filenames in os.walk(dir_path):
        print(
            f"There are {len(dirnames)} directories and {len(filenames)} files in '{dirpath}'."
        )


def accuracy_fn(y_true, y_pred):
    """
    Calculates accuracy between truth labels and predictions

    Args:
        y_true (torch.Tensor): Truth labels for prediction
        y_pred (torch.Tensor): Predictions to be compared to predictions

    Returns:
        [torch.float]: Accuracy value between y_true and y_pred, e.g. 63.27
    """
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc
