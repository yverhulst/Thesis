"""
Functionality for plotting
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_residual_over_time(residual_times,
                            residuals,
                            color='blue',
                            ax=None):
    """
    Plot residual values over time

    :param residual_times:
    :param residuals:
    :return:
    """
    if ax is None:
        fig, ax = plt.subplots()

    ax.scatter(
        residual_times,
        residuals,
        marker='+',
        color=color,
        s=60
    )
    return ax

def plot_residual_histogram(residuals,
                            uncertainties = None,
                            color='blue',
                            ax=None):
    """
    Plot a histogram of the residuals

    :param residuals:
    :param uncertainties: If given, normalize by these values
    :param color:
    :param ax:
    :return:
    """
    # Normalize the residuals if necessary
    if uncertainties is not None:
        residuals = residuals / uncertainties

    ax.hist(
        residuals,
        bins=100,
        color=color,
        density=True,
    )
    return ax

