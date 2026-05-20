"""
Functionality for plotting
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_residual_over_time(residual_times,
                            residuals,
                            label=None,
                            xlabel='Epoch (y)',
                            ylabel='Residual (mas)',
                            title='Observation residuals',
                            color='red',
                            ax=None,
                            marker='+',
                            marker_size = 60,
                            **kwargs):
    """
    Plot residual values over time

    Args:
        residual_times: X-value (times)
        residuals: Y-value (residuals)
        label (str): Label to associate with residual values
    """
    if ax is None:
        fig, ax = plt.subplots()

    ax.scatter(
        residual_times,
        residuals,
        marker=marker,
        color=color,
        s=marker_size,
        label=label,
        **kwargs
    )
    ax.grid(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.legend()

    return ax

def plot_residual_histogram(residuals,
                            label=None,
                            xlabel='Residual (mas)',
                            ylabel='Probability density (-)',
                            title=None,
                            color='blue',
                            ax=None,
                            bins=100):
    """
    Plot a histogram of the residuals

    :param residuals:
    :param uncertainties: If given, normalize by these values
    :param color:
    :param ax:
    :return:
    """
    ax.hist(
        residuals,
        label=label,
        bins=bins,
        color=color,
        density=True,
    )
    ax.grid(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return ax

