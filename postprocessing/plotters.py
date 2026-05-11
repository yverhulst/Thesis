"""
Functionality for plotting
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_residual_over_time(residual_times,
                            residuals,
                            label=None,
                            xlabel=None,
                            ylabel=None,
                            title=None,
                            color='red',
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
        s=60,
        label=label
    )
    ax.grid(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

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

