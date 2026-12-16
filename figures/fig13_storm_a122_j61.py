"""Figure 13: swell and wave height at A122 and J61.

During the storm of 15-20 February 2022.
"""

from denkf_paper2.plotting.storm_panels import storm_figure

storm_figure(["A122", "J61"], second_window=False, filename="fig13_storm_a122_j61.pdf")
