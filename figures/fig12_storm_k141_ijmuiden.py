"""Figure 12: swell and wave height at K141 and IJmuiden Munitiestort.

During the storm of 15-20 February 2022.
"""

from denkf_paper2.plotting.storm_panels import storm_figure

storm_figure(
    ["K141", "IJmuidenMunitiestort"],
    second_window=True,
    filename="fig12_storm_k141_ijmuiden.pdf",
    without_dcsm=("IJmuidenMunitiestort",),
)
