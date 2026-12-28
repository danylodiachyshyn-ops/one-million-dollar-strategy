"""Step 23: step 21 with a 3 x 3 map.

    python tested/experiment_som_3x3.py
"""
import numpy as np
import pandas as pd
import experiment_som as es
import experiment_som_more as em
import experiment_som_averaged as ea

SIDE = 3
es.SIDE = em.SIDE = SIDE
es.GRID = np.array([(i, j) for i in range(SIDE) for j in range(SIDE)])
es.GRID_D2 = ((es.GRID[:, None] - es.GRID[None]) ** 2).sum(-1)
em.N = ea.N = SIDE * SIDE

# keep the 4 x 4 output files of step 21
write = pd.DataFrame.to_csv
pd.DataFrame.to_csv = lambda self, path, *a, **k: write(self, str(path).replace("som_averaged", "som_3x3"), *a, **k)

ea.main()
