# Black hole image examples

Eight simulations from the 94-image random holdout, selected to cover low, middle, and high values of spin and inclination. Each row shows the same simulation in four views. [Dataset](../../data/dataset.zip) · [Benchmark guide](../../README_models.md)

- **Clean** shows the original simulation on the archive's 64 × 64 grid.
- **Gaussian blur + noise** uses the archived 20 µas Gaussian beam and 3% noise recipe.
- **EHT-style** shows the archived reconstruction from simulated EHT observations.
- **U-Net recovery** shows the saved restoration of that EHT-style image from the held-out benchmark.

Within each row all four images use the same magma color scale, from zero to the brightest pixel across the four views. Negative values display at the zero color. Each PNG enlarges the original 64 × 64 pixels to 512 × 512 with nearest-neighbor sampling and lower-origin orientation.

| Simulation ID | Spin | Inclination | Clean | Gaussian blur + noise | EHT-style | U-Net recovery |
| ---: | ---: | ---: | --- | --- | --- | --- |
| 23 | 0.215 | 18.3° | <img src="sim-023/clean.png" alt="Simulation 23 clean" width="128"> | <img src="sim-023/gaussian.png" alt="Simulation 23 gaussian" width="128"> | <img src="sim-023/eht.png" alt="Simulation 23 eht" width="128"> | <img src="sim-023/recovered.png" alt="Simulation 23 recovered" width="128"> |
| 97 | 0.510 | 24.7° | <img src="sim-097/clean.png" alt="Simulation 97 clean" width="128"> | <img src="sim-097/gaussian.png" alt="Simulation 97 gaussian" width="128"> | <img src="sim-097/eht.png" alt="Simulation 97 eht" width="128"> | <img src="sim-097/recovered.png" alt="Simulation 97 recovered" width="128"> |
| 447 | 0.890 | 24.7° | <img src="sim-447/clean.png" alt="Simulation 447 clean" width="128"> | <img src="sim-447/gaussian.png" alt="Simulation 447 gaussian" width="128"> | <img src="sim-447/eht.png" alt="Simulation 447 eht" width="128"> | <img src="sim-447/recovered.png" alt="Simulation 447 recovered" width="128"> |
| 39 | 0.370 | 54.4° | <img src="sim-039/clean.png" alt="Simulation 39 clean" width="128"> | <img src="sim-039/gaussian.png" alt="Simulation 39 gaussian" width="128"> | <img src="sim-039/eht.png" alt="Simulation 39 eht" width="128"> | <img src="sim-039/recovered.png" alt="Simulation 39 recovered" width="128"> |
| 165 | 0.634 | 51.5° | <img src="sim-165/clean.png" alt="Simulation 165 clean" width="128"> | <img src="sim-165/gaussian.png" alt="Simulation 165 gaussian" width="128"> | <img src="sim-165/eht.png" alt="Simulation 165 eht" width="128"> | <img src="sim-165/recovered.png" alt="Simulation 165 recovered" width="128"> |
| 489 | 0.923 | 54.4° | <img src="sim-489/clean.png" alt="Simulation 489 clean" width="128"> | <img src="sim-489/gaussian.png" alt="Simulation 489 gaussian" width="128"> | <img src="sim-489/eht.png" alt="Simulation 489 eht" width="128"> | <img src="sim-489/recovered.png" alt="Simulation 489 recovered" width="128"> |
| 4 | 0.215 | 80.0° | <img src="sim-004/clean.png" alt="Simulation 4 clean" width="128"> | <img src="sim-004/gaussian.png" alt="Simulation 4 gaussian" width="128"> | <img src="sim-004/eht.png" alt="Simulation 4 eht" width="128"> | <img src="sim-004/recovered.png" alt="Simulation 4 recovered" width="128"> |
| 379 | 0.854 | 80.0° | <img src="sim-379/clean.png" alt="Simulation 379 clean" width="128"> | <img src="sim-379/gaussian.png" alt="Simulation 379 gaussian" width="128"> | <img src="sim-379/eht.png" alt="Simulation 379 eht" width="128"> | <img src="sim-379/recovered.png" alt="Simulation 379 recovered" width="128"> |
