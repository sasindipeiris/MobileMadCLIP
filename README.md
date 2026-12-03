# Few-Shot Medical Anomaly Detection with MadCLIP and MobileCLIP

This repo adapts [MadCLIP](https://arxiv.org/abs/2506.23810) to mobile image encoders for few-shot anomaly detection and localisation on six medical imaging datasets. The paper's ViT-L/14-336 CLIP image encoder is replaced with MobileCLIP2 encoders (S0, S2, B), which are 3.5–27× smaller.

## Methodology

<p align="center"><img src="images/architecture.png" alt="MadCLIP architecture" width="70%"></p>

_MadCLIP architecture (figure from [Shiri et al., 2025](https://arxiv.org/abs/2506.23810))._

- The paper taps ViT-L/14-336 blocks 6/12/18/24. For the MobileCLIP2 FastViT encoders (S0, S2) we tap the 4 stage outputs (56/28/14/7 grids), and for MobileCLIP2-B (ViT-B/16) we tap blocks 3/6/9/12, which are at the same relative depths as the paper's blocks.

- The learnable prompts are applied to each MobileCLIP2 encoder's own text tower, mirroring MadCLIP's CoOp prompts.

- The encoder is frozen, so image features are extracted once and cached. Only the adapters and prompts are trained.

- Every MobileCLIP2 encoder is trained with the paper's settings on all shots (2/4/8/16) over 3 few-shot draws.

## Implementation Details

### Datasets

The BMAD benchmark was prepared following the [MVFA instructions](https://github.com/MediaBrain-SJTU/MVFA-AD#medical-anomaly-detection-benchmark):

| Modality       | Dataset                     | Original size | Train (normal only) | Valid (normal / abnormal) | Test (normal / abnormal) | Labels       |
| -------------- | --------------------------- | ------------- | ------------------- | ------------------------- | ------------------------ | ------------ |
| MRI            | Brain (BraTS2021)           | 240×240       | 7,500               | 39 / 44                   | 640 / 3,075              | pixel masks  |
| CT             | Liver (BTCV + LiTS)         | 512×512       | 1,542               | 93 / 73                   | 833 / 660                | pixel masks  |
| OCT            | Retina_RESC (RESC)          | 512×1024      | 4,297               | 45 / 70                   | 1,041 / 764              | pixel masks  |
| OCT            | Retina_OCT2017 (OCT2017)    | 512×496       | 26,315              | 16 / 24                   | 242 / 726                | image labels |
| X-ray          | Chest (RSNA)                | 1024×1024     | 8,000               | 70 / 1,420                | 781 / 16,413             | image labels |
| Histopathology | Histopathology (Camelyon16) | 256×256       | 5,088               | 117 / 119                 | 1,003 / 994              | image labels |

<p align="center"><img src="images/datasets.png" alt="BMAD dataset examples" width="60%"></p>

_One abnormal example per dataset. Red outlines show the ground-truth anomaly mask on the datasets that have pixel masks._

- The k normal + k abnormal training shots (k = 2/4/8/16) come from the Valid split.
- Every model is evaluated on the full Test split.

### Models

| Model           | Vision Encoder | Vision Encoder Parameters | Text Encoder Parameters | Reduction in Vision Parameters |
| --------------- | -------------- | ------------------------- | ----------------------- | ------------------------------ |
| MadCLIP (paper) | ViT-L/14-336   | 304.3 M                   | 123.7 M                 | —                              |
| MobileCLIP2-S0  | FastViT        | 11.4 M                    | 63.4 M                  | 96.3%                          |
| MobileCLIP2-S2  | FastViT        | 35.8 M                    | 63.4 M                  | 88.2%                          |
| MobileCLIP2-B   | ViT-B/16       | 86.3 M                    | 63.4 M                  | 71.6%                          |

- After training, the learned prompts are fixed, so the text tower is only needed during training. The vision reduction is therefore the one that matters for deployment. The full S0 model that would run on a device is 14.0 M parameters (11.4 M encoder + 2.66 M adapters).

### Training

- **Loss:** Sigmoid (SigLIP-style) detection loss + Focal + Dice (pixel losses only on datasets with masks).

| Parameter             | Paper baseline        | MobileCLIP2 variants  |
| --------------------- | --------------------- | --------------------- |
| Encoder               | Frozen                | Frozen                |
| Optimizer             | Adam (β = 0.5, 0.999) | Adam (β = 0.5, 0.999) |
| Learning rate         | 1e-3                  | 1e-3                  |
| Epochs                | 60                    | 60                    |
| Batch size            | 16                    | 16                    |
| Prompt context tokens | 8                     | 8                     |
| Seed                  | 111                   | 111                   |
| Shots                 | 2 / 4 / 8 / 16        | 2 / 4 / 8 / 16        |
| Few-shot draws        | 0                     | 0, 1, 2               |

All MobileCLIP2 settings are in [`config.yaml`](config.yaml). Command-line flags override them.

### Evaluation

- **AUC:** image-level anomaly detection (max of the anomaly map on segmentation datasets, the detection branch's score otherwise).
- **pAUC:** pixel-level anomaly localisation (Brain, Liver, Retina_RESC).
- **Draws:** draw 0 uses the paper's few-shot images (the only draw the paper reports); draws 1–2 are random picks generated by `src/dataset/dataset.py`. "3 draws" = mean ± std over draws 0–2, each at its own best epoch. All runs: seed 111, 60 epochs.

## Results

### 1. Paper baseline reproduction (Liver)

<table>
  <thead>
    <tr>
      <th rowspan="2">Shot</th>
      <th colspan="2">AUC</th>
      <th colspan="2">pAUC</th>
    </tr>
    <tr>
      <th>Paper</th>
      <th>Reproduce</th>
      <th>Paper</th>
      <th>Reproduce</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>2</td><td>84.48</td><td>84.56</td><td>99.39</td><td>98.84</td></tr>
    <tr><td>4</td><td>82.97</td><td>81.32</td><td>99.29</td><td>99.25</td></tr>
    <tr><td>8</td><td>89.31</td><td>87.97</td><td>99.81</td><td>99.73</td></tr>
    <tr><td>16</td><td>91.46</td><td>90.92</td><td>99.74</td><td>99.73</td></tr>
  </tbody>
</table>

### 2. Backbone screening with different CLIP-style encoders (Liver)

The same MadCLIP adapters and learnable prompts are trained on different frozen image encoders.

<table>
  <thead>
    <tr>
      <th rowspan="2">Backbone</th>
      <th rowspan="2">Vision params</th>
      <th rowspan="2">GFLOPs</th>
      <th colspan="4">AUC</th>
      <th colspan="4">pAUC</th>
    </tr>
    <tr>
      <th>2-shot</th>
      <th>4-shot</th>
      <th>8-shot</th>
      <th>16-shot</th>
      <th>2-shot</th>
      <th>4-shot</th>
      <th>8-shot</th>
      <th>16-shot</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>ViT-L/14-336 (Paper)</td><td>304.3 M</td><td>175.5</td><td>84.48</td><td>82.97</td><td>89.31</td><td>91.46</td><td>99.39</td><td>99.29</td><td>99.81</td><td>99.74</td></tr>
    <tr><td>ViT-L/14-336 (Reproduce)</td><td>304.3 M</td><td>175.5</td><td>84.56</td><td>81.32</td><td>87.97</td><td>90.92</td><td>98.84</td><td>99.25</td><td><b>99.73</b></td><td>99.73</td></tr>
    <tr><td>ViT-B/16 (BiomedCLIP)</td><td>86.2 M</td><td>33.7</td><td>82.83</td><td>80.30</td><td>83.35</td><td>89.66</td><td>99.36</td><td>99.36</td><td>99.67</td><td><b>99.78</b></td></tr>
    <tr><td>ViT-B/16 (CLIP)</td><td>86.2 M</td><td>33.7</td><td>86.18</td><td>85.27</td><td>85.01</td><td>90.81</td><td><b>99.60</b></td><td><b>99.54</b></td><td>99.66</td><td>99.74</td></tr>
    <tr><td>ConvNeXt-B (CLIP)</td><td>88.1 M</td><td>30.7</td><td>86.76</td><td>81.60</td><td>85.82</td><td>90.68</td><td>99.02</td><td>99.27</td><td>99.48</td><td>99.49</td></tr>
    <tr><td>FastViT (MobileCLIP2-S0)</td><td><b>11.4 M</b></td><td><b>3.6</b></td><td><b>88.50</b></td><td><b>89.54</b></td><td><b>88.23</b></td><td><b>92.58</b></td><td>99.53</td><td>99.48</td><td>99.70</td><td>99.72</td></tr>
  </tbody>
</table>

- MobileCLIP2-S0 had the highest AUC at every shot with about 27× fewer parameters and 48× fewer FLOPs than the paper's encoder, so it was taken forward to all six datasets. pAUC is near its ceiling for every backbone and does not separate them.

### 3. MobileCLIP2-S0 vs the paper on all datasets

#### 16-shot

<table>
  <thead>
    <tr>
      <th rowspan="2">Dataset</th>
      <th colspan="3">AUC</th>
      <th colspan="3">pAUC</th>
    </tr>
    <tr>
      <th>Paper</th>
      <th>S0 (draw 0)</th>
      <th>S0 (3 draws)</th>
      <th>Paper</th>
      <th>S0 (draw 0)</th>
      <th>S0 (3 draws)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Brain</td><td>95.90</td><td>95.22</td><td>95.21 ± 0.23</td><td>97.97</td><td><b>98.15</b></td><td><b>98.14 ± 0.11</b></td></tr>
    <tr><td>Liver</td><td>91.46</td><td><b>92.58</b></td><td><b>91.92 ± 0.67</b></td><td>99.74</td><td>99.72</td><td>99.73 ± 0.01</td></tr>
    <tr><td>Retina_RESC</td><td>99.11</td><td>98.80</td><td>98.11 ± 0.63</td><td>99.45</td><td>99.41</td><td>99.25 ± 0.24</td></tr>
    <tr><td>Retina_OCT2017</td><td>99.71</td><td>98.77</td><td>98.82 ± 0.20</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Chest</td><td>88.15</td><td>87.10</td><td>86.20 ± 1.65</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Histopathology</td><td>90.14</td><td>85.16</td><td>82.69 ± 3.50</td><td>—</td><td>—</td><td>—</td></tr>
  </tbody>
</table>

#### 8-shot

<table>
  <thead>
    <tr>
      <th rowspan="2">Dataset</th>
      <th colspan="3">AUC</th>
      <th colspan="3">pAUC</th>
    </tr>
    <tr>
      <th>Paper</th>
      <th>S0 (draw 0)</th>
      <th>S0 (3 draws)</th>
      <th>Paper</th>
      <th>S0 (draw 0)</th>
      <th>S0 (3 draws)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Brain</td><td>95.17</td><td>94.47</td><td>93.77 ± 0.67</td><td>98.02</td><td><b>98.07</b></td><td>97.98 ± 0.18</td></tr>
    <tr><td>Liver</td><td>89.31</td><td>88.23</td><td>88.01 ± 0.94</td><td>99.81</td><td>99.70</td><td>99.63 ± 0.26</td></tr>
    <tr><td>Retina_RESC</td><td>97.16</td><td>95.19</td><td>95.71 ± 0.66</td><td>98.85</td><td>98.72</td><td>98.69 ± 0.50</td></tr>
    <tr><td>Retina_OCT2017</td><td>99.14</td><td>98.80</td><td>98.25 ± 0.48</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Chest</td><td>83.90</td><td>83.75</td><td>80.73 ± 3.21</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Histopathology</td><td>87.45</td><td>85.73</td><td>78.39 ± 7.14</td><td>—</td><td>—</td><td>—</td></tr>
  </tbody>
</table>

#### 4-shot

<table>
  <thead>
    <tr>
      <th rowspan="2">Dataset</th>
      <th colspan="3">AUC</th>
      <th colspan="3">pAUC</th>
    </tr>
    <tr>
      <th>Paper</th>
      <th>S0 (draw 0)</th>
      <th>S0 (3 draws)</th>
      <th>Paper</th>
      <th>S0 (draw 0)</th>
      <th>S0 (3 draws)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Brain</td><td>95.25</td><td>94.00</td><td>93.96 ± 0.79</td><td>97.90</td><td><b>97.94</b></td><td><b>98.02 ± 0.11</b></td></tr>
    <tr><td>Liver</td><td>82.97</td><td><b>89.54</b></td><td><b>85.13 ± 4.11</b></td><td>99.29</td><td><b>99.48</b></td><td>98.89 ± 0.79</td></tr>
    <tr><td>Retina_RESC</td><td>96.62</td><td>94.29</td><td>93.70 ± 0.54</td><td>98.90</td><td>98.40</td><td>98.01 ± 0.71</td></tr>
    <tr><td>Retina_OCT2017</td><td>99.37</td><td>98.62</td><td>97.90 ± 0.90</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Chest</td><td>88.10</td><td>87.56</td><td>81.09 ± 7.49</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Histopathology</td><td>80.05</td><td>77.26</td><td>75.25 ± 2.05</td><td>—</td><td>—</td><td>—</td></tr>
  </tbody>
</table>

#### 2-shot

<table>
  <thead>
    <tr>
      <th rowspan="2">Dataset</th>
      <th colspan="3">AUC</th>
      <th colspan="3">pAUC</th>
    </tr>
    <tr>
      <th>Paper</th>
      <th>S0 (draw 0)</th>
      <th>S0 (3 draws)</th>
      <th>Paper</th>
      <th>S0 (draw 0)</th>
      <th>S0 (3 draws)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Brain</td><td>93.93</td><td>90.11</td><td>92.67 ± 2.32</td><td>97.92</td><td>97.84</td><td>97.84 ± 0.19</td></tr>
    <tr><td>Liver</td><td>84.48</td><td><b>88.50</b></td><td><b>84.88 ± 4.93</b></td><td>99.39</td><td><b>99.53</b></td><td>98.36 ± 1.12</td></tr>
    <tr><td>Retina_RESC</td><td>95.09</td><td>92.90</td><td>92.45 ± 0.39</td><td>97.18</td><td>95.62</td><td><b>97.24 ± 1.41</b></td></tr>
    <tr><td>Retina_OCT2017</td><td>99.06</td><td>96.61</td><td>94.04 ± 5.20</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Chest</td><td>84.56</td><td>80.27</td><td>76.70 ± 3.26</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Histopathology</td><td>83.62</td><td>79.77</td><td>76.49 ± 7.14</td><td>—</td><td>—</td><td>—</td></tr>
  </tbody>
</table>

### 4. MobileCLIP2-S0 vs S2 vs B on all datasets

| Encoder      | Vision params | Reduction vs ViT-L |
| ------------ | ------------- | ------------------ |
| S0 (FastViT) | 11.4 M        | 26.7×              |
| S2 (FastViT) | 35.8 M        | 8.5×               |
| B (ViT-B/16) | 86.3 M        | 3.5×               |

All S0, S2 and B results below are for draw 0.

#### 16-shot

<table>
  <thead>
    <tr>
      <th rowspan="2">Dataset</th>
      <th colspan="4">AUC</th>
      <th colspan="4">pAUC</th>
    </tr>
    <tr>
      <th>Paper</th>
      <th>S0</th>
      <th>S2</th>
      <th>B</th>
      <th>Paper</th>
      <th>S0</th>
      <th>S2</th>
      <th>B</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Brain</td><td>95.90</td><td>95.22</td><td>95.57</td><td>95.82</td><td>97.97</td><td><b>98.15</b></td><td><b>97.97</b></td><td><b>98.07</b></td></tr>
    <tr><td>Liver</td><td>91.46</td><td><b>92.58</b></td><td><b>93.95</b></td><td><b>93.12</b></td><td>99.74</td><td>99.72</td><td><b>99.75</b></td><td>99.71</td></tr>
    <tr><td>Retina_RESC</td><td>99.11</td><td>98.80</td><td>98.42</td><td>99.10</td><td>99.45</td><td>99.41</td><td>99.34</td><td>99.41</td></tr>
    <tr><td>Retina_OCT2017</td><td>99.71</td><td>98.77</td><td>99.42</td><td>99.49</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Chest</td><td>88.15</td><td>87.10</td><td>87.67</td><td><b>89.37</b></td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Histopathology</td><td>90.14</td><td>85.16</td><td>84.43</td><td><b>90.40</b></td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
  </tbody>
</table>

#### 8-shot

<table>
  <thead>
    <tr>
      <th rowspan="2">Dataset</th>
      <th colspan="4">AUC</th>
      <th colspan="4">pAUC</th>
    </tr>
    <tr>
      <th>Paper</th>
      <th>S0</th>
      <th>S2</th>
      <th>B</th>
      <th>Paper</th>
      <th>S0</th>
      <th>S2</th>
      <th>B</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Brain</td><td>95.17</td><td>94.47</td><td>94.33</td><td><b>95.34</b></td><td>98.02</td><td><b>98.07</b></td><td>97.53</td><td>97.99</td></tr>
    <tr><td>Liver</td><td>89.31</td><td>88.23</td><td><b>90.34</b></td><td>86.83</td><td>99.81</td><td>99.70</td><td>99.75</td><td>99.61</td></tr>
    <tr><td>Retina_RESC</td><td>97.16</td><td>95.19</td><td><b>97.97</b></td><td><b>97.90</b></td><td>98.85</td><td>98.72</td><td><b>98.95</b></td><td><b>99.13</b></td></tr>
    <tr><td>Retina_OCT2017</td><td>99.14</td><td>98.80</td><td><b>99.58</b></td><td><b>99.59</b></td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Chest</td><td>83.90</td><td>83.75</td><td>83.28</td><td><b>86.70</b></td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Histopathology</td><td>87.45</td><td>85.73</td><td><b>87.53</b></td><td><b>90.16</b></td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
  </tbody>
</table>

#### 4-shot

<table>
  <thead>
    <tr>
      <th rowspan="2">Dataset</th>
      <th colspan="4">AUC</th>
      <th colspan="4">pAUC</th>
    </tr>
    <tr>
      <th>Paper</th>
      <th>S0</th>
      <th>S2</th>
      <th>B</th>
      <th>Paper</th>
      <th>S0</th>
      <th>S2</th>
      <th>B</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Brain</td><td>95.25</td><td>94.00</td><td>92.19</td><td><b>95.35</b></td><td>97.90</td><td><b>97.94</b></td><td>97.60</td><td>97.83</td></tr>
    <tr><td>Liver</td><td>82.97</td><td><b>89.54</b></td><td><b>92.40</b></td><td><b>86.57</b></td><td>99.29</td><td><b>99.48</b></td><td><b>99.62</b></td><td><b>99.39</b></td></tr>
    <tr><td>Retina_RESC</td><td>96.62</td><td>94.29</td><td>95.43</td><td>96.60</td><td>98.90</td><td>98.40</td><td>98.31</td><td><b>98.96</b></td></tr>
    <tr><td>Retina_OCT2017</td><td>99.37</td><td>98.62</td><td>98.42</td><td>98.42</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Chest</td><td>88.10</td><td>87.56</td><td>86.30</td><td><b>89.36</b></td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Histopathology</td><td>80.05</td><td>77.26</td><td>78.02</td><td><b>84.29</b></td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
  </tbody>
</table>

#### 2-shot

<table>
  <thead>
    <tr>
      <th rowspan="2">Dataset</th>
      <th colspan="4">AUC</th>
      <th colspan="4">pAUC</th>
    </tr>
    <tr>
      <th>Paper</th>
      <th>S0</th>
      <th>S2</th>
      <th>B</th>
      <th>Paper</th>
      <th>S0</th>
      <th>S2</th>
      <th>B</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Brain</td><td>93.93</td><td>90.11</td><td>90.63</td><td><b>95.15</b></td><td>97.92</td><td>97.84</td><td>97.53</td><td><b>98.16</b></td></tr>
    <tr><td>Liver</td><td>84.48</td><td><b>88.50</b></td><td><b>92.67</b></td><td><b>87.35</b></td><td>99.39</td><td><b>99.53</b></td><td><b>99.75</b></td><td><b>99.54</b></td></tr>
    <tr><td>Retina_RESC</td><td>95.09</td><td>92.90</td><td>92.58</td><td><b>95.31</b></td><td>97.18</td><td>95.62</td><td>96.06</td><td><b>97.25</b></td></tr>
    <tr><td>Retina_OCT2017</td><td>99.06</td><td>96.61</td><td>97.50</td><td>98.19</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Chest</td><td>84.56</td><td>80.27</td><td>79.96</td><td><b>85.81</b></td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
    <tr><td>Histopathology</td><td>83.62</td><td>79.77</td><td>78.57</td><td><b>85.86</b></td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
  </tbody>
</table>

## Reproduce

### Setup

1. Create a conda environment and install the dependencies:

```bash
conda create -n madclip python=3.10 -y

conda activate madclip

pip install -r requirements.txt
```

2. Download the BMAD datasets into `data/` following the [MVFA instructions](https://github.com/MediaBrain-SJTU/MVFA-AD#medical-anomaly-detection-benchmark).

3. The MobileCLIP2 weights download automatically on first use.

4. Few-shot draws 0–2 are already in `src/dataset/fewshot_seed`. To generate more draws (draw 0 is never changed), run:

```bash
python -m src.dataset.dataset --draws 3 4
```

### Experiments

Run the experiments on the MobileCLIP2 variants. `--model`, `--obj`, `--shot`, `--iterate` (few-shot draw, default 0) and `--seed` (default 111) each take one or more values, and every combination is trained in turn (`all` = every encoder or dataset in `config.yaml`). Each run writes `out/<obj>/<shot>shot/<tag>/it<draw>/`, containing `train.log`, `metrics.csv` and, with `--save_model`, the best epoch's checkpoint:

```bash
python main.py --model s0 --obj Brain --shot 16

python main.py --model s2 --obj Brain Liver --shot 2 16 --iterate 0 1 2 --seed 111 222

python main.py --model all --obj all --shot 2 4 8 16 --iterate 0 1 2 --save_model
```

## Discussion & Conclusion

- **The baseline reproduces.** Running MadCLIP's own code with ViT-L/14-336 on Liver gives AUC within −1.7 to +0.1 of the paper and pAUC within 0.1 (−0.55 at 2 shots), so the comparisons below are against a protocol we can match.

- **A small encoder transfers well.** In the Liver backbone screening, MobileCLIP2-S0 had the highest AUC at every shot (88.2–92.6), ahead of CLIP ViT-B/16, BiomedCLIP, ConvNeXt-B and our ViT-L/14-336 reproduction, with about 27× fewer parameters and 48× fewer FLOPs than ViT-L. pAUC is near its ceiling (99.0–99.8) for every backbone and does not separate them.

- **S0 is close to the paper on most datasets.** At 16 shots S0 is within 1.1 AUC of the paper on 5 of 6 datasets (Liver +1.1, Brain −0.7, Retina_RESC −0.3, Retina_OCT2017 −0.9, Chest −1.1), and matches its pAUC (−0.04 to +0.18). Histopathology is its weak point: 1.7–5.0 AUC below the paper across shots.

- **S2 (8.5× smaller than ViT-L) mainly helps Liver.** S2 beats S0 in 14 of 24 AUC cells (+0.6 on average). On Liver it is +1.4 to +4.2 over S0 and above the paper at every shot (93.95 vs 91.46 at 16 shots, 92.67 vs 84.48 at 2 shots).

- **B (3.5× smaller than ViT-L) is the strongest overall.** It matches or beats the paper in 17 of 24 AUC cells and is the best of our three encoders in 18 of 24. It beats S2 by +1.5 AUC on average, mostly through Histopathology (+2.6 to +7.3 over S2) where it is above the paper at every shot (90.40 vs 90.14 at 16 shots, 84.29 vs 80.05 at 4 shots). It also matches or beats the paper on Brain at 2–8 shots (95.15 vs 93.93 at 2 shots), on Chest at every shot (+1.2 to +2.8 over the paper, 89.37 vs 88.15 at 16 shots), and on Retina_RESC at 2 and 8 shots.

- **Architecture matters more than size for Histopathology.** Going from S0 to S2 (FastViT, 3× larger) does not close the Histopathology gap, but B (a plain ViT) does.

- **Conclusion.** Replacing MadCLIP's ViT-L/14-336 with a MobileCLIP2 encoder keeps few-shot medical anomaly detection close to the paper at a fraction of the cost. S0 stays within about 1 AUC on most datasets at 16 shots, S2 is the best choice for Liver, and B matches or exceeds the paper in most cells, including Histopathology and Chest, where the FastViT encoders fall short.

## Further Development

- Repeat with a higher input resolution (256/320 px) and test-time augmentation (flips), which could recover part of the low-shot gap to the paper.

- Repeat the runs over several seeds.

- Run the experiments on larger MobileCLIP2 variants (S3 and S4).

## License

- **Code:** [MIT License](LICENSE). Parts are trimmed from MadCLIP (MIT, Copyright (c) 2024 MediaBrain-SJTU): `src/loss.py` (Focal, Dice and sigmoid detection losses), `src/model/adapter.py` (MFCFC), `src/dataset/dataset.py` (MedDataset) and the few-shot augmentation in `src/utils.py`; `src/model/prompts.py` re-implements MadCLIP's learnable prompts. MadCLIP builds on [CoOp](https://github.com/KaiyangZhou/CoOp) and [MVFA](https://github.com/MediaBrain-SJTU/MVFA-AD), and its `CLIP/` code is adapted from [OpenAI CLIP](https://github.com/openai/CLIP) (MIT).
- **Model weights:** not included. MobileCLIP2 weights are under Apple's own licence (see the model card); the ViT-L/14-336 checkpoint is OpenAI's.
- **Datasets:** BMAD is not included in this repo; each dataset keeps its original licence.

## Acknowledgements

This work builds directly on MadCLIP by Mahshid Shiri, Cigdem Beyan and Vittorio Murino, which in turn builds on CoOp / CoCoOp and MVFA. The image and text encoders are Apple's MobileCLIP2 (built on FastViT), loaded through OpenCLIP and timm. We thank all these authors for releasing their code and models.

## References

1. M. Shiri, C. Beyan, V. Murino. **MadCLIP: Few-shot Medical Anomaly Detection with CLIP.** MICCAI 2025. [arXiv:2506.23810](https://arxiv.org/abs/2506.23810)
2. C. Huang, A. Jiang, J. Feng, Y. Zhang, X. Wang, Y. Wang. **Adapting Visual-Language Models for Generalizable Anomaly Detection in Medical Images** (MVFA). CVPR 2024. [arXiv:2403.12570](https://arxiv.org/abs/2403.12570) · [code](https://github.com/MediaBrain-SJTU/MVFA-AD)
3. K. Zhou, J. Yang, C. C. Loy, Z. Liu. **Learning to Prompt for Vision-Language Models** (CoOp). IJCV 2022. [arXiv:2109.01134](https://arxiv.org/abs/2109.01134)
4. A. Radford et al. **Learning Transferable Visual Models From Natural Language Supervision** (CLIP). ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
5. X. Zhai, B. Mustafa, A. Kolesnikov, L. Beyer. **Sigmoid Loss for Language Image Pre-Training** (SigLIP). ICCV 2023. [arXiv:2303.15343](https://arxiv.org/abs/2303.15343)
6. P. K. A. Vasu et al. **MobileCLIP: Fast Image-Text Models through Multi-Modal Reinforced Training.** CVPR 2024. [arXiv:2311.17049](https://arxiv.org/abs/2311.17049)
7. F. Faghri, P. K. A. Vasu, C. Koc, V. Shankar, A. Toshev, O. Tuzel, H. Pouransari. **MobileCLIP2: Improving Multi-Modal Reinforced Training.** TMLR 2025. [arXiv:2508.20691](https://arxiv.org/abs/2508.20691) · [code](https://github.com/apple/ml-mobileclip)
8. P. K. A. Vasu et al. **FastViT: A Fast Hybrid Vision Transformer using Structural Reparameterization.** ICCV 2023. [arXiv:2303.14189](https://arxiv.org/abs/2303.14189)
9. J. Bao, H. Sun, H. Deng, Y. He, Z. Zhang, X. Li. **BMAD: Benchmarks for Medical Anomaly Detection.** arXiv preprint, 2023. [arXiv:2306.11876](https://arxiv.org/abs/2306.11876) · [code](https://github.com/DorisBao/BMAD)
10. G. Ilharco et al. **OpenCLIP.** 2021. [code](https://github.com/mlfoundations/open_clip)
11. R. Wightman. **PyTorch Image Models** (timm). 2019. [code](https://github.com/huggingface/pytorch-image-models)

```bibtex
@article{shiri2025madclip,
  title={MadCLIP: Few-shot Medical Anomaly Detection with CLIP},
  author={Shiri, Mahshid and Beyan, Cigdem and Murino, Vittorio},
  journal={arXiv preprint arXiv:2506.23810},
  year={2025}
}
```
