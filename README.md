# A00099608-Industrial-Anomaly-Detection
# PatchScope – Industrial Anomaly Detection and Defect Localisation

**Student ID:** A00099608  
**Module:** Deep Learning Applications  
**Milestone 03:** Application and Testing  

## 1. Project Overview

I developed PatchScope as a deep learning-based industrial anomaly detection application that identifies unusual visual features in bottles, capsules and hazelnuts. My application uses a frozen ResNet-18 feature extractor combined with a reduced PatchCore anomaly detection model.

I deploy my trained model through Flask, allowing users to upload product images, obtain predictions, view proxy confidence scores and identify potentially anomalous regions through localisation heatmaps.

I designed this application as a research prototype to support human-reviewed quality inspection rather than replace professional quality-control decisions.

## 2. Project Objectives

- Detect visual anomalies in industrial product images.
- Deploy my selected deep learning model through Flask.
- Provide an accessible browser-based user interface.
- Visualise potentially anomalous regions using heatmaps.
- Verify consistency between notebook and application predictions.
- Test unseen images and invalid inputs.
- Evaluate inference performance on a local CPU.

## 3. Dataset and Model Configuration

I use the MVTec Anomaly Detection dataset, focusing on three product categories.

| Parameter | Configuration |
|---|---|
| Dataset | MVTec AD |
| Categories | Bottle, Capsule and Hazelnut |
| Learning approach | Normal-only unsupervised anomaly detection |
| Total normal images | 819 |
| Training images | 572 |
| Calibration images | 121 |
| Validation images | 126 |
| Selected model | Frozen PatchCore |
| Feature extractor | ResNet-18 |
| Input size | 160 × 160 pixels |
| Feature dimensions | 32 |
| Memory bank size | 768 vectors per category |
| Random seed | 42 |
| Decision threshold | Category-specific 95th percentile |
| Official test set | Untouched during Milestones 02 and 03 |

I selected Frozen PatchCore because it achieved the highest macro image-level AUROC during my synthetic validation experiments.

## 4. Model Performance

| Model | Image AUROC | Pixel AUROC | F1-score |
|---|---:|---:|---:|
| Mean Image Baseline | 74.42% | 97.34% | 41.10% |
| PaDiM | 93.62% | 99.01% | 88.66% |
| Frozen PatchCore | 95.53% | 98.82% | 86.91% |
| PatchCore Head-Only | 95.35% | 98.83% | 86.99% |
| PatchCore Layer 3 Fine-Tuning | 92.97% | 98.41% | 83.46% |

I selected Frozen PatchCore based on image-level anomaly detection performance. However, PaDiM achieved stronger pixel-level localisation and F1-score results. These metrics describe synthetic validation performance rather than independently verified real-world defect detection.

## 5. Application Architecture

```mermaid
flowchart LR
    A[Browser] --> B[Flask Route]
    B --> C[Inference Module]
    C --> D[Frozen PatchCore Model]
    D --> E[Prediction and Heatmap]
```

I use Flask to receive and validate uploaded images. My inference module applies the required preprocessing, extracts deep learning features and compares them against the category-specific normal memory bank.

The application returns the anomaly prediction, score, decision threshold, proxy confidence and localisation heatmap.

## 6. Repository Structure

```text
A00099608-Industrial-Anomaly-Detection/
│
├── app.py
├── inference.py
├── verify.py
├── laptop.py
├── report.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── backbone.pt
│   ├── detector.pt
│   └── config.json
│
├── notebooks/
│   ├── M3_Export.ipynb
│   └── M3_Workspace_Verification.ipynb
│
├── templates/
│   └── index.html
│
├── static/
│   ├── style.css
│   └── inspect.js
│
├── examples/
│   ├── bottle.jpg
│   ├── capsule.jpg
│   └── hazelnut.jpg
│
├── evidence/
├── tests/
│   └── test_app.py
│
├── 01_SETUP.cmd
├── 02_START.cmd
└── 03_LAPTOP_REPORT.cmd
```

## 7. Technologies Used

- Python 3.11
- PyTorch
- TorchVision
- Flask
- NumPy
- Pillow
- HTML
- CSS
- JavaScript
- Google Colab
- GitHub

## 8. Installation and Execution

### Step 1: Clone the Repository

I clone or download the GitHub repository and open the project directory containing `app.py`.

### Step 2: Create a Virtual Environment

```powershell
py -3.11 -m venv .venv
```

### Step 3: Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 4: Start the Flask Application

```powershell
.\.venv\Scripts\python.exe app.py
```

### Step 5: Open the Application

I open the following address in my browser:

http://127.0.0.1:5000

Alternatively, I use the provided Windows scripts:

1. `01_SETUP.cmd`
2. `02_START.cmd`

The application requires an internet connection for initial dependency installation, but model inference works offline.

## 9. Using the Application

1. I select the appropriate product category.
2. I upload a PNG or JPEG product image.
3. I click **Inspect image**.
4. I review the predicted classification.
5. I examine the anomaly score and threshold.
6. I interpret the proxy confidence and localisation heatmap.

The application supports image uploads up to 8 MB.

## 10. Model Export

I export my selected Frozen PatchCore model from Google Colab using the following original Milestone 02 artefacts:

- `detector_states.pt`
- `A_head_only_best.pt`
- `split_manifest.csv`

My export notebook preserves the original memory banks, selected feature channels and decision thresholds without retraining the model.

The exported deployment artefacts are:

| File | Purpose |
|---|---|
| `backbone.pt` | Frozen ResNet-18 weights |
| `detector.pt` | Feature indices and category memory banks |
| `config.json` | Preprocessing, thresholds and model configuration |
| `reference.json` | Notebook parity reference results |

I verify all 819 original image memberships against my split manifest. The official test dataset remains untouched.

## 11. Application Testing

I perform automated application testing using:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

For parity, external-image and invalid-input testing, I run:

```powershell
.\.venv\Scripts\python.exe verify.py
```

### 11.1 Parity Testing

I compare notebook and application results using identical validation images.

| Category | Notebook Score | Application Score | Prediction | Status |
|---|---:|---:|---|---|
| Bottle | 0.405 | 0.405 | Normal | Pass |
| Capsule | 0.566 | 0.566 | Normal | Pass |
| Hazelnut | 0.766 | 0.766 | Normal | Pass |

All three reference predictions agree to three decimal places.

I keep the private validation images outside the public repository. From a clean GitHub clone, the verification script uses the three external photographs and supplementary notebook reference values.

### 11.2 Unseen Image Testing

I test three photographs originating from outside the MVTec AD dataset.

| Category | Anomaly Score | Prediction | Proxy Confidence |
|---|---:|---|---:|
| Bottle | 1.5645 | Possible anomaly | 97.0% |
| Capsule | 2.1844 | Possible anomaly | 93.3% |
| Hazelnut | 1.4615 | Possible anomaly | 85.1% |

I observe that all three external photographs trigger possible-anomaly predictions. However, their true defect status is unknown, so I do not interpret these results as evidence of real-world classification accuracy.

### 11.3 Invalid-Input Testing

| Test Case | HTTP Status | Result |
|---|---:|---|
| Unsupported text file | 400 | Pass |
| Corrupted PNG | 400 | Pass |
| Empty image | 400 | Pass |
| Oversized image | 413 | Pass |
| Invalid category | 400 | Pass |

I ensure that invalid inputs return understandable error messages instead of causing application crashes.

## 12. CPU Performance Measurement

I evaluate CPU inference performance using the full private working package and run:

```powershell
.\.venv\Scripts\python.exe laptop.py
```

My benchmark performs three warm-up predictions followed by 15 individual timed predictions. It records the first timed prediction, median latency and mean latency.

The script generates:

- `evidence/laptop.json`
- `A00099608_Milestone3_Laptop.pdf`

I rerun this benchmark using the final Colab-exported configuration before reporting the final model's laptop performance.

## 13. Limitations

I recognise the following limitations:

- Synthetic anomalies may differ from actual industrial defects.
- Changes in lighting, orientation and background can influence predictions.
- Proxy confidence is not a calibrated real-defect probability.
- Heatmaps represent relative visual differences rather than confirmed defects.
- The application supports only three product categories.
- Potential near-duplicate images across partitions require further investigation.
- The official test dataset must remain separate from model selection.
- Further real-world evaluation is necessary before industrial deployment.

## 14. Future Improvements

I plan to improve this application by:

- Evaluating the model on the untouched official test dataset.
- Investigating false-positive and false-negative predictions.
- Extending the system to additional product categories.
- Improving robustness under varying lighting conditions.
- Evaluating confidence calibration using independent labelled data.
- Optimising CPU inference performance.
- Investigating deployment under controlled industrial inspection conditions.

## 15. References and Licence

- Bergmann et al. (2021). [The MVTec Anomaly Detection Dataset](https://doi.org/10.1007/s11263-020-01400-4).
- Roth et al. (2022). [Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265).
- [MVTec AD Dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad).
- [MVTec AD Training Mirror](https://huggingface.co/datasets/TheoM55/mvtec_all_objects_split).
- [TorchVision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).

I use MVTec AD under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International licence.

Licence: https://creativecommons.org/licenses/by-nc-sa/4.0/

### External Image Attribution

- Bottle: [Close view of a bottle](https://commons.wikimedia.org/wiki/File:Close_view_of_a_bottle.jpg), Jessephu, CC0 1.0.
- Capsule: [Kapsel beredningsform](https://commons.wikimedia.org/wiki/File:Kapsel_beredningsform.jpg), Ola Rönnerup, copyrighted free use.
- Hazelnut: [Single hazelnut](https://commons.wikimedia.org/wiki/File:Single_hazelnut.jpg), Horst Frank, CC BY-SA 4.0.

My adapted hazelnut visualisations retain the CC BY-SA 4.0 licence.

## 16. Academic Declaration

I use this project for non-commercial academic purposes. I acknowledge the original research, datasets, pretrained models and external resources used in this project.

I acknowledge the AI assistance used for code preparation, checkpoint verification, testing and documentation in accordance with the university's academic integrity requirements.

## Author

**Student ID:** A00099608  
**University:** University of Roehampton  
**Module:** Deep Learning Applications  
**Academic Year:** 2026–2027
