# PatchScope | Industrial anomaly detection and defect localisation

This Flask application runs the frozen PatchCore variant from Milestone 2 on a local CPU. Choose the correct category and inspect one product at a time. No cloud service, weights download or notebook is required at runtime. These are research outputs. An operator must check the result against the original product.

## Run on Windows

Use 64-bit Python 3.11 with the Python launcher. In the extracted project folder that contains app.py open PowerShell. The first installation needs internet. Use these commands from the report.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). Select Hazelnut, choose examples/hazelnut.jpg and press **Inspect image**. Repeat with matching bottle and capsule categories. Stop with Ctrl+C. For subsequent launches only the last command is needed. The model loads before Flask prints its address. Keep the terminal open. This is a local demonstration server.

An alternative is to double-click 01_SETUP.cmd once and then 02_START.cmd. The scripts try Python 3.11 and 3.12. With Python 3.12 change the first command to `py -3.12 -m venv .venv`. Install the project on a short local path if Windows reports a path length error.

## Test and regenerate the report

After stopping the server, from the full private package on the demonstration laptop run

```powershell
.\.venv\Scripts\python.exe laptop.py
```

Or double-click **03_LAPTOP_REPORT.cmd**. Confirm the hardware prompt only on that laptop. This launches the Flask test client, checks three file hashes, scores, proxy probabilities, upper tails and decisions, sends invalid inputs, tests the three external images and records the first of 15 timed predictions after three warm-ups. The script writes evidence/laptop.json and A00099608_Milestone3_Laptop.pdf. It does not change the measured workspace file. The report uses the browser screenshots captured during the original application run. Keep the shipped models, evidence and photos together. A changed detector requires fresh screenshots, captions and interpretation. For a GitHub link inside the PDF, put the full https://github.com/owner/repo URL in a single line of github_url.txt in this folder before generating the report.

The notebook tests use private_probes/*.png from the validation partition. They are distributed only with the private working copy and are excluded from Git. To recover them from a source-only clone use the export notebook in an isolated folder and its matching model files and references together. For a quick independent check from a clean clone, no MVTec files are required:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

In a clean Git clone without the private probes, verify.py instead compares the three included photographs with evidence/external_reference.json from the last notebook cell and writes evidence/public_run.json. This complementary check covers three flagged predictions. The laptop report specifically needs the private package for Table 2.

To rerun all checks in the full package without writing a laptop report, use `python verify.py` with the virtual environment active. This replaces evidence/run.json with a new benchmark. The stored JSON files include raw timings, model fingerprint and environment versions.

## Linux x86-64

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python app.py
```

Run `.venv/bin/python laptop.py` on a Linux laptop using the full package. The pinned CPU wheels target Windows and Linux x86-64. An Apple Silicon environment requires different PyTorch wheels.

## Export and provenance

The original Colab checkpoint archive was unavailable. The executed notebooks/M3_Export.ipynb rebuilds the selected frozen configuration with the Milestone 2 functions, rather than using a new classifier. Its outputs came from local CPU execution. To repeat on Colab, run all cells on a fresh CPU runtime. Allow internet for three checksum-verified training files and ImageNet weights, plus about 3 GB of working space. The notebook uses the Colab scientific stack including pandas, pyarrow, torch, torchvision and scikit-learn. It downloads M3_Model_Export.zip. Keep exports separate from the delivered model unless deliberately rebuilding. The notebook saves the local backbone, selected channels, banks, calibration scores, thresholds, decision labels, proxy counts and SHA-256 hashes. It never requests the official test images.

I kept the 572/121/126 split, seed 42, 160-pixel RGB input, ImageNet normalisation, 32 selected layer 2/3 features, 3-by-3 pooling, 4,096 candidates, 768-vector greedy coreset and maximum nearest-patch distance. The refit reproduced 0.9553 macro image AUROC on 126 normal and 126 synthetically altered validation images. It matched all three published notebook thresholds to four decimals. One-class fitting remains normal-only. The 95th percentile of a separate category-specific normal calibration set defines the flag cutoff. A value equal to the cutoff remains Normal.

## Interpreting the interface

The distance is an unbounded anomaly score. Normal tail is the fraction of calibration normals scoring at least that high. Zero means no such observations were in this finite set. A per-image heatmap highlights relative differences and always has a warmest patch.

The reference probability p_proxy is the empirical fraction of altered inputs for the same category and predicted label in the paired synthetic validation set. Proxy confidence equals p_proxy for a flag and 1 minus p_proxy for a normal decision. These lookup rates give historical group performance, not an individual calibrated probability of a real defect. They depend on a 50% synthetic prevalence and reuse data used for model selection. This is a display-only extension to Milestone 2. The score, calibration and decision are unchanged. Identical group rates alone would be a weak parity check, so verify.py also compares raw model distances, normal tails and labels to three decimals using independently executed notebook inference.

All three parity probes yielded Normal, including a missed synthetic capsule anomaly. Try private_probes/capsule.png with Capsule selected to demonstrate the failure. On each of the three unrelated external photos the app returned Possible anomaly. Their true status is unknown. Background, orientation and product differences may explain the flags. No real-defect test accuracy is claimed.

## Source and licence information

- The training data and private validation probes originate from [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) by MVTec Software GmbH, [Bergmann et al.](https://doi.org/10.1007/s11263-020-01400-4), supplied through the [TheoM55 training mirror](https://huggingface.co/datasets/TheoM55/mvtec_all_objects_split). The three resized probes and capsule alteration are subject to [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Academic, non-commercial use. Neither the full dataset nor official test observations are packaged.
- Model design follows [Roth et al., CVPR 2022](https://arxiv.org/abs/2106.08265) with reduced dimensions, a limited candidate pool and no score reweighting. Feature extraction uses [TorchVision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) ImageNet-1K V1 weights, truncated after layer 3. The architecture comes from [TorchVision](https://github.com/pytorch/vision/blob/v0.23.0/LICENSE). Check weight and data terms before reuse beyond coursework.
- External photographs in examples/ are original, unmodified downloads. [Close view of a bottle](https://commons.wikimedia.org/wiki/File:Close_view_of_a_bottle.jpg) by Jessephu, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). [Kapsel beredningsform](https://commons.wikimedia.org/wiki/File:Kapsel_beredningsform.jpg) by Ola Rönnerup, copyrighted free use. [Single hazelnut](https://commons.wikimedia.org/wiki/File:Single_hazelnut.jpg) by Horst Frank, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The screenshots show resized images and false-colour overlays. The hazelnut adaptation retains CC BY-SA 4.0.

## Repository and academic use

Keep .gitignore in place and do not force-add ignored files. Use the tracked source files and model files only. Never upload your full working ZIP, virtual environment, private probes or dataset. Provide the module team access to the repository. Keep the actual AI assistance with code, refitting, tests and report drafting in your declaration, following the module guidance.
