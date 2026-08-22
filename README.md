# Drone-Based Crop Monitoring

ML pipeline for detecting crop stress, weeds, and nutrient deficiencies from
drone/aerial imagery using segmentation + anomaly detection.

## Project Structure

```
crop-monitoring/
├── data/
│   ├── raw/            # put downloaded datasets here
│   └── processed/      # tiled/preprocessed patches land here
├── models/              # saved model checkpoints (.pth)
├── src/
│   ├── preprocessing.py     # Step 2: tiling, NDVI, augmentation
│   ├── dataset.py           # PyTorch Dataset classes
│   ├── unet_model.py        # Step 3: U-Net architecture
│   ├── train_segmentation.py# Step 3: train weed/stress segmentation
│   ├── anomaly_autoencoder.py # Step 4: autoencoder architecture
│   ├── train_anomaly.py     # Step 4: train anomaly detector
│   └── evaluate.py          # Step 6: IoU, Dice, ROC-AUC metrics
├── app/
│   └── dashboard.py         # Step 5: Streamlit visualization dashboard
├── notebooks/                # optional EDA notebooks
├── requirements.txt
└── README.md
```

## VS Code Setup (do this first)

1. **Open the folder in VS Code**
   ```
   code crop-monitoring
   ```

2. **Create a virtual environment** (open VS Code's integrated terminal: `` Ctrl+` ``)
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Mac/Linux:
   source venv/bin/activate
   ```

3. **Install the Python extension** in VS Code (search "Python" by Microsoft in
   Extensions, `Ctrl+Shift+X`), then select your `venv` interpreter:
   `Ctrl+Shift+P` → "Python: Select Interpreter" → choose `./venv/...`

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Download a dataset** into `data/raw/`. Recommended to start:
   - [Agriculture-Vision](https://www.agriculture-vision.com/) (weed/nutrient/drought labels)
   - [WeedMap](https://projects.asl.ethz.ch/datasets/doku.php?id=weedmap:remotesensing2018weedmap) (UAV weed segmentation)

   Each has its own download terms — you'll need to accept a license and
   download manually or via their provided scripts (can't be auto-fetched here).

## How to run each pipeline stage

Run these **in order**, each from the project root with your venv activated.

### Step 2 — Preprocessing
```bash
python src/preprocessing.py --input data/raw --output data/processed --tile-size 256
```

### Step 3 — Train segmentation baseline (U-Net)
```bash
python src/train_segmentation.py --data data/processed --epochs 30 --batch-size 8
```

### Step 4 — Train anomaly detector (autoencoder on healthy patches)
```bash
python src/train_anomaly.py --data data/processed --epochs 20
```

### Step 5 — Launch the dashboard
```bash
streamlit run app/dashboard.py
```

### Step 6 — Evaluate
```bash
python src/evaluate.py --model models/unet_best.pth --data data/processed
```

## Notes
- All scripts use `argparse` — run any with `-h` to see options.
- GPU is used automatically if `torch.cuda.is_available()`, else falls back to CPU.
- Placeholder/synthetic data generation is included in each script so you can
  test the pipeline end-to-end **before** your real dataset is ready.
