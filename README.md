# SurfaceGuard AI

Streamlit app for industrial surface defect segmentation (4 defect classes).

**Model:** Ensemble of two U-Net style SurfaceNets (EfficientNet-B0 + ResNet34 encoders),
4-way flip TTA, per-class calibrated thresholds. Validation score 0.747.

## Folder layout

```
surfaceguard-app/
├── app.py
├── model.py
├── requirements.txt
├── .gitattributes
└── models/
    ├── efficientnet_b0_best.pth
    ├── resnet34_best.pth
    └── experiment3_calibration.pth
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

`resnet34_best.pth` is about 100 MB, which is too big for GitHub's website upload (25 MB limit),
so push with Git LFS from the command line:

```bash
git lfs install
git init
git lfs track "*.pth"
git add .
git commit -m "SurfaceGuard AI app"
git branch -M main
git remote add origin https://github.com/<your-username>/surfaceguard-app.git
git push -u origin main
```

Then on https://share.streamlit.io: **Create app → Deploy a public app from GitHub**,
pick the repo, branch `main`, main file `app.py`. In **Advanced settings** choose Python 3.12.
