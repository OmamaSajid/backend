# IrisAuth — Real-World Iris Recognition Web App

## Setup in 3 steps

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Put your gallery file here
Copy `iris_gallery_fixed.pkl` (downloaded from Colab) into this folder:
```
iris_app/
├── app.py
├── iris_gallery_fixed.pkl   ← put it here
├── templates/
│   └── index.html
└── requirements.txt
```

### 3. Run the app
```bash
python app.py
```
Then open **http://localhost:5000** in your browser.

---

## How to download gallery from Colab
At the end of your Colab notebook, add:
```python
from google.colab import files
files.download('iris_gallery_fixed.pkl')
```
Or find it in the Files panel (📁) on the left side of Colab.

---

## Features

### Login (Verify)
- Upload **1 iris image**
- System returns: identity name + confidence score
- Shows ✓ VERIFIED or ✗ ACCESS DENIED

### Register (Enroll)
- Enter a Person ID (e.g. `John_Doe` or `USER_042`)
- Upload **2–4 iris images** (more = better accuracy)
- New person is added to gallery and **saved permanently** to the `.pkl` file

---

## How it works
- Feature extraction: **ResNet50** (ImageNet weights, pooling=avg)
- Matching: **Cosine similarity** (threshold 0.72) + **Weibull EVT** fallback
- Open-set: returns "unknown" for persons not in gallery

---

## Troubleshooting
| Problem | Fix |
|---|---|
| `FileNotFoundError: iris_gallery_fixed.pkl` | Copy the .pkl file into iris_app/ |
| Slow first request | Normal — ResNet50 loads once on startup |
| Port already in use | Change port in app.py: `app.run(port=5001)` |
