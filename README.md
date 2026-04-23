# Phytomaps

Web app for strawberry detection from uploaded images.

This repository includes a trained YOLO model, so a new user can clone the repo, install dependencies, run the app, and start detection immediately.

## Included In Repo
- `app.py` - Flask backend + YOLO inference
- `templates/index.html` - Upload UI and detection results page
- `models/best.pt` - Trained detection model (included)
- `requirements.txt` - Python dependencies

## Quick Start
### 1. Clone
```bash
git clone https://github.com/madarauchiha-095/phytomaps.git
cd phytomaps
```

### 2. Create Virtual Environment
Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run App
```bash
python app.py
```

Open in browser:
- `http://127.0.0.1:5000`

## How To Use
1. Upload an image from the UI.
2. Keep model path as default (`models/best.pt`) unless you want another model.
3. Adjust confidence threshold if needed.
4. Click `Run Detection`.

You will see:
- Annotated image with bounding boxes
- Total detections
- Class-wise detection counts

## Notes
- Max upload size is 10 MB per image.
- Large training artifacts and datasets are intentionally ignored by git.

## Project Structure
```text
phytomaps/
  app.py
  requirements.txt
  models/
    best.pt
  templates/
    index.html
```

## Troubleshooting
- If model path error appears, verify `models/best.pt` exists.
- If dependency install fails, confirm Python 3.10+ is installed and virtual environment is activated.
