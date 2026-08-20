# Age & Gender Prediction

A professional, deep-learning based **Age & Gender Prediction** mini project built with **Python (OpenCV DNN)**, a **Tkinter desktop GUI**, and an optional **Flask + HTML/CSS/JS web app**. Pre-trained Caffe models are already included — nothing extra to download.

---

## Features

- **Face detection** using a ResNet-10 SSD model
- **Gender prediction** (Male / Female) with confidence score
- **Age range prediction** (8 brackets, e.g. `(25-32)`) with confidence score
- Three ways to run it:
  1. **Desktop GUI** (Tkinter) — upload an image or use your live webcam
  2. **Web app** (Flask + HTML/CSS/JS) — drag-and-drop an image in the browser
  3. **CLI** — quick terminal-based analysis, great for scripting/demos
- Every detection is logged to `history/detection_history.csv`
- Annotated results are saved to `outputs/`
- Clean, modular, documented codebase — easy to explain in a viva/demo

---

## Project Structure

```
AgeGenderPrediction/
├── core/
│   ├── detector.py        # Age/Gender/Face detection engine (OpenCV DNN)
│   └── visualize.py       # Drawing + CSV history logging
├── gui/
│   └── app.py             # Tkinter desktop application
├── web/
│   ├── server.py          # Flask backend (API)
│   ├── templates/index.html
│   └── static/ (style.css, script.js)
├── models/                 # Pre-trained Caffe models (included)
├── sample_images/          # A ready-to-use test image
├── outputs/                 # Annotated results get saved here
├── history/                 # detection_history.csv gets created here
├── run_gui.py               # Entry point: desktop app
├── run_web.py                # Entry point: web app
├── run_cli.py                 # Entry point: command line
└── requirements.txt
```

---

## Setup Instructions (VS Code)

### 1. Extract the project
Unzip `AgeGenderPrediction.zip` and open the folder in VS Code:
```
File → Open Folder... → select AgeGenderPrediction
```

### 2. Open a terminal in VS Code
```
Terminal → New Terminal
```

### 3. (Recommended) Create a virtual environment
```bash
python -m venv venv
```
Activate it:
- **Windows:** `venv\Scripts\activate`
- **macOS/Linux:** `source venv/bin/activate`

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the project

**Option A — Desktop GUI (recommended for demos):**
```bash
python run_gui.py
```
Click **Upload Image** and select `sample_images/sample_face.jpg`, or click **Start Webcam** for live detection.

**Option B — Web app:**
```bash
python run_web.py
```
Then open **http://127.0.0.1:5000** in your browser and drop in an image.

**Option C — Command line:**
```bash
python run_cli.py --image sample_images/sample_face.jpg
python run_cli.py --webcam
```

> If VS Code shows a Python interpreter selector popup, choose the `venv` interpreter you just created (bottom-right corner of VS Code, or `Ctrl+Shift+P → Python: Select Interpreter`).

---

## How It Works (for your report/viva)

1. **Face Detection** — a ResNet-10 SSD Caffe model locates every face in the frame and returns bounding boxes.
2. **Preprocessing** — each face crop is resized to 227×227 and mean-normalized (`blobFromImage`), matching what the age/gender networks were trained on.
3. **Gender & Age Inference** — two separate CNNs (Levi & Hassner architecture) each output a probability distribution; the class with the highest probability is chosen along with its confidence score.
4. **Visualization** — bounding boxes and labels are drawn with OpenCV; results are also logged to CSV for a running history.

**Age brackets used:** `(0-2)`, `(4-6)`, `(8-12)`, `(15-20)`, `(25-32)`, `(38-43)`, `(48-53)`, `(60-100)`

---

## Tech Stack

| Layer            | Technology            |
|-------------------|------------------------|
| Detection engine  | Python, OpenCV DNN (Caffe models) |
| Desktop GUI       | Python, Tkinter, Pillow |
| Web backend       | Python, Flask |
| Web frontend      | HTML5, CSS3, JavaScript |
| Data logging      | CSV |

---

## Notes

- Webcam mode requires a physical webcam and camera permission on your OS.
- All processing runs **locally** — no internet connection or external API calls are needed once the project is set up.
- To reset your detection history, simply delete `history/detection_history.csv`.

---

## Possible Extensions (for bonus marks)

- Swap in a more modern age/gender CNN (e.g., a fine-tuned ResNet) for better accuracy
- Add emotion detection alongside age/gender
- Deploy the Flask app with Docker
- Add authentication + a database (instead of CSV) for multi-user history
