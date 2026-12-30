# Steel Defect Detection System

An AI-powered steel surface defect classification system using Deep Learning and Computer Vision.

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10.1-orange.svg)](https://www.tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B.svg)](https://streamlit.io/)

## Overview

The **Steel Defect Detection System** is a deep learning-based application designed to identify and classify defects on steel surfaces from uploaded images.

The system uses computer vision and deep learning techniques to automatically recognize different types of steel surface defects. It provides prediction results, confidence scores, class probability distributions and prediction history through a web-based interface.

Three deep learning approaches — CNN, ResNet50 and Vision Transformer (ViT) — were implemented and evaluated. ResNet50 was selected as the final model for the application based on the model comparison results.

## Key Features

- Steel surface defect classification into six categories.
- Deep learning-based image prediction using ResNet50.
- Image upload and preview.
- Prediction confidence score.
- Class-wise probability distribution.
- Interactive dashboard with prediction statistics.
- Prediction history management.
- Individual prediction details.
- REST API integration using FastAPI.
- SQLite database for storing prediction records.

## Defect Categories

The system identifies the following six types of steel surface defects:

| Defect | Description |
|---|---|
| Crazing | Fine cracks appearing on the steel surface. |
| Inclusion | Foreign materials or impurities within the steel. |
| Patches | Irregular patch-like surface defects. |
| Pitted Surface | Small holes or depressions on the surface. |
| Rolled-in Scale | Oxide scale pressed into the steel during rolling. |
| Scratches | Linear marks or scratches on the steel surface. |

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | Pillow, NumPy |
| Models | CNN, ResNet50, Vision Transformer |
| Backend | FastAPI |
| Frontend | Streamlit, CSS |
| Database | SQLite |
| API Communication | REST API, Requests |
| Development Tools | Jupyter Notebook, VS Code, Git, GitHub |

## Model Development

Three deep learning architectures were implemented and evaluated:

1. **CNN (Convolutional Neural Network)** – A custom CNN architecture developed for steel surface defect classification.
2. **ResNet50** – A pretrained residual network using transfer learning for feature extraction and classification.
3. **Vision Transformer (ViT)** – A transformer-based architecture that processes image patches to learn visual features.

### Model Selection

The models were evaluated using classification metrics and confusion matrices.

The evaluation included:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

**Final Selected Model: ResNet50**

ResNet50 was selected for the application based on the comparison results obtained during model evaluation.

## Application Screenshots

### 1. Dashboard

![Dashboard](documentation/screenshots/dashboard.png)

### 2. New Prediction

![New Prediction](documentation/screenshots/new_prediction.png)

### 3. Prediction Result

![Prediction Result](documentation/screenshots/prediction_result.png)

### 4. Prediction History

![Prediction History](documentation/screenshots/prediction_history.png)

### 5. Prediction Details

![Prediction Details](documentation/screenshots/prediction_details.png)

## System Architecture

The application follows a frontend-backend architecture.

**Workflow:**

1. User uploads a steel surface image through the Streamlit interface.
2. The frontend sends the image to the FastAPI backend.
3. The backend preprocesses the image into the required input format.
4. The ResNet50 model predicts the defect category.
5. The prediction and class probabilities are stored in SQLite.
6. The frontend displays the prediction result and confidence score.

## Project Structure

```text
Steel_Defect_Detection_System/
│
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── model.py
│   ├── preprocessing.py
│   └── database.py
│
├── frontend/
│   ├── app.py
│   └── style.css
│
├── models/
│   └── resnet50_defect_model.keras
│
├── notebooks/
│   ├── 01_Dataset_Preparation.ipynb
│   ├── 02_CNN_Implementation.ipynb
│   ├── 03_ResNet50_Implementation.ipynb
│   ├── 04_ViT_Implementation.ipynb
│   └── 05_Model_Comparison.ipynb
│
├── documentation/
│   ├── architecture_diagram/
│   └── screenshots/
│
├── database/
│   └── .gitkeep
│
├── uploads/
│   └── .gitkeep
│
├── .gitignore
├── README.md
├── requirements.txt
└── run_project.bat
```

## Dataset

This project uses the **NEU Surface Defect Database (NEU-DET)**.

Dataset information:
- 6 defect categories.
- 1,440 original training images.
- 360 official validation images.
- Original image dimensions: 200 × 200 pixels.
- Preprocessed image dimensions: 224 × 224 pixels.

The dataset was cleaned and preprocessed before model training.

The dataset is not included in this repository. Obtain it separately and follow its applicable usage and licensing terms.

## Installation and Execution

### Prerequisites

- Python 3.10
- Git
- Visual Studio Code
- Jupyter Notebook (for model development)

### 1. Clone the repository

```bash
git clone https://github.com/magesh1004/Steel-Defect-Detection-System.git
```

### 2. Navigate to the project directory

```bash
cd Steel-Defect-Detection-System
```

### 3. Create a virtual environment

```bash
py -3.10 -m venv .venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 6. Run the application

On Windows, execute:

```text
run_project.bat
```

Alternatively, start the backend and frontend separately.

**Terminal 1 – FastAPI Backend**

```bash
python -m uvicorn backend.main:app --reload
```

**Terminal 2 – Streamlit Frontend**

```bash
python -m streamlit run frontend/app.py
```

### 7. Access the application

| Service | URL |
|---|---|
| Streamlit Application | http://localhost:8501 |
| FastAPI Backend | http://127.0.0.1:8000 |
| FastAPI Swagger Documentation | http://127.0.0.1:8000/docs |

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Backend welcome message |
| GET | `/health` | Backend health check |
| POST | `/predict` | Predict steel surface defect |
| GET | `/history` | Retrieve prediction history |
| GET | `/history/{id}` | Retrieve a specific prediction |
| DELETE | `/history/{id}` | Delete a prediction record |

## Future Improvements

- Real-time steel surface defect detection.
- Object detection and defect localization.
- Model optimization for faster inference.
- Deployment using cloud infrastructure.
- Integration with industrial quality inspection systems.

## Author

**Magesh G**

B.Tech Information Technology

- GitHub: [@magesh1004](https://github.com/magesh1004)
- LinkedIn: [Connect with me](https://www.linkedin.com/in/magesh0410/)

---

If you find this project interesting, feel free to explore the repository and connect with me on LinkedIn.#   S t e e l - D e f e c t - D e t e c t i o n - S y s t e m  
 