<div align="center">

<br/>

```
 ██╗  ██╗██╗   ██╗██████╗ ███████╗██████╗ ██╗ ██████╗ ███╗   ██╗
 ██║  ██║╚██╗ ██╔╝██╔══██╗██╔════╝██╔══██╗██║██╔═══██╗████╗  ██║
 ███████║ ╚████╔╝ ██████╔╝█████╗  ██████╔╝██║██║   ██║██╔██╗ ██║
 ██╔══██║  ╚██╔╝  ██╔═══╝ ██╔══╝  ██╔══██╗██║██║   ██║██║╚██╗██║
 ██║  ██║   ██║   ██║     ███████╗██║  ██║██║╚██████╔╝██║ ╚████║
 ╚═╝  ╚═╝   ╚═╝   ╚═╝     ╚══════╝╚═╝  ╚═╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝
```

### *Hunting Worlds Beyond Our Solar System*

**NASA Space Apps Challenge · Exoplanet Detection · ML + Full-Stack**

---

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black)

</div>

---

## What is Hyperion?

**Hyperion** is an end-to-end exoplanet detection system built for the **NASA Space Apps Challenge**. It ingests real light curve data from NASA's Kepler and TESS missions, processes it through a deep learning pipeline, and surfaces candidate planets through an interactive dashboard.

The system classifies planetary candidates as **CONFIRMED** exoplanets or **FALSE POSITIVES** by analyzing the characteristic dips in stellar brightness that occur when a planet transits in front of its host star — a method known as the **Transit Method**.

> "We are not alone. We just haven't confirmed it yet."

---

## How It Works

```
  NASA Kepler / TESS Catalogs
           │
           ▼
  ┌─────────────────────┐
  │   Data Pipeline     │  ← Light curve download via lightkurve
  │   Preprocessing     │  ← Detrending + outlier removal
  │   View Generation   │  ← Local view (201 bins) + Global view (1001 bins)
  └─────────┬───────────┘
            │
            ▼
  ┌─────────────────────┐
  │   Deep Learning     │  ← TensorFlow/Keras model (30 epochs, batch=32)
  │   Classification    │  ← Binary: CONFIRMED vs FALSE POSITIVE
  │   Model Training    │
  └─────────┬───────────┘
            │
            ▼
  ┌─────────────────────┐         ┌──────────────────────┐
  │   FastAPI Backend   │ ◄──────► │   React + Vite UI    │
  │   SQLite Database   │         │   Candidate Table    │
  │   REST API          │         │   Detail Modals      │
  └─────────────────────┘         └──────────────────────┘
            │
            ▼
  ┌─────────────────────┐
  │  Streamlit Dashboard│  ← Interactive exploration + Plotly charts
  └─────────────────────┘
```

---

## Features

| Feature | Description |
|---|---|
| 🌌 **Dual-Mission Data** | Ingests both Kepler (KOI) and TESS (TOI) catalogs |
| 🔭 **Light Curve Processing** | Automatic download, detrending, and phase-folding |
| 🤖 **ML Classification** | TensorFlow model trained on confirmed planets and false positives |
| 📊 **Streamlit Dashboard** | Real-time interactive exploration of exoplanet candidates |
| ⚡ **FastAPI Backend** | REST endpoints for candidates list and probability prediction |
| ⚛️ **React Frontend** | Modern UI scaffold with table view and candidate detail modal |
| 🗄️ **SQLite Database** | Persistent local storage for processed candidates |

---

## Project Structure

```
Hackathon-Mundial/
│
├── app/                        # Streamlit dashboard application
├── backend/
│   └── api.py                  # FastAPI server (candidates + prediction endpoints)
├── data/
│   ├── kepler_koi.csv          # Kepler Objects of Interest catalog
│   └── tess_toi.csv            # TESS Objects of Interest catalog
├── data_pipeline/
│   └── preprocessor.py         # Light curve detrending and view generation
├── database/
│   └── hyperion.db             # SQLite database
├── frontend/                   # React + Vite frontend
├── modeling/                   # Model training scripts
├── models/
│   └── hyperion_model.h5       # Saved TensorFlow model
│
├── config.py                   # Global configuration and paths
├── create_training_dataset_v2.py  # Dataset generation pipeline
├── requirements.txt            # Python dependencies
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js 18+
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/Beretta489/Hackathon-Mundial.git
cd Hackathon-Mundial
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
pip install fastapi uvicorn
```

### 3. Run the Backend (FastAPI)

```bash
python -m uvicorn backend.api:app --reload --port 8000
```

The API will be available at `http://localhost:8000`.

| Endpoint | Description |
|---|---|
| `GET /api/candidates` | Returns all exoplanet candidates from the database |
| `POST /api/predict_exoplanet_probability` | Returns ML-based classification probability |

### 4. Run the Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

The UI will be available at `http://localhost:5173`.

### 5. Run the Streamlit Dashboard

```bash
streamlit run app/dashboard.py
```

---

## Training the Model

To regenerate the training dataset from NASA catalogs:

```bash
python create_training_dataset_v2.py
```

This script will:
1. Load and merge the Kepler KOI and TESS TOI catalogs
2. Filter for `CONFIRMED` and `FALSE POSITIVE` dispositions
3. Download light curves via `lightkurve`
4. Generate **local view** (201 bins) and **global view** (1001 bins) for each target
5. Save the compressed dataset to `data/training_dataset.npz`

Then train the model:

```bash
python modeling/train.py
```

Training config (defined in `config.py`):
- **Epochs:** 30
- **Batch size:** 32
- **Classes:** 2 (CONFIRMED=1, FALSE POSITIVE=0)
- **Output:** `models/hyperion_model.h5`

---

## The Science Behind It

### Transit Photometry

Hyperion relies on the same technique used by NASA's Kepler Space Telescope: when an exoplanet passes in front of its host star, it causes a measurable dip in the star's brightness. By analyzing these periodic dips in a star's **light curve**, we can infer the existence, size, and orbital period of a planet.

### Dual-View Architecture

Inspired by NASA's AstroNet paper, Hyperion generates two complementary representations for each candidate:

- **Local View** (201 bins): Zoomed in around the transit event — captures the transit shape precisely.
- **Global View** (1001 bins): Full orbital period — provides context about the star's overall variability.

Both views are fed into the neural network for classification.

### Data Sources

| Source | Mission | Catalog |
|---|---|---|
| [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) | Kepler | Kepler Objects of Interest (KOI) |
| [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) | TESS | TESS Objects of Interest (TOI) |

---

## Tech Stack

**Backend & ML**
- `Python 3.10+`
- `TensorFlow` — deep learning model
- `lightkurve` — NASA light curve download and processing
- `scikit-learn` — data preprocessing utilities
- `pandas` / `numpy` — data manipulation
- `FastAPI` + `uvicorn` — REST API server
- `Streamlit` + `Plotly` — interactive dashboard

**Frontend**
- `React` + `TypeScript`
- `Vite` — build tooling

**Storage**
- `SQLite` — candidate database

---

## Team

Built during the **NASA Space Apps Challenge** — a global hackathon bringing together engineers, scientists, and designers to solve real space exploration challenges using NASA open data.

---

## License

This project is open source and available under the [MIT License](LICENSE).

---

<div align="center">

*Made with ☕ and curiosity somewhere in the universe.*

**[NASA Space Apps Challenge](https://www.spaceappschallenge.org/) · Open Data · Open Science**

</div>
