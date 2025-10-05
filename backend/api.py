from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import sqlite3
from typing import List, Dict, Any
import os
from config import DB_FILE
import random
from datetime import datetime
import tensorflow as tf
import numpy as np
from config import MODEL_SAVE_PATH, TRAINING_DATASET_FILE, LOCAL_VIEW_BINS, GLOBAL_VIEW_BINS
# preprocessor to build views from time-series
try:
    from data_pipeline.preprocessor import create_views
except Exception:
    create_views = None


app = FastAPI(title="Hyperion API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def query_db(query: str) -> List[Dict[str, Any]]:
    if not os.path.exists(DB_FILE):
        raise FileNotFoundError("Database file not found")
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute(query)
    rows = cur.fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get('/api/candidates')
def get_candidates(limit: int = 1000, tic_id: str = None):
    try:
        # Normalize o TIC ID se fornecido
        where_clause = ""
        params = [limit]
        if tic_id:
            normalized = str(tic_id).strip().upper()
            if not normalized.startswith('TIC'):
                normalized = f'TIC {normalized}'
            where_clause = "WHERE s.tic_id = ?"
            params = [normalized, limit]
        # Join stars, candidates, predictions (if present) and return a flattened list
        query = """
        SELECT
            s.tic_id as tic_id,
            s.status as status,
            s.last_processed as last_processed,
            c.id as candidate_id,
            c.period as period,
            c.duration as duration,
            c.depth as depth,
            c.snr as snr,
            c.sde as sde,
            p.id as prediction_id,
            p.model_version as model_version,
            p.vet_score as confidence,
            p.predicted_class as predicted_class,
            p.fp_score as fp_score,
            p.cp_score as cp_score,
            p.prediction_timestamp as prediction_timestamp
        FROM stars s
        LEFT JOIN candidates c ON s.id = c.star_id
        LEFT JOIN predictions p ON c.id = p.candidate_id
        {} 
        ORDER BY s.last_processed DESC
        LIMIT ?
        """.format(where_clause)
        if not os.path.exists(DB_FILE):
            return {"data": []}
        conn = sqlite3.connect(DB_FILE)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(query, (limit,))
        rows = cur.fetchall()
        conn.close()
        return {"data": [dict(r) for r in rows]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/api/predict_exoplanet_probability')
def predict_probability(payload: Dict[str, float]):
    # Placeholder: return a mock probability between 0 and 1 based on simple linear function
    try:
        # Use available numeric features to build a pseudo-score
        vals = [v for v in payload.values() if isinstance(v, (int, float))]
        if not vals:
            prob = random.random()
        else:
            s = sum(vals)
            prob = 1 / (1 + 2.71828 ** (-0.01 * (s - len(vals) * 10)))
            prob = max(0.0, min(1.0, prob))
        return {"probability": prob}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/api/process_target')
def process_target(tic_id: str):
    """Create a mock candidate and prediction for the given TIC ID.
    This is a helper endpoint to populate the DB when no full pipeline is present.
    """
    try:
        conn = sqlite3.connect(DB_FILE)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        normalized = str(tic_id).strip().upper()
        if not normalized.startswith('TIC'):
            normalized = f'TIC {normalized}'

        # Ensure star exists
        cur.execute('SELECT id FROM stars WHERE tic_id = ?', (normalized,))
        row = cur.fetchone()
        if row is None:
            cur.execute('INSERT INTO stars (tic_id, status, last_processed) VALUES (?, ?, ?)', (normalized, 'Completed', datetime.now()))
            star_id = cur.lastrowid
        else:
            star_id = row['id']

        # Create a mock candidate
        period = round(random.uniform(0.5, 400), 4)
        t0 = datetime.now().timestamp()
        duration = round(random.uniform(0.5, 48.0), 3)
        depth = round(random.uniform(1e-5, 1e-2), 6)
        snr = round(random.uniform(5, 100), 2)
        sde = round(random.uniform(4, 50), 2)

        # Some databases may not have a created_at column; insert only existing columns
        cur.execute(
            'INSERT INTO candidates (star_id, period, t0, duration, depth, snr, sde) VALUES (?, ?, ?, ?, ?, ?, ?)',
            (star_id, period, t0, duration, depth, snr, sde)
        )
        candidate_id = cur.lastrowid

        # Create a mock prediction
        vet_score = round(random.random(), 4)
        fp_score = round(random.random(), 4)
        cp_score = round(1 - fp_score, 4)
        predicted_class = 'CANDIDATE' if cp_score > 0.5 else 'FALSE POSITIVE'

        cur.execute(
            'INSERT INTO predictions (candidate_id, model_version, fp_score, cp_score, vet_score, predicted_class, prediction_timestamp) VALUES (?, ?, ?, ?, ?, ?, ?)',
            (candidate_id, 'mock-1.0', fp_score, cp_score, vet_score, predicted_class, datetime.now())
        )

        # Update star status and last_processed
        cur.execute('UPDATE stars SET status = ?, last_processed = ? WHERE id = ?', ('Completed', datetime.now(), star_id))

        conn.commit()
        conn.close()

        return {"status": "ok", "star_id": star_id, "candidate_id": candidate_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _load_model_cached():
    # cache the loaded model on the module to avoid repeated loads
    if not hasattr(_load_model_cached, 'model'):
        if not os.path.exists(MODEL_SAVE_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_SAVE_PATH}")
        _load_model_cached.model = tf.keras.models.load_model(MODEL_SAVE_PATH)
    return _load_model_cached.model


def _prepare_inputs_from_dataset():
    # If a training dataset exists, use its mean samples as templates for local/global inputs
    if os.path.exists(TRAINING_DATASET_FILE):
        try:
            with np.load(TRAINING_DATASET_FILE) as data:
                X_local = data.get('X_local')
                X_global = data.get('X_global')
                if X_local is not None and X_global is not None:
                    # compute mean along samples axis
                    local_mean = np.mean(X_local, axis=0)
                    global_mean = np.mean(X_global, axis=0)
                    # ensure correct shape: (1, ...) and possibly add channel dim if needed
                    if local_mean.ndim == 1:
                        local_mean = np.expand_dims(local_mean, axis=0)
                    if global_mean.ndim == 1:
                        global_mean = np.expand_dims(global_mean, axis=0)
                    return local_mean, global_mean
        except Exception:
            pass
    return None, None


@app.post('/api/infer_candidate')
def infer_candidate(candidate_id: int):
    """Run the saved model on a candidate and store the prediction in the DB.
    The endpoint will attempt to construct model inputs from the training dataset mean if available.
    """
    try:
        # Load model
        model = _load_model_cached()

        # get candidate row
        conn = sqlite3.connect(DB_FILE)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute('SELECT * FROM candidates WHERE id = ?', (candidate_id,))
        cand = cur.fetchone()
        if cand is None:
            raise HTTPException(status_code=404, detail='Candidate not found')

        # First, attempt to fetch time-series via lightkurve and build views
        X_local, X_global = None, None
        try:
            if create_views is not None:
                # try to import lightkurve lazily
                try:
                    import lightkurve as lk
                except Exception:
                    lk = None

                # attempt to fetch by TIC if available on the candidate row
                tic = cand['star_id'] if 'star_id' in cand.keys() else None
                # if tic stored as text like 'TIC 123', remove prefix
                tic_text = None
                if tic is not None:
                    # retrieve tic_id from stars table
                    cur.execute('SELECT tic_id FROM stars WHERE id = ?', (cand['star_id'],))
                    trow = cur.fetchone()
                    if trow:
                        tic_text = trow['tic_id']

                if lk is not None and tic_text is not None:
                    try:
                        # extract numeric TIC
                        import re
                        m = re.search(r"(\d+)", tic_text)
                        if m:
                            tic_num = m.group(1)
                            # lightkurve search for TESS or Kepler by TIC is possible via MAST
                            search = lk.search_lightcurve(f"TIC {tic_num}")
                            if len(search) > 0:
                                lc_collection = search.download_all()
                                if lc_collection is not None:
                                    # concatenate time and flux
                                    lc = lc_collection.stitch().remove_nans()
                                    time = lc.time.value
                                    flux = lc.flux.value
                                    # build tce dict from candidate row
                                    tce = {
                                        'period': float(cand.get('period', 1.0) or 1.0),
                                        't0': float(cand.get('t0', time[0]) or time[0]),
                                        'duration': float(cand.get('duration', 0.1) or 0.1)
                                    }
                                    local_view, global_view = create_views(time, flux, tce, LOCAL_VIEW_BINS, GLOBAL_VIEW_BINS)
                                    X_local = np.expand_dims(local_view, axis=0).astype(np.float32)
                                    X_global = np.expand_dims(global_view, axis=0).astype(np.float32)
                    except Exception:
                        X_local, X_global = None, None

        except Exception:
            X_local, X_global = None, None

        # If still None, fallback to template mean or zero arrays
        if X_local is None or X_global is None:
            X_local, X_global = _prepare_inputs_from_dataset()
            if X_local is None or X_global is None:
                inputs = model.inputs
                def make_zero(inp):
                    shape = inp.shape.as_list()
                    shape = [1 if s is None else s for s in shape]
                    return np.zeros(shape, dtype=np.float32)
                X_local = make_zero(inputs[0])
                X_global = make_zero(inputs[1])
            else:
                if X_local.ndim == len(model.inputs[0].shape) - 1:
                    X_local = np.expand_dims(X_local, axis=0)
                if X_global.ndim == len(model.inputs[1].shape) - 1:
                    X_global = np.expand_dims(X_global, axis=0)

        # Optionally, we could inject candidate numeric features into the input templates here
        # For now we use the template inputs (mean) as proxy.

        preds = model.predict([X_local, X_global])
        # preds shape (1, num_classes)
        prob_planet = float(preds[0, 1]) if preds.shape[1] > 1 else float(preds[0, 0])
        prob_fp = 1.0 - prob_planet
        predicted_class = 'CANDIDATE' if prob_planet >= 0.5 else 'FALSE POSITIVE'

        # store prediction
        now = datetime.now()
        cur.execute('INSERT INTO predictions (candidate_id, model_version, fp_score, cp_score, vet_score, predicted_class, prediction_timestamp) VALUES (?, ?, ?, ?, ?, ?, ?)',
                    (candidate_id, os.path.basename(MODEL_SAVE_PATH), float(prob_fp), float(prob_planet), float(prob_planet), predicted_class, now))
        pred_id = cur.lastrowid

        # update star status to Completed
        cur.execute('UPDATE stars SET status = ?, last_processed = ? WHERE id = (SELECT star_id FROM candidates WHERE id = ?)', ('Completed', now, candidate_id))
        conn.commit()
        conn.close()

        return {"prediction_id": pred_id, "prob_planet": prob_planet, "prob_fp": prob_fp, "predicted_class": predicted_class}
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
