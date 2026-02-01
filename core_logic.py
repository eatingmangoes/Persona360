import os
# --- 0. DEADLOCK PREVENTION ---
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYANNOTE_DATABASE_CONFIG"] = "/dev/null"

import warnings
import joblib
import numpy as np
import xgboost as xgb
import torch
import torch.nn as nn
import torch.nn.functional as F
import traceback
import sqlite3
import json
import cv2
import shutil
import base64
import secrets
import subprocess
import pandas as pd
import pickle
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from scipy.stats import skew, kurtosis
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Audio Analysis
import librosa
import parselmouth
import pyloudnorm as pyln
from pyannote.audio import Pipeline

# Multimodal Video
from transformers import CLIPProcessor, CLIPVisionModel

# --- CONFIGURATION ---
warnings.filterwarnings("ignore")
DB_FILE = "results_history.db"
BACKUP_DIR = "models_backup"
MAX_WORKERS = 1 
executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
gpu_lock = threading.Lock() 

# --- MODES ---
MODE_AUDIO = "audio"
MODE_VIDEO = "video"
MODE_MULTIMODAL = "multimodal"

# --- PATHS ---
PF16_MODEL_DIR = '16pf_regressors_sessions_v5_optimized'
PF16_SCALER_FILE = 'scaler_sessions_v5_optimized.joblib'
SCRIPT_MODEL_FILE = 'script_detection_classifier.json'
SCRIPT_SCALER_FILE = 'scaler_script_detection.joblib'

# Video / Multimodal Models
VIDEO_ATTN_MODEL = 'best_attention_model.pth'
MULTIMODAL_MODEL_FILE = 'best_multimodal_pca.pth'
MULTIMODAL_STATS_FILE = 'norm_stats_pca.pt'
PCA_VIDEO_FILE = 'pca_video_model.pkl'
PCA_AUDIO_FILE = 'pca_audio_model.pkl'

# VLM Backbone
CLIP_MODEL_NAME = 'openai/clip-vit-base-patch32'
if os.path.exists('./clip_model'): CLIP_MODEL_NAME = './clip_model'

HUGGINGFACE_TOKEN = "put_your_hf_token" 
SR = 16000

# --- CONSTANTS ---
TRAIT_ANCHORS = { 
    'A': {'low': "Cool, stiff, reserved", 'high': "Warm, outgoing, kindly"}, 
    'B': {'low': "Concrete thinking", 'high': "Abstract thinking"}, 
    'C': {'low': "Reactive, emotional", 'high': "Emotionally stable, calm"}, 
    'E': {'low': "Submissive, humble", 'high': "Dominant, assertive"}, 
    'F': {'low': "Sober, restrained", 'high': "Enthusiastic, spontaneous"}, 
    'G': {'low': "Expedient, non-conforming", 'high': "Conscientious, rule-bound"}, 
    'H': {'low': "Shy, threat-sensitive", 'high': "Bold, venturesome"}, 
    'I': {'low': "Tough minded", 'high': "Tender minded, sensitive"}, 
    'L': {'low': "Trusting, accepting", 'high': "Suspicious, skeptical"}, 
    'M': {'low': "Practical, grounded", 'high': "Imaginative, absent-minded"}, 
    'N': {'low': "Forthright, genuine", 'high': "Shrewd, polished"}, 
    'O': {'low': "Self-assured, secure", 'high': "Apprehensive, anxious"}, 
    'Q1': {'low': "Traditional, conservative", 'high': "Open to change, experimenting"}, 
    'Q2': {'low': "Group-oriented", 'high': "Self-reliant, solitary"}, 
    'Q3': {'low': "Undisciplined", 'high': "Socially precise, compulsive"}, 
    'Q4': {'low': "Relaxed, tranquil", 'high': "Tense, high energy"} 
}

DEFAULT_TRAIT_MAP = { 
    'A': 'Assessor', 'B': 'Assessor', 'C': 'Assessor', 'E': 'Assessor', 
    'F': 'Assessor', 'G': 'Assessor', 'H': 'Assessor', 'I': 'Assessor', 
    'L': 'Assessor', 'M': 'Latent', 'N': 'Self', 'O': 'Self', 
    'Q1': 'Self', 'Q2': 'Assessor', 'Q3': 'Assessor', 'Q4': 'Self' 
}

MODEL_CONFIGS = { 
    "Assessor": "16pf_regressors_sessions_v5_optimized", 
    "Self": "16pf_regressors_sessions_v5_optimized_self", 
    "Latent": "16pf_regressors_sessions_v5_optimized_latent" 
}
ALL_TRAITS = sorted(list(DEFAULT_TRAIT_MAP.keys()))

DEFINITIVE_FEATURE_NAMES = sorted([
    'age', 'gender_encoded', 'speaking_proportion', 'f0_mean', 'f0_std', 'f0_slope', 
    'loudness_lufs', 'rms_energy_std', 'mean_pause_duration', 'pause_frequency', 'balance',
    'spectral_centroid_mean', 'spectral_centroid_std', 'spectral_bandwidth_mean', 'spectral_bandwidth_std',
    'spectral_flatness_mean', 'spectral_flatness_std', 'f1_mean', 'f1_std', 'f2_mean', 'f2_std', 
    'f3_mean', 'f3_std', 'f4_mean', 'f4_std'
] + [f'mfcc_{i+1}_{stat}' for i in range(20) for stat in ['mean', 'std']] 
  + [f'spectral_contrast_{i+1}_{stat}' for i in range(7) for stat in ['mean', 'std']])

# --- GLOBALS ---
pf16_models = {k: {} for k in MODEL_CONFIGS.keys()}
pf16_scaler = None
script_model = None; script_scaler = None
diar_pipeline = None

# Multimodal
clip_processor = None; clip_model = None; video_predictor = None;
mm_model = None; mm_stats = {}; pca_video = None; pca_audio = None;

device = None

# --- CLASSES ---
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64)): return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)): return float(obj)
        elif isinstance(obj, (np.ndarray,)): return obj.tolist()
        return json.JSONEncoder.default(self, obj)

class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn_weights = nn.Linear(hidden_dim, 1)
    def forward(self, lstm_outputs):
        scores = self.attn_weights(lstm_outputs); alpha = F.softmax(scores, dim=1)
        return torch.sum(lstm_outputs * alpha, dim=1)

class PersonalityAttentionNet(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=128, output_dim=16):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=2, batch_first=True, dropout=0.3, bidirectional=True)
        self.attention = AttentionLayer(hidden_dim * 2)
        self.head = nn.Sequential(nn.Linear(hidden_dim * 2, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, output_dim), nn.Sigmoid())
    def forward(self, x):
        lstm_out, _ = self.lstm(x); context = self.attention(lstm_out)
        return self.head(context) * 10.0

class MultimodalNet(nn.Module):
    def __init__(self, video_dim, audio_dim, hidden_dim=64, output_dim=16):
        super().__init__()
        self.video_lstm = nn.LSTM(input_size=video_dim, hidden_size=hidden_dim, num_layers=2, batch_first=True, dropout=0.3, bidirectional=True)
        self.video_attn = AttentionLayer(hidden_dim * 2)
        self.audio_net = nn.Sequential(nn.Linear(audio_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(0.3))
        fusion_dim = (hidden_dim * 2) + hidden_dim
        self.head = nn.Sequential(nn.Linear(fusion_dim, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, output_dim), nn.Sigmoid())
    def forward(self, video_x, audio_x):
        lstm_out, _ = self.video_lstm(video_x)
        vid_context = self.video_attn(lstm_out)
        aud_context = self.audio_net(audio_x)
        fused = torch.cat((vid_context, aud_context), dim=1)
        return self.head(fused) * 10.0

# --- DATABASE ---
def init_db():
    conn = sqlite3.connect(DB_FILE, timeout=30); c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS analysis_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, status TEXT, username TEXT, filename TEXT, mode TEXT, source TEXT, 
        age INTEGER, gender TEXT, rns_prob REAL, final_scores_json TEXT, full_details_json TEXT, features_json TEXT,
        corrected_scores_json TEXT, source_overrides_json TEXT, is_verified INTEGER DEFAULT 0, corrected_rns REAL DEFAULT NULL
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS system_config (key TEXT PRIMARY KEY, value TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS system_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, event TEXT, details TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS api_keys (id INTEGER PRIMARY KEY AUTOINCREMENT, key_value TEXT UNIQUE, owner_name TEXT, created_at TEXT, is_active INTEGER DEFAULT 1)''')
    
    cols = [('source', 'TEXT'), ('features_json', 'TEXT'), ('corrected_scores_json', 'TEXT'), ('source_overrides_json', 'TEXT'), ('is_verified', 'INTEGER DEFAULT 0'), ('corrected_rns', 'REAL DEFAULT NULL')]
    for col, typ in cols:
        try: c.execute(f'SELECT {col} FROM analysis_history LIMIT 1')
        except: c.execute(f'ALTER TABLE analysis_history ADD COLUMN {col} {typ}')
    conn.commit(); conn.close()

# --- API KEY MANAGEMENT ---
def create_api_key(owner_name):
    key = "sk_" + secrets.token_hex(16)
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("INSERT INTO api_keys (key_value, owner_name, created_at) VALUES (?, ?, ?)", (key, owner_name, ts))
    conn.commit(); conn.close()
    return key

def get_api_keys():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM api_keys ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return [{k: row[k] for k in row.keys()} for row in rows]

def revoke_api_key(key_id):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("UPDATE api_keys SET is_active=0 WHERE id=?", (key_id,))
    conn.commit(); conn.close()

def validate_api_key(key):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT owner_name FROM api_keys WHERE key_value=? AND is_active=1", (key,))
    row = c.fetchone()
    conn.close()
    return row[0] if row else None

# --- LOGGING ---
def log_system_event(event, details):
    conn = sqlite3.connect(DB_FILE, timeout=30)
    c = conn.cursor()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("INSERT INTO system_logs (timestamp, event, details) VALUES (?, ?, ?)", (ts, event, details))
    conn.commit(); conn.close()

def get_system_logs(limit=5):
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM system_logs ORDER BY id DESC LIMIT ?", (limit,))
    rows = c.fetchall()
    conn.close()
    return [{k: row[k] for k in row.keys()} for row in rows]

# --- CONFIG MANAGEMENT ---
def get_trait_map():
    conn = sqlite3.connect(DB_FILE, timeout=30)
    c = conn.cursor()
    c.execute("SELECT value FROM system_config WHERE key='trait_map'")
    row = c.fetchone()
    conn.close()
    if row: return json.loads(row[0])
    return DEFAULT_TRAIT_MAP.copy()

def update_trait_map(new_map):
    conn = sqlite3.connect(DB_FILE, timeout=30)
    c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO system_config (key, value) VALUES ('trait_map', ?)", (json.dumps(new_map),))
    conn.commit(); conn.close()

# --- DB CRUD OPERATIONS ---
def create_record(username, filename, mode, source, age, gender):
    conn = sqlite3.connect(DB_FILE, timeout=30)
    c = conn.cursor()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute('''
        INSERT INTO analysis_history (timestamp, status, username, filename, mode, source, age, gender, rns_prob, final_scores_json, full_details_json, features_json) 
        VALUES (?, "Processing", ?, ?, ?, ?, ?, ?, 0.0, "{}", "{}", "{}")
    ''', (ts, username, filename, mode, source, age, gender))
    rid = c.lastrowid
    conn.commit(); conn.close()
    return rid

def update_success(record_id, rns_prob, final_scores, full_details, features):
    conn = sqlite3.connect(DB_FILE, timeout=30)
    c = conn.cursor()
    c.execute('''
        UPDATE analysis_history 
        SET status="Completed", rns_prob=?, final_scores_json=?, full_details_json=?, features_json=? 
        WHERE id=?
    ''', (rns_prob, json.dumps(final_scores, cls=NumpyEncoder), json.dumps(full_details, cls=NumpyEncoder), json.dumps(features, cls=NumpyEncoder), record_id))
    conn.commit(); conn.close()

def update_failure(record_id, error_msg):
    conn = sqlite3.connect(DB_FILE, timeout=30)
    c = conn.cursor()
    c.execute('UPDATE analysis_history SET status="Failed", full_details_json=? WHERE id=?', (json.dumps({'error': error_msg}), record_id))
    conn.commit(); conn.close()

def save_human_correction(record_id, corrected_scores, source_overrides, corrected_rns):
    conn = sqlite3.connect(DB_FILE, timeout=30)
    c = conn.cursor()
    c.execute("SELECT final_scores_json FROM analysis_history WHERE id=?", (record_id,))
    if not c.fetchone(): return False
    c.execute('''
        UPDATE analysis_history 
        SET corrected_scores_json=?, source_overrides_json=?, corrected_rns=?, is_verified=1 
        WHERE id=?
    ''', (json.dumps(corrected_scores), json.dumps(source_overrides), corrected_rns, record_id))
    conn.commit(); conn.close()
    return True

def get_all_history(requesting_user, start_date=None, end_date=None, selected_ids=None):
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    query = "SELECT * FROM analysis_history WHERE 1=1"
    params = []
    
    if requesting_user != 'admin':
        query += " AND username = ?"
        params.append(requesting_user)
    
    if start_date: 
        query += " AND timestamp >= ?"
        params.append(start_date + " 00:00:00")
    if end_date: 
        query += " AND timestamp <= ?"
        params.append(end_date + " 23:59:59")
    
    if selected_ids:
        placeholders = ','.join(['?'] * len(selected_ids))
        query += f" AND id IN ({placeholders})"
        params.extend(selected_ids)
        
    query += " ORDER BY id DESC"
    c.execute(query, params)
    rows = c.fetchall()
    conn.close()
    
    items = []
    for r in rows:
        d = dict(r)
        for k in ['final_scores_json', 'full_details_json', 'corrected_scores_json', 'source_overrides_json', 'features_json']:
            if d.get(k): 
                try: d[k.replace('_json', '')] = json.loads(d[k])
                except: d[k.replace('_json', '')] = None
        items.append(d)
    return items

# --- RETRAINING & ROLLBACK ---
def backup_models():
    """Backs up the current Audio XGBoost models to a safe folder."""
    if os.path.exists(BACKUP_DIR): shutil.rmtree(BACKUP_DIR)
    os.makedirs(BACKUP_DIR)
    for cat in MODEL_CONFIGS:
        src_dir = MODEL_CONFIGS[cat]
        if os.path.exists(src_dir):
            shutil.copytree(src_dir, os.path.join(BACKUP_DIR, cat))
    log_system_event("Backup", "Models backed up successfully.")

def rollback_models():
    """Restores Audio XGBoost models from backup."""
    if not os.path.exists(BACKUP_DIR):
        return {"status": "error", "message": "No backup found."}
    
    try:
        for cat in MODEL_CONFIGS:
            src_dir = os.path.join(BACKUP_DIR, cat)
            dest_dir = MODEL_CONFIGS[cat]
            if os.path.exists(src_dir):
                if os.path.exists(dest_dir): shutil.rmtree(dest_dir)
                shutil.copytree(src_dir, dest_dir)
        
        # Reload into memory after file restore
        load_models()
        log_system_event("Rollback", "Models restored from backup.")
        return {"status": "success", "message": "Models rolled back."}
    except Exception as e:
        return {"status": "error", "message": f"Rollback failed: {str(e)}"}

def retrain_models():
    """
    Fine-tunes XGBoost models using verified human corrections.
    Only applies to Audio/XGBoost models (Video/Neural nets require offline training).
    """
    log_system_event("Retraining", "Started background retraining...")
    print("Starting Retraining Process...")
    
    # 1. Backup First
    backup_models()
    
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    # Get verified records (Using Audio pipeline features for now)
    c.execute("SELECT features_json, corrected_scores_json FROM analysis_history WHERE is_verified=1") 
    rows = c.fetchall()
    conn.close()
    
    if len(rows) < 5: 
        log_system_event("Retraining Failed", "Not enough verified data (Need 5+ records)")
        return

    # Prepare Data Containers
    X, Y = [], {cat: {t: [] for t in ALL_TRAITS} for cat in MODEL_CONFIGS}
    
    count = 0
    for row in rows:
        try:
            feats = json.loads(row['features_json'])
            scores = json.loads(row['corrected_scores_json'])
            
            # Identify if it's Audio (dict) or Video (list/dict) features
            # This retrainer only handles Audio XGBoost currently.
            # If features_json has keys like "f0_mean", it's audio.
            if "f0_mean" not in feats: continue 

            vec = [feats.get(n, 0.0) for n in DEFINITIVE_FEATURE_NAMES]
            X.append(vec)
            
            for t in ALL_TRAITS:
                if t in scores:
                    for cat in MODEL_CONFIGS: Y[cat][t].append(scores[t])
            count += 1
        except: continue

    if count == 0: 
        log_system_event("Retraining Failed", "No valid audio features found in verified records.")
        return
    
    X = np.array(X)
    try:
        X_scaled = pf16_scaler.transform(X)
    except:
        log_system_event("Retraining Failed", "Scaler mismatch. Features might have changed.")
        return
    
    # Split for Validation Metrics
    if count > 10:
        X_train, X_val, _, _ = train_test_split(X_scaled, X_scaled, test_size=0.2, random_state=42)
    else:
        X_train, X_val = X_scaled, X_scaled
    
    metrics = []
    updated_count = 0
    
    for cat in MODEL_CONFIGS:
        for t in ALL_TRAITS:
            y_target = np.array(Y[cat][t])
            if len(y_target) > 0 and t in pf16_models[cat]:
                # Train/Val Split for Y
                if count > 10:
                    y_train, y_val = train_test_split(y_target, test_size=0.2, random_state=42)
                else:
                    y_train, y_val = y_target, y_target

                # Incremental Train (xgb_model=existing)
                pf16_models[cat][t].fit(X_train, y_train, xgb_model=pf16_models[cat][t])
                
                # Save immediately
                pf16_models[cat][t].save_model(os.path.join(MODEL_CONFIGS[cat], f"{t}_regressor.json"))
                
                # Calculate Validation Metric
                val_preds = pf16_models[cat][t].predict(X_val)
                mae = mean_absolute_error(y_val, val_preds)
                metrics.append(mae)
                updated_count += 1
    
    avg_mae = np.mean(metrics) if metrics else 0.0
    msg = f"Successfully updated {updated_count} models using {count} verified records. Validation MAE: {avg_mae:.2f}. Backup created."
    print(msg)
    log_system_event("Retraining Complete", msg)

# --- MODEL LOADER ---
def load_models():
    global pf16_models, pf16_scaler, script_model, script_scaler, diar_pipeline, device
    global clip_processor, clip_model, video_predictor, video_stats
    global mm_model, mm_stats, pca_video, pca_audio
    
    init_db()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{os.getpid()}] Loading models on {device}...")

    # 1. Load Audio Models (XGBoost)
    if os.path.exists(PF16_SCALER_FILE):
        pf16_scaler = joblib.load(PF16_SCALER_FILE)
        for cat, directory in MODEL_CONFIGS.items():
            if os.path.exists(directory):
                for trait in ALL_TRAITS:
                    path = os.path.join(directory, f"{trait}_regressor.json")
                    if os.path.exists(path):
                        m = xgb.XGBRegressor()
                        m.load_model(path)
                        pf16_models[cat][trait] = m
        
        if os.path.exists(SCRIPT_MODEL_FILE):
            script_scaler = joblib.load(SCRIPT_SCALER_FILE)
            script_model = xgb.XGBClassifier()
            script_model.load_model(SCRIPT_MODEL_FILE)
            
        try:
            diar_pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=HUGGINGFACE_TOKEN)
            diar_pipeline.to(device)
            print("-> PyAnnote Pipeline loaded.")
        except Exception as e: 
            print(f"PyAnnote Warning: {e}")

    # 2. Load Video Models (Attention Net)
    if os.path.exists(VIDEO_ATTN_MODEL):
        try:
            clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
            clip_model = CLIPVisionModel.from_pretrained(CLIP_MODEL_NAME).to(device)
            video_predictor = PersonalityAttentionNet().to(device)
            video_predictor.load_state_dict(torch.load(VIDEO_ATTN_MODEL, map_location=device))
            video_predictor.eval()
            
            if os.path.exists(VIDEO_STATS_FILE):
                stats = torch.load(VIDEO_STATS_FILE, map_location=device)
                video_stats['mean'] = stats.get('mean_v', stats.get('mean'))
                video_stats['std'] = stats.get('std_v', stats.get('std'))
            print("-> Video models loaded.")
        except Exception as e: 
            print(f"Video Warning: {e}")

    # 3. Load Multimodal Models (Fusion Net)
    if os.path.exists(MULTIMODAL_MODEL_FILE):
        try:
            with open(PCA_VIDEO_FILE, 'rb') as f: pca_video = pickle.load(f)
            with open(PCA_AUDIO_FILE, 'rb') as f: pca_audio = pickle.load(f)
            
            mm_stats = torch.load(MULTIMODAL_STATS_FILE, map_location=device)
            
            mm_model = MultimodalNet(video_dim=pca_video.n_components, audio_dim=pca_audio.n_components).to(device)
            mm_model.load_state_dict(torch.load(MULTIMODAL_MODEL_FILE, map_location=device))
            mm_model.eval()
            print("-> Multimodal models loaded.")
        except Exception as e:
            print(f"Multimodal Warning: {e}")
            
# --- ANALYSIS LOGIC ---

def generate_rationale(trait, score, features, mode="Audio"):
    # Base Text
    if score <= 3: 
        base_text = TRAIT_ANCHORS.get(trait, {}).get('low', "Low score.")
    elif score >= 8: 
        base_text = TRAIT_ANCHORS.get(trait, {}).get('high', "High score.")
    else: 
        base_text = "Average range. Balanced characteristics."

    if mode == "Video":
        return f"{base_text} [Visual Behavioral Analysis]"

    # Audio Specific Cues
    rate = features.get('articulation_rate', 0)
    pitch_std = features.get('f0_std', 0)
    loudness = features.get('loudness_lufs', -70)
    pauses = features.get('mean_pause_duration', 0)
    
    notes = []
    # Rate
    if rate > 4.5: notes.append("fast speech")
    elif rate < 2.5: notes.append("slow/deliberate speech")
    elif 4 <= score <= 7: notes.append("moderate pacing")

    # Pitch
    if pitch_std > 40: notes.append("expressive/dynamic tone")
    elif pitch_std < 15: notes.append("monotone delivery")
    elif 4 <= score <= 7: notes.append("steady tone")

    # Loudness
    if loudness > -16: notes.append("loud projection")
    elif loudness < -26: notes.append("soft-spoken")

    # Contextualize based on trait groups
    final_notes = []
    
    # Energy Traits (F, H, A, E, Q4)
    if trait in ['F', 'H', 'A', 'E', 'Q4']: 
        if any(x in str(notes) for x in ["fast", "loud", "expressive"]):
            final_notes.append("high vocal energy")
        elif any(x in str(notes) for x in ["slow", "monotone"]):
            final_notes.append("low vocal energy/reserved")
            
    # Anxiety Traits (O, C, Q4)
    if trait in ['O', 'C', 'Q4']:
        if "fast" in str(notes) and pauses < 0.2:
            final_notes.append("rapid/rushed speech")
        elif pauses > 0.8:
            final_notes.append("hesitant speech")

    # Fallback
    if not final_notes and notes:
        final_notes = notes[:2]

    analysis = f" [Cues: {', '.join(final_notes)}]" if final_notes else ""
    return f"{base_text}{analysis}"

def extract_video_features_sync(video_path):
    """
    Extracts 16 frames, runs CLIP, returns normalized tensor.
    """
    frames = []
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames > 0:
        # Uniform sampling 16 frames
        indices = np.linspace(0, total_frames - 1, 16, dtype=int)
        for i in range(total_frames):
            ret, frame = cap.read()
            if not ret: break
            if i in indices:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(cv2.resize(frame, (224, 224)))
    cap.release()
    
    # Pad if short video
    while len(frames) < 16:
        frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
        
    # Inference
    inputs = clip_processor(images=frames[:16], return_tensors="pt").to(device)
    with torch.no_grad():
        features = clip_model(**inputs).pooler_output # [16, 768]
        
    # Normalize (using Video Stats)
    if video_stats.get('mean') is not None:
        features = (features - video_stats['mean'].to(device)) / (video_stats['std'].to(device) + 1e-6)
    
    # Return raw tensor for prediction AND mean vector for storage
    mean_vec = torch.mean(features, dim=0).cpu().numpy().tolist()
    return features.unsqueeze(0), mean_vec

def extract_audio_features_sync(audio_path, age, gender):
    """
    Extracts acoustic features using Librosa/Parselmouth.
    """
    try:
        if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
            return None, None, None
            
        # print(f"  -> Audio Extraction: {os.path.basename(audio_path)}")
        
        features = {name: 0.0 for name in DEFINITIVE_FEATURE_NAMES}
        internal_metrics = {'articulation_rate': 0.0} 

        audio_array, _ = librosa.load(audio_path, sr=SR)
        total_duration = len(audio_array) / SR
        
        if total_duration < 1.0: return None, None, None
        
        # Diarization (Find Main Speaker)
        diarization = diar_pipeline({"waveform": torch.from_numpy(audio_array).float().unsqueeze(0), "sample_rate": SR})
        
        speaker_durations = {}
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            if speaker not in speaker_durations: speaker_durations[speaker] = 0
            speaker_durations[speaker] += (turn.end - turn.start)
            
        if not speaker_durations: return None, None, None
        
        main_speaker = max(speaker_durations, key=speaker_durations.get)
        speaker_turns = [turn for turn, _, speaker in diarization.itertracks(yield_label=True) if speaker == main_speaker]
        
        main_speaker_audio_list = []
        for t in speaker_turns:
            start_idx = int(t.start * SR); end_idx = int(t.end * SR)
            if end_idx > start_idx: main_speaker_audio_list.append(audio_array[start_idx:end_idx])
        
        if not main_speaker_audio_list: return None, None, None
        main_speaker_audio = np.concatenate(main_speaker_audio_list)
        speaking_duration = sum(t.end - t.start for t in speaker_turns)

        # Meta Features
        features['age'] = float(age)
        features['gender_encoded'] = 1.0 if gender.lower() == 'male' else (0.0 if gender.lower() == 'female' else 0.5)
        features['speaking_proportion'] = speaking_duration / total_duration

        # Parselmouth (Pitch Analysis)
        sound = parselmouth.Sound(main_speaker_audio, SR)
        pitch = sound.to_pitch()
        f0 = pitch.selected_array['frequency']; f0[f0 == 0] = np.nan
        if not np.all(np.isnan(f0)):
            features['f0_mean'] = np.nanmean(f0)
            features['f0_std'] = np.nanstd(f0)
            valid_f0 = ~np.isnan(f0)
            if np.sum(valid_f0) > 1:
                features['f0_slope'] = np.polyfit(pitch.xs()[valid_f0], f0[valid_f0], 1)[0]
        
        # Articulation Rate
        try:
            point_process = parselmouth.praat.call(sound, "To PointProcess (periodic, cc)", 75, 600)
            num_peaks = parselmouth.praat.call(point_process, "Get number of points")
            internal_metrics['articulation_rate'] = num_peaks / speaking_duration if speaking_duration > 0 else 0
        except:
            internal_metrics['articulation_rate'] = 0

        # Loudness
        try: 
            meter = pyln.Meter(SR)
            features['loudness_lufs'] = meter.integrated_loudness(main_speaker_audio)
        except: 
            features['loudness_lufs'] = -70.0
        
        # RMS Energy
        rms_energy = librosa.feature.rms(y=main_speaker_audio)[0]
        features['rms_energy_std'] = np.std(rms_energy)

        # MFCCs (20 coeffs)
        mfccs = librosa.feature.mfcc(y=main_speaker_audio, sr=SR, n_mfcc=20)
        for i in range(20):
            features[f'mfcc_{i+1}_mean'] = np.mean(mfccs[i, :])
            features[f'mfcc_{i+1}_std'] = np.std(mfccs[i, :])
        
        # Spectral Features
        spec_centroid = librosa.feature.spectral_centroid(y=main_speaker_audio, sr=SR)[0]
        features['spectral_centroid_mean'] = np.mean(spec_centroid)
        features['spectral_centroid_std'] = np.std(spec_centroid)
        
        spec_bandwidth = librosa.feature.spectral_bandwidth(y=main_speaker_audio, sr=SR)[0]
        features['spectral_bandwidth_mean'] = np.mean(spec_bandwidth)
        features['spectral_bandwidth_std'] = np.std(spec_bandwidth)
        
        spec_flatness = librosa.feature.spectral_flatness(y=main_speaker_audio)[0]
        features['spectral_flatness_mean'] = np.mean(spec_flatness)
        features['spectral_flatness_std'] = np.std(spec_flatness)
        
        spec_contrast = librosa.feature.spectral_contrast(y=main_speaker_audio, sr=SR)
        for i in range(7):
            features[f'spectral_contrast_{i+1}_mean'] = np.mean(spec_contrast[i,:])
            features[f'spectral_contrast_{i+1}_std'] = np.std(spec_contrast[i,:])

        # Pauses
        non_silent_intervals = librosa.effects.split(main_speaker_audio, top_db=30)
        pauses = []
        if len(non_silent_intervals) > 1:
            for i in range(len(non_silent_intervals) - 1):
                pauses.append((non_silent_intervals[i+1][0] - non_silent_intervals[i][1]) / SR)
        total_pause_duration = sum(pauses)
        if pauses: features['mean_pause_duration'] = np.mean(pauses)
        features['pause_frequency'] = len(pauses) / speaking_duration if speaking_duration > 0 else 0.0
        features['balance'] = speaking_duration / total_pause_duration if total_pause_duration > 0 else speaking_duration
        
        # Build Vector
        final_vector = np.array([features[name] for name in DEFINITIVE_FEATURE_NAMES], dtype=np.float32)
        full_metrics = features.copy()
        full_metrics.update(internal_metrics)
        
        return np.nan_to_num(final_vector), full_metrics, features # Return features dict for storage

    except Exception as e:
        print(f"Extraction Error for {os.path.basename(audio_path)}: {e}")
        return None, None, None

def analyze_file(path, age, gender, mode_enum):
    """
    Central logic for analysis.
    mode_enum: 'audio', 'video', 'multimodal'
    """
    rns, scores, details, feats_data = 0.0, {}, {}, {}
    active_map = get_trait_map()
    
    # --- PATH A: VIDEO / MULTIMODAL ---
    # Currently both use the Attention Net (Video) logic if enabled
    if (mode_enum == MODE_VIDEO or mode_enum == MODE_MULTIMODAL) and video_predictor:
        with gpu_lock:
            feats_tensor, mean_vec = extract_video_features_sync(path)
            with torch.no_grad():
                raw_preds = video_predictor(feats_tensor).cpu().numpy()[0]
        
        feats_data = {f"dim_{i}": v for i, v in enumerate(mean_vec)}
        
        comp = {}
        for i, t in enumerate(ALL_TRAITS):
            val = int(np.round(raw_preds[i]))
            comp[t] = {
                "score": val, 
                "source": "Video Model", 
                "rationale": generate_rationale(t, val, {}, "Video")
            }
            scores[t] = val
            
        details = {"Composite": comp, "Assessor": {}, "Self": {}, "Latent": {}}
        
    # --- PATH B: AUDIO (Default) ---
    else:
        vec, raw_m, f_dict = extract_audio(path, age, gender) # Reusing helper wrapper
        if vec is None: 
            # Real extraction failed -> try fallback
            vec, raw_m, f_dict = extract_audio_features_sync(path, age, gender)
            
        if vec is None:
            raise Exception("Audio extraction failed")
            
        feats_data = f_dict
        
        if script_model:
            rns = float(script_model.predict_proba(script_scaler.transform(vec.reshape(1,-1)))[0, 1])
            
        scaled = pf16_scaler.transform(vec.reshape(1,-1))
        
        raw = {c: {} for c in MODEL_CONFIGS}
        for c in MODEL_CONFIGS:
            if pf16_models.get(c):
                for t in ALL_TRAITS:
                    if t in pf16_models[c]: 
                        try: raw[c][t] = int(np.clip(np.round(pf16_models[c][t].predict(scaled)[0]), 1, 10))
                        except: raw[c][t] = None
        
        comp = {}
        for t in ALL_TRAITS:
            src = active_map.get(t, "Assessor")
            val = raw.get(src, {}).get(t)
            comp[t] = {"score": val, "source": src, "rationale": generate_rationale(t, val, raw_m)}
            scores[t] = val
            
        details = {"Composite": comp, "Assessor": raw['Assessor'], "Self": raw['Self'], "Latent": raw['Latent']}
    
    return rns, scores, details, feats_data

def process_single_file_task(temp_path, record_id, age, gender, mode_enum):
    print(f"WORKER START: {os.path.basename(temp_path)} (ID: {record_id})")
    try:
        rns, scores, details, feats = analyze_file(temp_path, age, gender, mode_enum)
        update_success(record_id, rns, scores, details, feats)
        print(f"WORKER DONE: {record_id}")
    except Exception as e:
        traceback.print_exc()
        update_failure(record_id, str(e))
    finally:
        if os.path.exists(temp_path): os.remove(temp_path)