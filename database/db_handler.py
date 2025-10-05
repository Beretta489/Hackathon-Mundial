import os
import sqlite3
import logging
from config import DB_FILE

def get_db_connection():
    # Garantir que o diretório do banco de dados existe
    os.makedirs(os.path.dirname(DB_FILE), exist_ok=True)
    
    # Criar conexão com o banco de dados
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def initialize_db():
    logging.info("Inicializando o banco de dados...")
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Criar tabela stars
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS stars (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tic_id TEXT UNIQUE NOT NULL,
            status TEXT NOT NULL DEFAULT 'Pending',
            last_processed TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        ''')
        
        # Criar tabela de candidatos
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            star_id INTEGER NOT NULL,
            period REAL NOT NULL,
            t0 REAL NOT NULL,
            duration REAL NOT NULL,
            depth REAL,
            snr REAL,
            sde REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (star_id) REFERENCES stars (id)
        )
        ''')
        
        # Criar tabela de predições do modelo
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id INTEGER NOT NULL,
            model_version TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            fp_score REAL,
            cp_score REAL,
            vet_score REAL,
            prediction_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (candidate_id) REFERENCES candidates (id)
        )
        ''')
        
        # Commit das mudanças
        conn.commit()
        logging.info("Banco de dados inicializado com sucesso.")
        
        return True
    except sqlite3.Error as e:
        logging.error(f"Erro ao inicializar o banco de dados: {e}")
        return False
    finally:
        if 'conn' in locals():
            conn.close()
    conn.commit()
    conn.close()
    logging.info("Banco de dados inicializado com sucesso.")
