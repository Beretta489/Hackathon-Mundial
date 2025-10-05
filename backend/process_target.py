import os
import sys
import logging
import lightkurve as lk
import shutil
import numpy as np
from datetime import datetime
import warnings
import tensorflow as tf
from pathlib import Path

# Adicionar o diretório raiz ao PYTHONPATH
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from data_pipeline.preprocessor import detrend_lightcurve, create_views
from database.db_handler import get_db_connection, initialize_db
from config import LOCAL_VIEW_BINS, GLOBAL_VIEW_BINS

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Suprimir avisos do lightkurve
warnings.filterwarnings("ignore", category=lk.LightkurveWarning)


def process_target(tic_id):
    """
    Processa um alvo TIC usando dados do TESS (via Lightkurve).
    Inclui limpeza automática de cache corrompido e logs detalhados.
    """
    try:
        # --- NORMALIZAÇÃO DO ID ---
        normalized_tic = str(tic_id).strip().replace("TIC", "").replace(" ", "")
        logging.info(f"🔭 Iniciando processamento do TIC {normalized_tic}")

        # --- CAMINHO DO CACHE ---
        cache_dir = Path.home() / ".lightkurve" / "cache" / "mastDownload"
        if cache_dir.exists():
            for path in cache_dir.rglob(f"*{normalized_tic}*"):
                try:
                    logging.warning(f"🧹 Removendo cache antigo: {path}")
                    shutil.rmtree(path, ignore_errors=True)
                except Exception as e:
                    logging.warning(f"⚠️ Falha ao limpar cache {path}: {e}")

        # --- BUSCA DOS DADOS ---
        logging.info(f"🛰️ Buscando dados do TESS para TIC {normalized_tic}...")
        search_result = lk.search_lightcurve(f"TIC {normalized_tic}", mission="TESS")

        if len(search_result) == 0:
            raise ValueError(f"Nenhum dado encontrado para TIC {normalized_tic}")

        # --- DOWNLOAD DOS DADOS ---
        logging.info(f"⬇️ Baixando curva de luz para TIC {normalized_tic}...")
        lc_collection = search_result.download_all()

        if lc_collection is None or len(lc_collection) == 0:
            raise ValueError(f"Falha ao baixar dados do TIC {normalized_tic}")

        # --- CONCATENAR CURVAS ---
        lc = lc_collection.stitch()
        logging.info(f"📈 Curva de luz carregada: {len(lc.time)} pontos")

        # --- PROCESSAMENTO BÁSICO (opcional: remover NaNs, normalizar etc.) ---
        lc = lc.remove_nans().normalize()

        # --- SALVAR CURVA PROCESSADA ---
        output_dir = Path("outputs")
        output_dir.mkdir(exist_ok=True)
        output_file = output_dir / f"TIC_{normalized_tic}_processed.csv"

        lc.to_pandas().to_csv(output_file, index=False)
        logging.info(f"💾 Curva salva em: {output_file.resolve()}")

        # --- SUCESSO ---
        logging.info(f"✅ TIC {normalized_tic} processado com sucesso!")

    except Exception as e:
        logging.error(f"❌ Erro ao processar TIC {tic_id}: {e}", exc_info=True)


