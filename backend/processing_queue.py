import os
import time
import threading
import logging
from queue import Queue

# Configuração do logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

processing_queue = Queue()
_worker_thread = None

def process_queue():
    """Processa TICs da fila de forma assíncrona e segura."""
    from backend.process_target import process_target
    
    while True:
        try:
            tic_id = processing_queue.get()
            if tic_id is None:
                break  # sinal para encerrar o worker

            logging.info(f"🚀 Iniciando processamento do TIC {tic_id}")

            # --- LIMPEZA AUTOMÁTICA DE CACHE CORROMPIDO ---
            cache_dir = os.path.expanduser("~/.lightkurve/cache/mastDownload/HLSP")
            if os.path.exists(cache_dir):
                for root, dirs, files in os.walk(cache_dir):
                    for file in files:
                        if str(tic_id) in file and file.endswith(".fits"):
                            file_path = os.path.join(root, file)
                            try:
                                os.remove(file_path)
                                logging.info(f"🧹 Cache antigo removido: {file_path}")
                            except Exception as e:
                                logging.warning(f"Não foi possível remover {file_path}: {e}")

            # --- PROCESSAMENTO DO TIC ---
            process_target(tic_id)
            logging.info(f"✅ TIC {tic_id} processado com sucesso!")

        except Exception as e:
            logging.error(f"❌ Erro ao processar TIC {tic_id}: {e}", exc_info=True)
        finally:
            processing_queue.task_done()
            time.sleep(1)  # pequena pausa para não sobrecarregar o sistema

def start_worker():
    """Inicia o worker thread se ainda não estiver rodando."""
    global _worker_thread
    if _worker_thread is None or not _worker_thread.is_alive():
        _worker_thread = threading.Thread(target=process_queue, daemon=True)
        _worker_thread.start()
        logging.info("🧠 Worker iniciado com sucesso.")

def stop_worker():
    """Para o worker thread."""
    global _worker_thread
    if _worker_thread and _worker_thread.is_alive():
        processing_queue.put(None)
        _worker_thread.join()
        _worker_thread = None
        logging.info("🛑 Worker parado com segurança.")

# Evita duplicar TICs na fila
_enqueued_tics = set()

def add_to_queue(tic_id):
    """Adiciona um TIC à fila de processamento, evitando duplicações."""
    if tic_id not in _enqueued_tics:
        _enqueued_tics.add(tic_id)
        processing_queue.put(tic_id)
        start_worker()
        logging.info(f"🗃️ TIC {tic_id} adicionado à fila.")
    else:
        logging.info(f"TIC {tic_id} já está na fila, ignorado.")
