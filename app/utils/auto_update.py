import time
import threading
from database.db_handler import get_db_connection
from backend.process_target import process_target

def get_pending_targets():
    """Retorna lista de TICs pendentes para processamento"""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT tic_id FROM stars WHERE status = 'Pending'")
        return [row[0].replace('TIC ', '') for row in cursor.fetchall()]
    finally:
        conn.close()

def update_worker():
    """Worker thread para processar alvos pendentes"""
    while True:
        try:
            pending_targets = get_pending_targets()
            for tic_id in pending_targets:
                process_target(tic_id)
        except Exception as e:
            print(f"Erro no worker de atualização: {str(e)}")
        time.sleep(60)  # Espera 60 segundos antes de verificar novamente

def start_auto_update():
    """Inicia o thread de atualização automática"""
    update_thread = threading.Thread(target=update_worker, daemon=True)
    update_thread.start()