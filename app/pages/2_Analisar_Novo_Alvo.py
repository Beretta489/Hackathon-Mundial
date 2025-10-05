import os
import sys
import streamlit as st
import sqlite3
from datetime import datetime
import pandas as pd

# Adicionar o diretório raiz ao PYTHONPATH
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(current_dir))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    from database.db_handler import get_db_connection, initialize_db
    from backend.process_target import process_target
    from backend.processing_queue import add_to_queue
except ImportError as e:
    st.error(f"""
        Erro ao importar módulos necessários: {str(e)}
        
        Diretório atual: {current_dir}
        Diretório pai: {parent_dir}
        PYTHONPATH: {sys.path}
    """)
    st.stop()

# Configurar a página
try:
    st.set_page_config(page_title="Analisar Alvo", page_icon="🎯", layout="wide")
except Exception:
    pass

st.title("🎯 Adicionar e Processar Novo Alvo")

# Sidebar com instruções
with st.sidebar:
    st.markdown("""
    ## Como usar
    1. Digite o TIC ID da estrela que deseja analisar
    2. Clique em "Adicionar Alvo" para iniciar o processamento
    3. Aguarde o resultado da análise
    
    ### Sobre os TIC IDs
    O TIC ID é um identificador único do catálogo TESS Input Catalog.
    Exemplo: 201637698
    """)

# Formulário principal
with st.form("target_form"):
    col1, col2 = st.columns([3, 1])
    
    with col1:
        tic_id = st.text_input(
            "Insira o TIC ID da estrela alvo:",
            placeholder="Ex: 201637698",
            help="Digite apenas números, sem TIC ou outros caracteres"
        )
    
    with col2:
        submit_button = st.form_submit_button("Adicionar Alvo")

if submit_button:
    try:
        # Validar entrada
        if not tic_id:
            st.error("Por favor, insira um TIC ID.")
            st.stop()
            
        if not tic_id.isdigit():
            st.error("O TIC ID deve conter apenas números.")
            st.stop()
        
        # Inicializar banco de dados
        initialize_db()
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Verificar se o alvo já existe
        cursor.execute("SELECT * FROM stars WHERE tic_id = ?", (f"TIC {tic_id}",))
        existing_target = cursor.fetchone()
        
        if existing_target:
            st.warning(f"TIC {tic_id} já existe no banco de dados!")
            
            # Mostrar status atual
            status_data = dict(existing_target)
            st.info(f"""
                Status atual:
                - Status: {status_data['status']}
                - Última atualização: {status_data['last_processed']}
            """)
        else:
            # Adicionar novo alvo
            cursor.execute(
                "INSERT INTO stars (tic_id, status, last_processed) VALUES (?, ?, ?)",
                (f"TIC {tic_id}", "Pending", datetime.now())
            )
            conn.commit()
            
            st.success(f"""
                TIC {tic_id} adicionado com sucesso!
                Status: Aguardando processamento
            """)
            
            # Adicionar à fila de processamento
            add_to_queue(tic_id)
            
            st.success(f"""
                ✅ TIC {tic_id} adicionado à fila de processamento!
                Status:
                - ⏳ Aguardando processamento
                - 📊 Acompanhe o progresso no Dashboard
                
                Os resultados estarão disponíveis em alguns minutos.
            """)
        
    except sqlite3.Error as e:
        st.error(f"Erro ao acessar o banco de dados: {str(e)}")
    except Exception as e:
        st.error(f"Erro inesperado: {str(e)}")
    finally:
        if 'conn' in locals():
            conn.close()

# Lista de alvos recentes
try:
    conn = get_db_connection()
    df_recent = pd.read_sql_query("""
        SELECT 
            tic_id as 'TIC ID',
            status as 'Status',
            datetime(last_processed) as 'Última Atualização'
        FROM stars 
        ORDER BY last_processed DESC 
        LIMIT 5
    """, conn)
    
    if not df_recent.empty:
        st.divider()
        st.subheader("Alvos Recentes")
        st.dataframe(df_recent, width='stretch')
    
except Exception as e:
    st.error(f"Erro ao carregar alvos recentes: {str(e)}")
finally:
    if 'conn' in locals():
        conn.close()
