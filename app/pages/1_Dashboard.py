import os
import sys
from datetime import datetime
import warnings
import logging

# Suppress Streamlit warnings
warnings.filterwarnings('ignore')
logging.getLogger('streamlit').setLevel(logging.ERROR)

import streamlit as st
import pandas as pd

# Add root directory to PYTHONPATH
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(current_dir))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from database.db_handler import get_db_connection

# Configuração da página
st.set_page_config(
    page_title="Dashboard ML",
    page_icon="📊",
    layout="wide"
)

# Title
st.title("Exoplanet Analysis - Machine Learning")

# --- BOTÃO PARA VOLTAR AO INDEX ---
st.markdown(
    f"""
    <div style="text-align:center; margin: 15px 0;">
        <a href="http://127.0.0.1:5501/frontend/index.html" 
           style="
               display:inline-block;
               padding: 10px 20px;
               background-color:#06b6d4;
               color:white;
               font-weight:bold;
               border-radius:12px;
               text-decoration:none;
               transition: transform 0.2s;
           "
           onmouseover="this.style.transform='scale(1.05)'"
           onmouseout="this.style.transform='scale(1)'"
        >
            🏠 Back to Homepage
        </a>
    </div>
    """,
    unsafe_allow_html=True
)

# Status indicators
cols = st.columns(4)
with cols[0]:
    st.info("🔄 Auto Update\nReal-time updates")
with cols[1]:
    st.info("📊 Analytics\nActive processing")
with cols[2]:
    st.info("🤖 ML Pipeline\nModel running")
with cols[3]:
    st.info("🔍 Data Stream\nActive monitoring")

@st.cache_data(ttl=60)
def get_data(tic_id=None):
    """Function to load data from database"""
    try:
        conn = get_db_connection()
        if conn is None:
            st.error("Could not connect to database")
            return pd.DataFrame()

        # Check available tables
        tables_df = pd.read_sql_query(
            "SELECT name FROM sqlite_master WHERE type='table'",
            conn
        )
        tables = set(tables_df['name'])

        st.info(f"📋 Tables found: {', '.join(tables)}")

        # Base query - always get data from stars
        query = """
        SELECT
            s.tic_id as 'Target ID',
            s.status as 'Status',
            datetime(s.last_processed) as 'Last Update',
            s.id as star_id
        FROM stars s
        """
        
        params = []
        if tic_id:
            query += " WHERE s.tic_id LIKE ?"
            params.append(f"%{tic_id}%")
        
        query += " ORDER BY s.last_processed DESC"

        # Execute base query
        df = pd.read_sql_query(query, conn, params=params)

        if df.empty:
            return df

        # Add candidates data if it exists
        if 'candidates' in tables:
            cand_query = """
            SELECT
                star_id,
                period as 'Period (days)',
                duration as 'Duration (hours)',
                depth as 'Depth',
                snr as 'SNR',
                sde as 'SDE',
                id as candidate_id
            FROM candidates
            WHERE star_id IN ({})
            """.format(','.join(['?'] * len(df)))
            
            candidates_df = pd.read_sql_query(cand_query, conn, params=df['star_id'].tolist())
            
            if not candidates_df.empty:
                df = df.merge(candidates_df, on='star_id', how='left')
        
        # Add predictions data if it exists
        if 'predictions' in tables and 'candidate_id' in df.columns:
            valid_candidates = df['candidate_id'].dropna().astype(int).tolist()

            if valid_candidates:
                pred_query = """
                SELECT
                    candidate_id,
                    model_version as 'Model Version',
                    vet_score as 'Confidence',
                    predicted_class as 'Classification',
                    fp_score as 'False Positive Prob.',
                    cp_score as 'Candidate Planet Prob.'
                FROM predictions
                WHERE candidate_id IN ({})
                """.format(','.join(['?'] * len(valid_candidates)))
                
                predictions_df = pd.read_sql_query(pred_query, conn, params=valid_candidates)
                
                if not predictions_df.empty:
                    df = df.merge(predictions_df, on='candidate_id', how='left')
        
        # Remove auxiliary columns
        df = df.drop(columns=['star_id', 'candidate_id'], errors='ignore')

        # Convert types
        if 'Last Update' in df.columns:
            df['Last Update'] = pd.to_datetime(df['Last Update'], errors='coerce')

        numeric_cols = [
            'Period (days)', 'Duration (hours)', 'Depth', 'SNR', 'SDE',
            'Confidence', 'False Positive Prob.', 'Candidate Planet Prob.'
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        return df

    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
        return pd.DataFrame()

    finally:
        if 'conn' in locals() and conn is not None:
            try:
                conn.close()
            except Exception:
                pass

def debug_database():
    """Shows database debug information"""
    with st.expander("🔧 Debug - Database Structure"):
        try:
            conn = get_db_connection()
            if conn is None:
                st.error("Connection failed")
                return

            # List all tables
            tables_query = "SELECT name FROM sqlite_master WHERE type='table'"
            tables_df = pd.read_sql_query(tables_query, conn)
            st.write("**Tables:**", tables_df)

            # For each table, show schema and count
            for table in tables_df['name']:
                st.write(f"\n**Table: {table}**")

                # Schema
                schema_query = f"PRAGMA table_info({table})"
                schema_df = pd.read_sql_query(schema_query, conn)
                st.dataframe(schema_df, use_container_width=True)

                # Record count
                count_query = f"SELECT COUNT(*) as count FROM {table}"
                count = pd.read_sql_query(count_query, conn)['count'][0]
                st.write(f"Total records: **{count}**")

                # Data sample
                if count > 0:
                    sample_query = f"SELECT * FROM {table} LIMIT 3"
                    sample_df = pd.read_sql_query(sample_query, conn)
                    st.dataframe(sample_df, use_container_width=True)

            conn.close()
        except Exception as e:
            st.error(f"Debug error: {str(e)}")

def mostrar_metricas(df):
    """Shows main metrics."""
    cols = st.columns(4)
    with cols[0]:
        st.metric("🎯 Total Targets", len(df))
    with cols[1]:
        completed = df['Status'].value_counts().get('Completed', 0)
        st.metric("✅ Processed", completed)
    with cols[2]:
        in_progress = df['Status'].value_counts().get('In Progress', 0)
        st.metric("⚡ Processing", in_progress)
    with cols[3]:
        # Count how many have ML predictions
        if 'Classification' in df.columns:
            ml_count = df['Classification'].notna().sum()
            st.metric("🤖 With ML Prediction", ml_count)
        else:
            st.metric("🤖 With ML Prediction", 0)

def mostrar_filtros():
    """Defines and returns search filters."""
    st.subheader("🔍 Filters")
    cols = st.columns(3)

    with cols[0]:
        tic_search = st.text_input(
            "Search TIC ID",
            help="Enter the TIC number to search",
            placeholder="Ex: 460205581"
        )

    with cols[1]:
        status_filter = st.multiselect(
            "Status",
            ["Completed", "In Progress", "Error"],
            default=None
        )

    with cols[2]:
        classificacao_filter = st.multiselect(
            "ML Classification",
            ["planet", "false_positive", "candidate"],
            default=None
        )

    return tic_search, status_filter, classificacao_filter

def mostrar_dados(df):
    """Shows data in tabular format with download option."""
    if df.empty:
        st.warning("⚠️ No data found with applied filters")
        return

    # Format data
    display_df = df.copy()

    # Format numeric values
    numeric_cols = [
        'Period (days)', 'Duration (hours)', 'Depth', 'SNR', 'SDE',
        'Confidence', 'False Positive Prob.', 'Candidate Planet Prob.'
    ]
    for col in numeric_cols:
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "-")

    # Format dates
    if 'Last Update' in display_df.columns:
        display_df['Last Update'] = pd.to_datetime(
            display_df['Last Update'], errors='coerce'
        ).dt.strftime('%m/%d/%Y %H:%M:%S')

    # Style classification
    if 'Classification' in display_df.columns:
        def style_class(val):
            if pd.isna(val):
                return "-"
            colors = {
                'planet': '🪐',
                'false_positive': '❌',
                'candidate': '🔍'
            }
            return f"{colors.get(val, '❓')} {val}"

        display_df['Classification'] = display_df['Classification'].apply(style_class)
    
    st.dataframe(display_df, use_container_width=True, height=400)

    # Download button
    if not display_df.empty:
        csv = df.to_csv(index=False)
        st.download_button(
            "📥 Download Data (CSV)",
            csv,
            f"exoplanets_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "text/csv",
            key='download-csv'
        )

def process_tic(tic_id):
    """Processes a new TIC ID."""
    try:
        from backend.process_target import process_target
        if process_target(tic_id):
            st.success(f"✅ TIC {tic_id} processed successfully!")
            st.cache_data.clear()
            st.rerun()  
        else:
            st.error("❌ Error processing TIC. Check logs.")
    except Exception as e:
        st.error(f"❌ Error processing TIC: {str(e)}")

def main():
    """Main dashboard function."""

    # Debug button
    debug_database()

    # Load data
    with st.spinner("Loading data..."):
        df_stars = get_data()

    # Show metrics
    st.subheader("📊 General Metrics")
    mostrar_metricas(df_stars)

    # Add filters
    tic_search, status_filter, classificacao_filter = mostrar_filtros()

    # Apply filters
    filtered_df = df_stars.copy()

    if tic_search:
        # Normalize TIC ID (remove "TIC" and spaces)
        search_term = ''.join(filter(str.isdigit, tic_search))
        if search_term:
            matches = filtered_df['Target ID'].str.contains(search_term, na=False, case=False)
            filtered_df = filtered_df[matches]

            # If not found, offer to process
            if filtered_df.empty:
                st.warning(f"⚠️ TIC {search_term} not found. Do you want to process it?")
                if st.button("🚀 Process TIC"):
                    with st.spinner(f"Processing TIC {search_term}..."):
                        process_tic(search_term)

    if status_filter:
        filtered_df = filtered_df[filtered_df['Status'].isin(status_filter)]

    if classificacao_filter and 'Classification' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['Classification'].isin(classificacao_filter)]

    # Show filtered data
    st.subheader("📋 Analysis Results")
    mostrar_dados(filtered_df)

    # Refresh button
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("🔄 Refresh Dashboard"):
            st.cache_data.clear()
            st.rerun()

if __name__ == "__main__":
    main()