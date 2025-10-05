import pandas as pd
import lightkurve as lk
import numpy as np
import logging
from joblib import Parallel, delayed
from tqdm import tqdm
import warnings
from config import KOI_URL, TOI_URL, LOCAL_VIEW_BINS, GLOBAL_VIEW_BINS, TRAINING_DATASET_FILE
from data_pipeline.preprocessor import detrend_lightcurve, create_views

warnings.filterwarnings("ignore", category=lk.LightkurveWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def load_and_clean_catalogs():
    logging.info("Carregando e processando catálogos...")

    # ------------------- KOI (Kepler) -------------------
    skip_rows = []
    with open("data/kepler_koi.csv", 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            stripped = line.strip()
            if stripped.startswith('#') or 'This file' in line or 'COLUMN' in line.upper():
                skip_rows.append(i)
            elif ',' in line or '\t' in line:
                logging.info(f"Linha de cabeçalho detectada na linha {i}: {line[:100]}")
                break
    logging.info(f"Pulando {len(skip_rows)} linhas de comentário no arquivo KOI")

    koi_df = pd.read_csv(
        "data/kepler_koi.csv",
        skiprows=skip_rows,
        on_bad_lines='skip',
        na_values=['', ' ', 'NA', 'N/A', 'null', 'NULL', '--'],
        keep_default_na=True,
        comment='#'
    )
    
    logging.info(f"Shape do DataFrame KOI após leitura: {koi_df.shape}")
    logging.info(f"Colunas KOI: {koi_df.columns.tolist()[:10]}...")

    koi_df = koi_df.rename(columns={
        'kepid': 'target_id',
        'koi_disposition': 'disposition',
        'koi_period': 'period',
        'koi_time0bk': 't0',
        'koi_duration': 'duration'
    })
    koi_df['mission'] = 'Kepler'
    
    # Adicionar prefixo KIC aos IDs Kepler
    koi_df['target_id'] = 'KIC ' + koi_df['target_id'].astype(str)
    
    logging.info(f"Shape KOI após rename: {koi_df.shape}")
    logging.info(f"Primeiras linhas KOI:\n{koi_df.head()}")

    # ------------------- TOI (TESS) -------------------
    toi_df = pd.read_csv(
        "data/tess_toi.csv",
        on_bad_lines='skip',
        na_values=['', ' ', 'NA', 'N/A', 'null', 'NULL', '--'],
        keep_default_na=True
    )
    
    logging.info(f"Shape do DataFrame TOI após leitura: {toi_df.shape}")
    logging.info(f"Colunas TOI: {toi_df.columns.tolist()}")

    # Mapear colunas do TOI
    toi_columns = {
        'TIC ID': 'target_id',
        'TFOPWG Disposition': 'disposition',
        'Period (days)': 'period',
        'Transit Epoch (BJD)': 't0',
        'Duration (hrs)': 'duration'
    }

    # Verificar quais colunas estão presentes
    rename_dict = {}
    for old_col, new_col in toi_columns.items():
        if old_col in toi_df.columns:
            rename_dict[old_col] = new_col
        else:
            logging.warning(f"Coluna {old_col} não encontrada no arquivo TOI")
            
    toi_df = toi_df.rename(columns=rename_dict)
    toi_df['mission'] = 'TESS'
    
    # Garantir que o target_id tenha o prefixo TIC
    if 'target_id' in toi_df.columns:
        toi_df['target_id'] = 'TIC ' + toi_df['target_id'].astype(str)
    
    logging.info(f"Shape TOI após rename: {toi_df.shape}")
    logging.info(f"Primeiras linhas TOI:\n{toi_df.head()}")

    # Converter duration para dias
    if 'duration' in toi_df.columns:
        toi_df['duration'] = pd.to_numeric(toi_df['duration'], errors='coerce') / 24.0

    # Padronizar dispositions
    koi_df['disposition'] = koi_df['disposition'].replace({
        'CANDIDATE': 'CANDIDATE',
        'CONFIRMED': 'CONFIRMED',
        'FALSE POSITIVE': 'FALSE POSITIVE'
    })
    
    if 'disposition' in toi_df.columns:
        toi_df['disposition'] = toi_df['disposition'].replace({
            'PC': 'CANDIDATE',
            'FP': 'FALSE POSITIVE',
            'KP': 'CONFIRMED',
            'AP': 'CANDIDATE'
        })
    
    logging.info(f"Valores únicos de disposition KOI: {koi_df['disposition'].unique()}")
    logging.info(f"Valores únicos de disposition TOI: {toi_df['disposition'].unique() if 'disposition' in toi_df.columns else 'N/A'}")

    # ------------------- Combinar -------------------
    features = ['target_id', 'disposition', 'period', 't0', 'duration', 'mission']
    logging.info(f"Features para combinar: {features}")
    logging.info(f"KOI shape antes do filtro: {koi_df.shape}")
    logging.info(f"TOI shape antes do filtro: {toi_df.shape}")
    
    combined_df = pd.concat([
        koi_df[features].copy(),
        toi_df[features].copy() if all(col in toi_df.columns for col in features) else pd.DataFrame(columns=features)
    ], ignore_index=True)
    logging.info(f"Shape combinado antes do filtro de disposition: {combined_df.shape}")

    # Filtrar apenas CONFIRMED e FALSE POSITIVE
    valid_dispositions = ['CONFIRMED', 'FALSE POSITIVE']
    combined_df = combined_df[combined_df['disposition'].isin(valid_dispositions)]
    logging.info(f"Shape após filtro de disposition: {combined_df.shape}")

    # Converter e limpar valores numéricos
    numeric_cols = ['period', 't0', 'duration']
    for col in numeric_cols:
        combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce')
    
    combined_df = combined_df.dropna(subset=numeric_cols)
    logging.info(f"Shape após dropna nas colunas numéricas: {combined_df.shape}")
    logging.info(f"Total de {len(combined_df)} alvos válidos para processar.")
    
    return combined_df


def process_single_target(target_info):
    try:
        logging.info(f"Processando alvo: {target_info['target_id']}, mission: {target_info['mission']}")
        search_result = lk.search_lightcurve(target_info['target_id'])
        if not search_result:
            logging.warning(f"Nenhuma curva de luz encontrada para {target_info['target_id']}")
            return None
            
        logging.info(f"Curva de luz encontrada para {target_info['target_id']}")
        lc = search_result.download_all().stitch().remove_nans().remove_outliers()
        time, flux = lc.time.value, lc.flux.value
        
        processed_flux = detrend_lightcurve(flux)
        tce_params = {
            'period': float(target_info['period']),
            't0': float(target_info['t0']),
            'duration': float(target_info['duration'])
        }
        logging.info(f"Parâmetros TCE para {target_info['target_id']}: {tce_params}")
        
        local_view, global_view = create_views(time, processed_flux, tce_params, LOCAL_VIEW_BINS, GLOBAL_VIEW_BINS)
        label_map = {'FALSE POSITIVE': 0, 'CONFIRMED': 1}
        label = label_map[target_info['disposition']]
        
        logging.info(f"Processamento bem-sucedido para {target_info['target_id']}")
        return local_view, global_view, label
        
    except Exception as e:
        logging.error(f"Erro ao processar {target_info['target_id']}: {str(e)}")
        return None


def main():
    catalog = load_and_clean_catalogs()
    if catalog is None or len(catalog) == 0:
        logging.error("Nenhum dado válido foi carregado.")
        return
    
    # Reduzindo o tamanho do catálogo para teste
    catalog = catalog.sample(n=min(20, len(catalog)), random_state=42)
    logging.info(f"Iniciando processamento de {len(catalog)} curvas de luz...")
    
    # Processamento sequencial para depuração
    results = []
    for _, row in tqdm(catalog.iterrows(), total=len(catalog)):
        result = process_single_target(row)
        results.append(result)
        
    valid_results = [res for res in results if res is not None]
    logging.info(f"Total de alvos processados com sucesso: {len(valid_results)} de {len(catalog)}")
    
    if not valid_results:
        logging.error("Nenhum alvo processado com sucesso.")
        return
    
    local_views, global_views, labels = zip(*valid_results)
    X_local, X_global, y = np.array(local_views), np.array(global_views), np.array(labels)
    np.savez_compressed(TRAINING_DATASET_FILE, X_local=X_local, X_global=X_global, y=y)
    logging.info(f"Dataset de treinamento salvo com sucesso em: {TRAINING_DATASET_FILE}")
    logging.info(f"Dimensões: X_local {X_local.shape}, X_global {X_global.shape}, y {y.shape}")


if __name__ == "__main__":
    main()