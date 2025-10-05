from scipy.signal import medfilt
import numpy as np

def detrend_lightcurve(flux: np.ndarray, kernel: int = 801) -> np.ndarray:
    # Convert MaskedNDArray to regular numpy array if needed
    if hasattr(flux, 'mask'):
        flux = flux.filled(fill_value=np.nan)
    
    # Ensure we're working with numpy array
    flux = np.asarray(flux)
    
    if len(flux) < kernel:
        kernel = len(flux) // 2 * 2 + 1
    
    # Use reflection padding manually instead of np.pad
    pad_size = kernel // 2
    left_pad = flux[pad_size:0:-1]
    right_pad = flux[-2:-pad_size-2:-1]
    flux_padded = np.concatenate([left_pad, flux, right_pad])
    
    trend = medfilt(flux_padded, kernel_size=kernel)[pad_size:-pad_size]
    return flux / trend

def normalize_lightcurve(flux: np.ndarray) -> np.ndarray:
    # Convert MaskedNDArray to regular numpy array if needed
    if hasattr(flux, 'mask'):
        flux = flux.filled(fill_value=np.nan)
    
    flux = np.asarray(flux)
    flux = flux - np.nanmedian(flux)
    flux = flux / np.nanstd(flux)
    return flux

def create_views(time: np.ndarray, flux: np.ndarray, tce: dict, local_bins, global_bins):
    # Convert MaskedNDArray to regular numpy array if needed
    if hasattr(time, 'mask'):
        time = time.filled(fill_value=np.nan)
    if hasattr(flux, 'mask'):
        flux = flux.filled(fill_value=np.nan)
    
    time = np.asarray(time)
    flux = np.asarray(flux)
    
    period = tce['period']
    t0 = tce['t0']
    duration = tce['duration']

    phase_global = (time - t0) / period % 1
    bins_global = np.linspace(0, 1, global_bins + 1)
    binned_flux_global, _ = np.histogram(phase_global, bins=bins_global, weights=flux)
    binned_counts_global, _ = np.histogram(phase_global, bins=bins_global)
    global_view = binned_flux_global / (binned_counts_global + 1e-9)

    phase_local = (time - t0 + 0.5 * period) % period - 0.5 * period
    in_transit_mask = np.abs(phase_local) < duration * 2
    phase_in_transit = phase_local[in_transit_mask]
    flux_in_transit = flux[in_transit_mask]

    bins_local = np.linspace(-duration * 2, duration * 2, local_bins + 1)
    binned_flux_local, _ = np.histogram(phase_in_transit, bins=bins_local, weights=flux_in_transit)
    binned_counts_local, _ = np.histogram(phase_in_transit, bins=bins_local)
    local_view = binned_flux_local / (binned_counts_local + 1e-9)

    local_view = normalize_lightcurve(np.nan_to_num(local_view))
    global_view = normalize_lightcurve(np.nan_to_num(global_view))

    return local_view, global_view
