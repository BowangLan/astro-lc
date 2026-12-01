//! JavaScript bindings only. Scientific arithmetic lives in astro-lightcurve.
use astro_lightcurve::bin::{bin_light_curve as bin_kernel, BinnedLightCurve};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn implementation_version() -> String {
    format!(
        "astro-lightcurve/{};astro-wasm/{}",
        astro_lightcurve::VERSION,
        env!("CARGO_PKG_VERSION")
    )
}

#[wasm_bindgen]
pub struct WasmBinnedLightCurve(BinnedLightCurve);

#[wasm_bindgen]
impl WasmBinnedLightCurve {
    // Getters copy into JS-owned typed arrays. No resident memory views escape.
    #[wasm_bindgen(getter)]
    pub fn time(&self) -> Vec<f64> {
        self.0.time.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn flux(&self) -> Vec<f64> {
        self.0.flux.clone()
    }
    #[wasm_bindgen(getter, js_name = fluxError)]
    pub fn flux_error(&self) -> Vec<f64> {
        self.0.flux_error.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn counts(&self) -> Vec<u32> {
        self.0.counts.clone()
    }
    #[wasm_bindgen(getter, js_name = memberOffsets)]
    pub fn member_offsets(&self) -> Vec<u32> {
        self.0.member_offsets.clone()
    }
    #[wasm_bindgen(getter, js_name = memberSourceIndices)]
    pub fn member_source_indices(&self) -> Vec<u32> {
        self.0.member_source_indices.clone()
    }
    #[wasm_bindgen(getter, js_name = binStart)]
    pub fn bin_start(&self) -> f64 {
        self.0.bin_start
    }
    #[wasm_bindgen(getter, js_name = binSize)]
    pub fn bin_size(&self) -> f64 {
        self.0.bin_size
    }
}

#[wasm_bindgen]
pub fn bin_light_curve(
    time: &[f64],
    flux: &[f64],
    errors: Option<Vec<f64>>,
    indices: &[u32],
    bin_size: f64,
) -> Result<WasmBinnedLightCurve, JsValue> {
    bin_kernel(time, flux, errors.as_deref(), indices, bin_size)
        .map(WasmBinnedLightCurve)
        .map_err(|error| JsValue::from_str(&error))
}
