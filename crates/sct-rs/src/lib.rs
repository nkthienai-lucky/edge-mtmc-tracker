//! Pure-Rust PyO3 SCT core (`edge_mtmc_sct_rs`) for edge-mtmc-tracker.

pub mod cbiou;
pub mod kalman;
pub mod lsap;
pub mod tracker;

use numpy::ndarray::{Array1, Array2};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayDescrMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyList, PySequence, PyTuple};

use kalman::{KalmanConfig, KalmanEngine};
use tracker::{RustSCTCore, TrackerConfig};

type PyMeanCov<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);
type PyMatchOutput = (Vec<(usize, usize)>, Vec<usize>, Vec<usize>);
type PyBboxAndFoot = ((f64, f64, f64, f64), (f64, f64));
type ActiveTrackTuple = (
    u64,
    (f64, f64, f64, f64),
    (f64, f64),
    f64,
    usize,
    &'static str,
    bool,
);
type ClosedEventTuple = (u64, i64, i64, u64);

fn is_bool_scalar(obj: &Bound<'_, PyAny>) -> bool {
    if obj.is_instance_of::<PyBool>() {
        return true;
    }
    let tp = obj.get_type();
    if let (Ok(mod_obj), Ok(name_obj)) = (tp.getattr("__module__"), tp.name()) {
        if let (Ok(mod_str), Ok(name_str)) = (mod_obj.extract::<String>(), name_obj.extract::<String>())
        {
            if mod_str == "numpy" && (name_str == "bool" || name_str == "bool_") {
                return true;
            }
        }
    }
    false
}

fn has_bool_element(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    if is_bool_scalar(obj) {
        return Ok(true);
    }
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        let dtype = arr.dtype();
        let kind = dtype.kind();
        if kind == b'b' {
            return Ok(true);
        }
        if kind == b'O' {
            let flat = arr.as_any().getattr("flat")?;
            for item in flat.try_iter()? {
                if has_bool_element(&item?)? {
                    return Ok(true);
                }
            }
        }
        return Ok(false);
    }
    if obj.is_instance_of::<pyo3::types::PyString>()
        || obj.is_instance_of::<pyo3::types::PyBytes>()
        || obj.is_instance_of::<pyo3::types::PyByteArray>()
    {
        return Ok(false);
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        if let Ok(seq) = obj.cast::<PySequence>() {
            let len = seq.len()?;
            for idx in 0..len {
                if has_bool_element(&seq.get_item(idx)?)? {
                    return Ok(true);
                }
            }
        }
        return Ok(false);
    }
    // Generic non-string Sequence (e.g., range, memoryview)
    if let Ok(seq) = obj.cast::<PySequence>() {
        let type_name = obj.get_type().name().map(|s| s.to_string()).unwrap_or_default();
        if type_name == "range" || type_name == "memoryview" {
            return Ok(false);
        }
        let len = seq.len()?;
        for idx in 0..len {
            if has_bool_element(&seq.get_item(idx)?)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn extract_finite_f64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    if is_bool_scalar(obj) {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a finite float, got boolean"
        )));
    }
    let val: f64 = obj
        .extract()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a finite float")))?;
    if !val.is_finite() {
        return Err(PyValueError::new_err(format!(
            "{name} must be finite, got {val}"
        )));
    }
    Ok(val)
}

fn extract_bool_strict(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<bool> {
    if !is_bool_scalar(obj) {
        return Err(PyTypeError::new_err(format!("{name} must be a bool")));
    }
    obj.is_truthy()
}

fn extract_i64_strict(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<i64> {
    if is_bool_scalar(obj) {
        return Err(PyTypeError::new_err(format!(
            "{name} must be an integer, got boolean"
        )));
    }
    if let Ok(v) = obj.extract::<i64>() {
        // Guard against Python float passed to extract::<i64>()? In PyO3 0.28, extract::<i64> rejects float,
        // so float falls through to the next branch.
        return Ok(v);
    }
    if let Ok(fv) = obj.extract::<f64>() {
        if !fv.is_finite() || fv.fract() != 0.0 {
            return Err(PyValueError::new_err(format!(
                "{name} must be an integer, got {fv}"
            )));
        }
        if fv < (i64::MIN as f64) || fv > (i64::MAX as f64) {
            return Err(PyValueError::new_err(format!(
                "{name} is out of i64 range"
            )));
        }
        return Ok(fv as i64);
    }
    Err(PyTypeError::new_err(format!("{name} must be an integer")))
}

fn to_f64_ndarray<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<PyReadonlyArray2<'py, f64>> {
    // Fast path for contiguous/non-contiguous float64 ndarray
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        return Ok(arr);
    }
    if has_bool_element(obj)? {
        return Err(PyTypeError::new_err(format!(
            "{name} must be numeric, got boolean element/dtype"
        )));
    }
    let np = py.import("numpy")?;
    let float64_dt = np.getattr("float64")?;
    let arr_any = np.call_method1("asarray", (obj, float64_dt))?;
    arr_any.extract::<PyReadonlyArray2<'py, f64>>().map_err(|_| {
        let shape_str = arr_any
            .getattr("shape")
            .and_then(|s| s.str())
            .map(|s| s.to_string())
            .unwrap_or_else(|_| "unknown".to_string());
        PyValueError::new_err(format!("{name} must have shape (N, 4), got {shape_str}"))
    })
}

fn extract_boxes_nx4(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<[f64; 4]>> {
    // Fast path: f64 (N, 4)
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr.shape();
        if shape[1] != 4 {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (N, 4), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let view = arr.as_array();
        let mut out = Vec::with_capacity(shape[0]);
        for row in view.rows() {
            let b = [row[0], row[1], row[2], row[3]];
            if !b.iter().all(|v| v.is_finite()) {
                return Err(PyValueError::new_err(format!(
                    "{name} must contain only finite coordinates"
                )));
            }
            out.push(b);
        }
        return Ok(out);
    }
    // Fast path: f32 (N, 4)
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let shape = arr.shape();
        if shape[1] != 4 {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (N, 4), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let view = arr.as_array();
        let mut out = Vec::with_capacity(shape[0]);
        for row in view.rows() {
            let b = [row[0] as f64, row[1] as f64, row[2] as f64, row[3] as f64];
            if !b.iter().all(|v| v.is_finite()) {
                return Err(PyValueError::new_err(format!(
                    "{name} must contain only finite coordinates"
                )));
            }
            out.push(b);
        }
        return Ok(out);
    }

    let arr = to_f64_ndarray(py, obj, name)?;
    let shape = arr.shape();
    if shape[1] != 4 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (N, 4), got ({}, {})",
            shape[0], shape[1]
        )));
    }
    let view = arr.as_array();
    let mut out = Vec::with_capacity(shape[0]);
    for row in view.rows() {
        let b = [row[0], row[1], row[2], row[3]];
        if !b.iter().all(|v| v.is_finite()) {
            return Err(PyValueError::new_err(format!(
                "{name} must contain only finite coordinates"
            )));
        }
        out.push(b);
    }
    Ok(out)
}

fn extract_1d_f64(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array().iter() {
            if !v.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "{name} must contain only finite values"
                )));
            }
            out.push(v);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array().iter() {
            let fv = v as f64;
            if !fv.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "{name} must contain only finite values"
                )));
            }
            out.push(fv);
        }
        return Ok(out);
    }
    if has_bool_element(obj)? {
        return Err(PyTypeError::new_err(format!(
            "{name} must be numeric, got boolean element/dtype"
        )));
    }
    let np = py.import("numpy")?;
    let float64_dt = np.getattr("float64")?;
    let arr_any = np.call_method1("asarray", (obj, float64_dt))?;
    let arr = arr_any.extract::<PyReadonlyArray1<'_, f64>>().map_err(|_| {
        let shape_str = arr_any
            .getattr("shape")
            .and_then(|s| s.str())
            .map(|s| s.to_string())
            .unwrap_or_else(|_| "unknown".to_string());
        PyValueError::new_err(format!("{name} must be 1D, got {shape_str}"))
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for &v in arr.as_array().iter() {
        if !v.is_finite() {
            return Err(PyValueError::new_err(format!(
                "{name} must contain only finite values"
            )));
        }
        out.push(v);
    }
    Ok(out)
}

fn extract_vec4(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; 4]> {
    let v = extract_1d_f64(py, obj, name)?;
    if v.len() != 4 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (4,), got ({},)",
            v.len()
        )));
    }
    Ok([v[0], v[1], v[2], v[3]])
}

fn extract_vec8(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; 8]> {
    let v = extract_1d_f64(py, obj, name)?;
    if v.len() != 8 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (8,), got ({},)",
            v.len()
        )));
    }
    Ok([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]])
}

fn extract_mat_2x3(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<[[f64; 3]; 2]> {
    let arr = if let Ok(a) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        a
    } else {
        if has_bool_element(obj)? {
            return Err(PyTypeError::new_err(format!(
                "{name} must be numeric, got boolean element/dtype"
            )));
        }
        let np = py.import("numpy")?;
        let float64_dt = np.getattr("float64")?;
        let arr_any = np.call_method1("asarray", (obj, float64_dt))?;
        arr_any.extract::<PyReadonlyArray2<'_, f64>>().map_err(|_| {
            PyValueError::new_err(format!("{name} must have shape (2, 3)"))
        })?
    };
    if arr.shape() != [2, 3] {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (2, 3), got ({}, {})",
            arr.shape()[0],
            arr.shape()[1]
        )));
    }
    let view = arr.as_array();
    let mut out = [[0.0_f64; 3]; 2];
    for r in 0..2 {
        for c in 0..3 {
            let val = view[[r, c]];
            if !val.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "{name} must contain only finite values"
                )));
            }
            out[r][c] = val;
        }
    }
    Ok(out)
}

fn extract_cov_8x8(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<[[f64; 8]; 8]> {
    let arr = if let Ok(a) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        a
    } else {
        if has_bool_element(obj)? {
            return Err(PyTypeError::new_err(format!(
                "{name} must be numeric, got boolean element/dtype"
            )));
        }
        let np = py.import("numpy")?;
        let float64_dt = np.getattr("float64")?;
        let arr_any = np.call_method1("asarray", (obj, float64_dt))?;
        arr_any.extract::<PyReadonlyArray2<'_, f64>>().map_err(|_| {
            PyValueError::new_err(format!("{name} must have shape (8, 8)"))
        })?
    };
    if arr.shape() != [8, 8] {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (8, 8), got ({}, {})",
            arr.shape()[0],
            arr.shape()[1]
        )));
    }
    let view = arr.as_array();
    let mut out = [[0.0_f64; 8]; 8];
    for r in 0..8 {
        for c in 0..8 {
            let val = view[[r, c]];
            if !val.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "{name} must contain only finite values"
                )));
            }
            out[r][c] = val;
        }
    }
    Ok(out)
}

fn extract_cls_ids(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<Option<usize>>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(arr
            .as_array()
            .iter()
            .map(|&v| {
                if v >= 0 && (v as usize) < tracker::NUM_CANONICAL_CLASSES {
                    Some(v as usize)
                } else {
                    None
                }
            })
            .collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(arr
            .as_array()
            .iter()
            .map(|&v| {
                if v >= 0 && (v as usize) < tracker::NUM_CANONICAL_CLASSES {
                    Some(v as usize)
                } else {
                    None
                }
            })
            .collect());
    }
    if has_bool_element(obj)? {
        return Err(PyTypeError::new_err(format!(
            "{name} must be numeric, got boolean element/dtype"
        )));
    }
    let np = py.import("numpy")?;
    let float64_dt = np.getattr("float64")?;
    let arr_any = np.call_method1("asarray", (obj, float64_dt))?;
    let arr = arr_any.extract::<PyReadonlyArray1<'_, f64>>().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a 1D array"))
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for &fv in arr.as_array().iter() {
        if !fv.is_finite() {
            return Err(PyValueError::new_err(format!(
                "{name} must contain finite values only"
            )));
        }
        if fv.fract() == 0.0 && fv >= 0.0 && fv < (tracker::NUM_CANONICAL_CLASSES as f64) {
            out.push(Some(fv as usize));
        } else {
            out.push(None);
        }
    }
    Ok(out)
}

fn mean_cov_to_py<'py>(
    py: Python<'py>,
    mean: [f64; 8],
    cov: [[f64; 8]; 8],
) -> PyResult<PyMeanCov<'py>> {
    let mean_arr = Array1::from_vec(mean.to_vec()).into_pyarray(py);
    let mut cov_flat = Vec::with_capacity(64);
    for row in &cov {
        cov_flat.extend_from_slice(row);
    }
    let cov_arr = Array2::from_shape_vec((8, 8), cov_flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py);
    Ok((mean_arr, cov_arr))
}

#[pyfunction]
fn compute_iou_matrix<'py>(
    py: Python<'py>,
    boxes_a: &Bound<'py, PyAny>,
    boxes_b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a = extract_boxes_nx4(py, boxes_a, "boxes_a")?;
    let b = extract_boxes_nx4(py, boxes_b, "boxes_b")?;
    let n = a.len();
    let m = b.len();
    let data = cbiou::compute_iou_matrix(&a, &b).map_err(PyValueError::new_err)?;
    let arr = Array2::from_shape_vec((n, m), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (boxes_a, boxes_b, beta=None))]
fn compute_biou_matrix<'py>(
    py: Python<'py>,
    boxes_a: &Bound<'py, PyAny>,
    boxes_b: &Bound<'py, PyAny>,
    beta: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a = extract_boxes_nx4(py, boxes_a, "boxes_a")?;
    let b = extract_boxes_nx4(py, boxes_b, "boxes_b")?;
    let beta_val = match beta {
        None => 0.0,
        Some(obj) => extract_finite_f64(obj, "beta")?,
    };
    let n = a.len();
    let m = b.len();
    let data = cbiou::compute_biou_matrix(&a, &b, beta_val).map_err(PyValueError::new_err)?;
    let arr = Array2::from_shape_vec((n, m), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
fn compute_size_ratio_rejection<'py>(
    py: Python<'py>,
    boxes_a: &Bound<'py, PyAny>,
    boxes_b: &Bound<'py, PyAny>,
    size_ratio_max: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let a = extract_boxes_nx4(py, boxes_a, "boxes_a")?;
    let b = extract_boxes_nx4(py, boxes_b, "boxes_b")?;
    let limit = if size_ratio_max.is_none() {
        None
    } else {
        Some(extract_finite_f64(size_ratio_max, "size_ratio_max")?)
    };
    let n = a.len();
    let m = b.len();
    let data = cbiou::compute_size_ratio_rejection(&a, &b, limit).map_err(PyValueError::new_err)?;
    let arr = Array2::from_shape_vec((n, m), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (boxes_a, boxes_b, beta=None, min_biou=None, size_ratio_max=None))]
fn linear_match<'py>(
    py: Python<'py>,
    boxes_a: &Bound<'py, PyAny>,
    boxes_b: &Bound<'py, PyAny>,
    beta: Option<&Bound<'py, PyAny>>,
    min_biou: Option<&Bound<'py, PyAny>>,
    size_ratio_max: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyMatchOutput> {
    let a = extract_boxes_nx4(py, boxes_a, "boxes_a")?;
    let b = extract_boxes_nx4(py, boxes_b, "boxes_b")?;
    let beta_val = match beta {
        None => 0.0,
        Some(obj) => extract_finite_f64(obj, "beta")?,
    };
    let min_biou_val = match min_biou {
        None => 0.20,
        Some(obj) => extract_finite_f64(obj, "min_biou")?,
    };
    let ratio_val = match size_ratio_max {
        None => Some(2.5),
        Some(obj) if obj.is_none() => None,
        Some(obj) => Some(extract_finite_f64(obj, "size_ratio_max")?),
    };
    cbiou::linear_match(&a, &b, beta_val, min_biou_val, ratio_val).map_err(PyValueError::new_err)
}

#[pyfunction]
fn warp_kalman_state<'py>(
    py: Python<'py>,
    mean: &Bound<'py, PyAny>,
    cov: &Bound<'py, PyAny>,
    warp_matrix: &Bound<'py, PyAny>,
) -> PyResult<PyMeanCov<'py>> {
    let m = extract_vec8(py, mean, "mean")?;
    let c = extract_cov_8x8(py, cov, "cov")?;
    let w = extract_mat_2x3(py, warp_matrix, "warp_matrix")?;
    let (m_out, c_out) =
        kalman::warp_kalman_state(m, c, w).map_err(PyValueError::new_err)?;
    mean_cov_to_py(py, m_out, c_out)
}

#[pyclass(name = "PyKalmanEngine")]
pub struct PyKalmanEngine {
    engine: KalmanEngine,
}

#[pymethods]
impl PyKalmanEngine {
    #[new]
    #[pyo3(signature = (
        use_nsa_kalman=None,
        nsa_alpha_min=None,
        nsa_alpha_max=None,
        coasting_velocity_damping=None,
        sigma_p=None,
        sigma_s=None,
        sigma_qp=None,
        sigma_qs=None,
        sigma_qv=None,
        sigma_qvs=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        use_nsa_kalman: Option<&Bound<'_, PyAny>>,
        nsa_alpha_min: Option<&Bound<'_, PyAny>>,
        nsa_alpha_max: Option<&Bound<'_, PyAny>>,
        coasting_velocity_damping: Option<&Bound<'_, PyAny>>,
        sigma_p: Option<&Bound<'_, PyAny>>,
        sigma_s: Option<&Bound<'_, PyAny>>,
        sigma_qp: Option<&Bound<'_, PyAny>>,
        sigma_qs: Option<&Bound<'_, PyAny>>,
        sigma_qv: Option<&Bound<'_, PyAny>>,
        sigma_qvs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut cfg = KalmanConfig::default();
        if let Some(v) = use_nsa_kalman {
            cfg.use_nsa_kalman = extract_bool_strict(v, "use_nsa_kalman")?;
        }
        if let Some(v) = nsa_alpha_min {
            cfg.nsa_alpha_min = extract_finite_f64(v, "nsa_alpha_min")?;
        }
        if let Some(v) = nsa_alpha_max {
            cfg.nsa_alpha_max = extract_finite_f64(v, "nsa_alpha_max")?;
        }
        if let Some(v) = coasting_velocity_damping {
            cfg.coasting_velocity_damping = extract_finite_f64(v, "coasting_velocity_damping")?;
        }
        if let Some(v) = sigma_p {
            cfg.sigma_p = extract_finite_f64(v, "sigma_p")?;
        }
        if let Some(v) = sigma_s {
            cfg.sigma_s = extract_finite_f64(v, "sigma_s")?;
        }
        if let Some(v) = sigma_qp {
            cfg.sigma_qp = extract_finite_f64(v, "sigma_qp")?;
        }
        if let Some(v) = sigma_qs {
            cfg.sigma_qs = extract_finite_f64(v, "sigma_qs")?;
        }
        if let Some(v) = sigma_qv {
            cfg.sigma_qv = extract_finite_f64(v, "sigma_qv")?;
        }
        if let Some(v) = sigma_qvs {
            cfg.sigma_qvs = extract_finite_f64(v, "sigma_qvs")?;
        }
        let engine = KalmanEngine::new(cfg).map_err(PyValueError::new_err)?;
        Ok(Self { engine })
    }

    fn initiate<'py>(
        &self,
        py: Python<'py>,
        z_xc_yc_w_h: &Bound<'py, PyAny>,
    ) -> PyResult<PyMeanCov<'py>> {
        let z = extract_vec4(py, z_xc_yc_w_h, "z_xc_yc_w_h")?;
        let (m, c) = self.engine.initiate(z).map_err(PyValueError::new_err)?;
        mean_cov_to_py(py, m, c)
    }

    #[pyo3(signature = (mean, cov, is_lost=None, coasting_velocity_damping=None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        mean: &Bound<'py, PyAny>,
        cov: &Bound<'py, PyAny>,
        is_lost: Option<&Bound<'py, PyAny>>,
        coasting_velocity_damping: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<PyMeanCov<'py>> {
        let m = extract_vec8(py, mean, "mean")?;
        let c = extract_cov_8x8(py, cov, "cov")?;
        let lost_flag = match is_lost {
            None => false,
            Some(v) => extract_bool_strict(v, "is_lost")?,
        };
        let damping = match coasting_velocity_damping {
            None => None,
            Some(v) if v.is_none() => None,
            Some(v) => Some(extract_finite_f64(v, "coasting_velocity_damping")?),
        };
        let (m_out, c_out) = self
            .engine
            .predict(m, c, lost_flag, damping)
            .map_err(PyValueError::new_err)?;
        mean_cov_to_py(py, m_out, c_out)
    }

    #[pyo3(signature = (mean, cov, z_xc_yc_w_h, conf=None))]
    fn update<'py>(
        &self,
        py: Python<'py>,
        mean: &Bound<'py, PyAny>,
        cov: &Bound<'py, PyAny>,
        z_xc_yc_w_h: &Bound<'py, PyAny>,
        conf: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<PyMeanCov<'py>> {
        let m = extract_vec8(py, mean, "mean")?;
        let c = extract_cov_8x8(py, cov, "cov")?;
        let z = extract_vec4(py, z_xc_yc_w_h, "z_xc_yc_w_h")?;
        let conf_val = match conf {
            None => 1.0,
            Some(v) => extract_finite_f64(v, "conf")?,
        };
        let (m_out, c_out) = self
            .engine
            .update(m, c, z, conf_val)
            .map_err(PyValueError::new_err)?;
        mean_cov_to_py(py, m_out, c_out)
    }

    #[staticmethod]
    #[pyo3(name = "warp_kalman_state")]
    fn warp_kalman_state_static<'py>(
        py: Python<'py>,
        mean: &Bound<'py, PyAny>,
        cov: &Bound<'py, PyAny>,
        warp_matrix: &Bound<'py, PyAny>,
    ) -> PyResult<PyMeanCov<'py>> {
        warp_kalman_state(py, mean, cov, warp_matrix)
    }

    #[staticmethod]
    fn mean_to_xyxy<'py>(
        py: Python<'py>,
        mean: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let m = extract_vec8(py, mean, "mean")?;
        let xyxy = kalman::mean_to_xyxy(m).map_err(PyValueError::new_err)?;
        Ok(Array1::from_vec(xyxy.to_vec()).into_pyarray(py))
    }

    #[staticmethod]
    fn mean_to_bbox_xywh_and_foot(
        py: Python<'_>,
        mean: &Bound<'_, PyAny>,
    ) -> PyResult<PyBboxAndFoot> {
        let m = extract_vec8(py, mean, "mean")?;
        kalman::mean_to_bbox_xywh_and_foot(m).map_err(PyValueError::new_err)
    }
}

#[pyclass(name = "PyRustSCTCore")]
pub struct PyRustSCTCore {
    core: RustSCTCore,
}

#[pymethods]
impl PyRustSCTCore {
    #[new]
    #[pyo3(signature = (
        conf_low=None,
        track_activation_threshold=None,
        high_conf_det_threshold=None,
        minimum_consecutive_frames=None,
        frame_rate=None,
        lost_track_buffer=None,
        buffer_seconds=None,
        cbiou_beta1=None,
        cbiou_beta2=None,
        size_ratio_max=None,
        stage1_iou_threshold=None,
        stage2_iou_threshold=None,
        stage3_iou_threshold=None,
        tentative_iou_threshold=None,
        occlusion_iou_threshold=None,
        use_nsa_kalman=None,
        nsa_alpha_min=None,
        nsa_alpha_max=None,
        coasting_velocity_damping=None,
        sigma_p=None,
        sigma_s=None,
        sigma_qp=None,
        sigma_qs=None,
        sigma_qv=None,
        sigma_qvs=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        conf_low: Option<&Bound<'_, PyAny>>,
        track_activation_threshold: Option<&Bound<'_, PyAny>>,
        high_conf_det_threshold: Option<&Bound<'_, PyAny>>,
        minimum_consecutive_frames: Option<&Bound<'_, PyAny>>,
        frame_rate: Option<&Bound<'_, PyAny>>,
        lost_track_buffer: Option<&Bound<'_, PyAny>>,
        buffer_seconds: Option<&Bound<'_, PyAny>>,
        cbiou_beta1: Option<&Bound<'_, PyAny>>,
        cbiou_beta2: Option<&Bound<'_, PyAny>>,
        size_ratio_max: Option<&Bound<'_, PyAny>>,
        stage1_iou_threshold: Option<&Bound<'_, PyAny>>,
        stage2_iou_threshold: Option<&Bound<'_, PyAny>>,
        stage3_iou_threshold: Option<&Bound<'_, PyAny>>,
        tentative_iou_threshold: Option<&Bound<'_, PyAny>>,
        occlusion_iou_threshold: Option<&Bound<'_, PyAny>>,
        use_nsa_kalman: Option<&Bound<'_, PyAny>>,
        nsa_alpha_min: Option<&Bound<'_, PyAny>>,
        nsa_alpha_max: Option<&Bound<'_, PyAny>>,
        coasting_velocity_damping: Option<&Bound<'_, PyAny>>,
        sigma_p: Option<&Bound<'_, PyAny>>,
        sigma_s: Option<&Bound<'_, PyAny>>,
        sigma_qp: Option<&Bound<'_, PyAny>>,
        sigma_qs: Option<&Bound<'_, PyAny>>,
        sigma_qv: Option<&Bound<'_, PyAny>>,
        sigma_qvs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut cfg = TrackerConfig::default();
        if let Some(v) = conf_low {
            cfg.conf_low = extract_finite_f64(v, "conf_low")?;
        }
        if let Some(v) = track_activation_threshold {
            cfg.track_activation_threshold = extract_finite_f64(v, "track_activation_threshold")?;
        }
        if let Some(v) = high_conf_det_threshold {
            cfg.high_conf_det_threshold = extract_finite_f64(v, "high_conf_det_threshold")?;
        }
        if let Some(v) = minimum_consecutive_frames {
            let iv = extract_i64_strict(v, "minimum_consecutive_frames")?;
            if iv < 1 {
                return Err(PyValueError::new_err(format!(
                    "minimum_consecutive_frames must be >= 1, got {iv}"
                )));
            }
            cfg.minimum_consecutive_frames = iv as usize;
        }
        if let Some(v) = frame_rate {
            cfg.frame_rate = extract_finite_f64(v, "frame_rate")?;
        }
        if let Some(v) = lost_track_buffer {
            if !v.is_none() {
                let iv = extract_i64_strict(v, "lost_track_buffer")?;
                if iv < 0 {
                    return Err(PyValueError::new_err(format!(
                        "lost_track_buffer must be >= 0, got {iv}"
                    )));
                }
                cfg.lost_track_buffer = Some(iv as usize);
            }
        }
        if let Some(v) = buffer_seconds {
            if !v.is_none() {
                cfg.buffer_seconds = Some(extract_finite_f64(v, "buffer_seconds")?);
            }
        }
        if let Some(v) = cbiou_beta1 {
            cfg.cbiou_beta1 = extract_finite_f64(v, "cbiou_beta1")?;
        }
        if let Some(v) = cbiou_beta2 {
            cfg.cbiou_beta2 = extract_finite_f64(v, "cbiou_beta2")?;
        }
        if let Some(v) = size_ratio_max {
            cfg.size_ratio_max = if v.is_none() {
                None
            } else {
                Some(extract_finite_f64(v, "size_ratio_max")?)
            };
        }
        if let Some(v) = stage1_iou_threshold {
            cfg.stage1_iou_threshold = extract_finite_f64(v, "stage1_iou_threshold")?;
        }
        if let Some(v) = stage2_iou_threshold {
            cfg.stage2_iou_threshold = extract_finite_f64(v, "stage2_iou_threshold")?;
        }
        if let Some(v) = stage3_iou_threshold {
            cfg.stage3_iou_threshold = extract_finite_f64(v, "stage3_iou_threshold")?;
        }
        if let Some(v) = tentative_iou_threshold {
            cfg.tentative_iou_threshold = extract_finite_f64(v, "tentative_iou_threshold")?;
        }
        if let Some(v) = occlusion_iou_threshold {
            cfg.occlusion_iou_threshold = extract_finite_f64(v, "occlusion_iou_threshold")?;
        }
        if let Some(v) = use_nsa_kalman {
            cfg.kalman.use_nsa_kalman = extract_bool_strict(v, "use_nsa_kalman")?;
        }
        if let Some(v) = nsa_alpha_min {
            cfg.kalman.nsa_alpha_min = extract_finite_f64(v, "nsa_alpha_min")?;
        }
        if let Some(v) = nsa_alpha_max {
            cfg.kalman.nsa_alpha_max = extract_finite_f64(v, "nsa_alpha_max")?;
        }
        if let Some(v) = coasting_velocity_damping {
            cfg.kalman.coasting_velocity_damping =
                extract_finite_f64(v, "coasting_velocity_damping")?;
        }
        if let Some(v) = sigma_p {
            cfg.kalman.sigma_p = extract_finite_f64(v, "sigma_p")?;
        }
        if let Some(v) = sigma_s {
            cfg.kalman.sigma_s = extract_finite_f64(v, "sigma_s")?;
        }
        if let Some(v) = sigma_qp {
            cfg.kalman.sigma_qp = extract_finite_f64(v, "sigma_qp")?;
        }
        if let Some(v) = sigma_qs {
            cfg.kalman.sigma_qs = extract_finite_f64(v, "sigma_qs")?;
        }
        if let Some(v) = sigma_qv {
            cfg.kalman.sigma_qv = extract_finite_f64(v, "sigma_qv")?;
        }
        if let Some(v) = sigma_qvs {
            cfg.kalman.sigma_qvs = extract_finite_f64(v, "sigma_qvs")?;
        }

        let core = RustSCTCore::new(cfg).map_err(PyValueError::new_err)?;
        Ok(Self { core })
    }

    #[getter]
    fn frame_rate(&self) -> f64 {
        self.core.frame_rate()
    }

    #[getter]
    fn lost_track_buffer(&self) -> usize {
        self.core.lost_track_buffer()
    }

    #[getter]
    fn alive_track_count(&self) -> usize {
        self.core.alive_track_count()
    }

    #[getter]
    fn pending_track_count(&self) -> usize {
        self.core.pending_track_count()
    }

    #[pyo3(signature = (bboxes_xyxy, scores, cls_ids, ts_ms, frame_id=None, warp_matrix=None))]
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        py: Python<'_>,
        bboxes_xyxy: &Bound<'_, PyAny>,
        scores: &Bound<'_, PyAny>,
        cls_ids: &Bound<'_, PyAny>,
        ts_ms: &Bound<'_, PyAny>,
        frame_id: Option<&Bound<'_, PyAny>>,
        warp_matrix: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Vec<ActiveTrackTuple>, Vec<ClosedEventTuple>)> {
        if let Some(fid) = frame_id {
            if !fid.is_none() {
                let _ = extract_i64_strict(fid, "frame_id")?;
            }
        }
        let ts_val = extract_i64_strict(ts_ms, "ts_ms")?;
        if ts_val < 0 {
            return Err(PyValueError::new_err(format!(
                "ts_ms must be >= 0, got {ts_val}"
            )));
        }
        let warp = match warp_matrix {
            None => None,
            Some(w) if w.is_none() => None,
            Some(w) => Some(extract_mat_2x3(py, w, "warp_matrix")?),
        };
        let boxes = extract_boxes_nx4(py, bboxes_xyxy, "detections.xyxy")?;
        let confs = extract_1d_f64(py, scores, "detections.conf")?;
        let cids = extract_cls_ids(py, cls_ids, "detections.cls_id")?;

        let (active, closed) = self
            .core
            .step(&boxes, &confs, &cids, ts_val, warp)
            .map_err(PyValueError::new_err)?;

        let active_tuples = active
            .into_iter()
            .map(|a| {
                (
                    a.local_id,
                    a.bbox_xywh,
                    a.foot_xy,
                    a.conf,
                    a.cls_id,
                    a.cls_name,
                    a.is_occluded,
                )
            })
            .collect();
        let closed_tuples = closed
            .into_iter()
            .map(|c| (c.local_id, c.start_ts_ms, c.end_ts_ms, c.total_frames))
            .collect();
        Ok((active_tuples, closed_tuples))
    }

    fn flush_closed(&mut self) -> Vec<ClosedEventTuple> {
        self.core
            .flush_closed()
            .into_iter()
            .map(|c| (c.local_id, c.start_ts_ms, c.end_ts_ms, c.total_frames))
            .collect()
    }

    fn reset(&mut self) {
        self.core.reset();
    }
}

/// Python module `edge_mtmc_sct_rs`.
#[pymodule]
fn edge_mtmc_sct_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compute_iou_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(compute_biou_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(compute_size_ratio_rejection, m)?)?;
    m.add_function(wrap_pyfunction!(linear_match, m)?)?;
    m.add_function(wrap_pyfunction!(warp_kalman_state, m)?)?;
    m.add_class::<PyKalmanEngine>()?;
    m.add_class::<PyRustSCTCore>()?;
    Ok(())
}
