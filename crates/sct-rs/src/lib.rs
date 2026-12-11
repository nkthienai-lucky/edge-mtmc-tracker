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
        if let (Ok(mod_str), Ok(name_str)) =
            (mod_obj.extract::<String>(), name_obj.extract::<String>())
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
        let type_name = obj
            .get_type()
            .name()
            .map(|s| s.to_string())
            .unwrap_or_default();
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
    if has_bool_element(obj)? {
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

const I64_MAX_BOUND_F64: f64 = 9223372036854775808.0;

fn extract_i64_strict(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<i64> {
    if has_bool_element(obj)? {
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
        if fv < (i64::MIN as f64) || fv >= I64_MAX_BOUND_F64 {
            return Err(PyValueError::new_err(format!("{name} is out of i64 range")));
        }
        return Ok(fv as i64);
    }
    Err(PyTypeError::new_err(format!("{name} must be an integer")))
}

struct StrictF64(f64);

impl<'a, 'py> FromPyObject<'a, 'py> for StrictF64 {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        Ok(Self(extract_finite_f64(&obj, "argument")?))
    }
}

struct StrictOptF64(Option<f64>);

impl<'a, 'py> FromPyObject<'a, 'py> for StrictOptF64 {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        if obj.is_none() {
            Ok(Self(None))
        } else {
            Ok(Self(Some(extract_finite_f64(&obj, "argument")?)))
        }
    }
}

struct StrictBool(bool);

impl<'a, 'py> FromPyObject<'a, 'py> for StrictBool {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        Ok(Self(extract_bool_strict(&obj, "argument")?))
    }
}

struct StrictI64(i64);

impl<'a, 'py> FromPyObject<'a, 'py> for StrictI64 {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        Ok(Self(extract_i64_strict(&obj, "argument")?))
    }
}

struct StrictOptI64(Option<i64>);

impl<'a, 'py> FromPyObject<'a, 'py> for StrictOptI64 {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        if obj.is_none() {
            Ok(Self(None))
        } else {
            Ok(Self(Some(extract_i64_strict(&obj, "argument")?)))
        }
    }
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
    arr_any
        .extract::<PyReadonlyArray2<'py, f64>>()
        .map_err(|_| {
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
    let arr = arr_any
        .extract::<PyReadonlyArray1<'_, f64>>()
        .map_err(|_| {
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

fn extract_mat_2x3(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<[[f64; 3]; 2]> {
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
        arr_any
            .extract::<PyReadonlyArray2<'_, f64>>()
            .map_err(|_| PyValueError::new_err(format!("{name} must have shape (2, 3)")))?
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

fn extract_cov_8x8(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<[[f64; 8]; 8]> {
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
        arr_any
            .extract::<PyReadonlyArray2<'_, f64>>()
            .map_err(|_| PyValueError::new_err(format!("{name} must have shape (8, 8)")))?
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
    let arr = arr_any
        .extract::<PyReadonlyArray1<'_, f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D array")))?;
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
    let arr =
        Array2::from_shape_vec((n, m), data).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (boxes_a, boxes_b, beta = StrictF64(0.0)))]
fn compute_biou_matrix<'py>(
    py: Python<'py>,
    boxes_a: &Bound<'py, PyAny>,
    boxes_b: &Bound<'py, PyAny>,
    beta: StrictF64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a = extract_boxes_nx4(py, boxes_a, "boxes_a")?;
    let b = extract_boxes_nx4(py, boxes_b, "boxes_b")?;
    let n = a.len();
    let m = b.len();
    let data = cbiou::compute_biou_matrix(&a, &b, beta.0).map_err(PyValueError::new_err)?;
    let arr =
        Array2::from_shape_vec((n, m), data).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
fn compute_size_ratio_rejection<'py>(
    py: Python<'py>,
    boxes_a: &Bound<'py, PyAny>,
    boxes_b: &Bound<'py, PyAny>,
    size_ratio_max: StrictOptF64,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let a = extract_boxes_nx4(py, boxes_a, "boxes_a")?;
    let b = extract_boxes_nx4(py, boxes_b, "boxes_b")?;
    let n = a.len();
    let m = b.len();
    let data = cbiou::compute_size_ratio_rejection(&a, &b, size_ratio_max.0)
        .map_err(PyValueError::new_err)?;
    let arr =
        Array2::from_shape_vec((n, m), data).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (boxes_a, boxes_b, beta = StrictF64(0.0), min_biou = StrictF64(0.20), size_ratio_max = StrictOptF64(Some(2.5))))]
fn linear_match<'py>(
    py: Python<'py>,
    boxes_a: &Bound<'py, PyAny>,
    boxes_b: &Bound<'py, PyAny>,
    beta: StrictF64,
    min_biou: StrictF64,
    size_ratio_max: StrictOptF64,
) -> PyResult<PyMatchOutput> {
    let a = extract_boxes_nx4(py, boxes_a, "boxes_a")?;
    let b = extract_boxes_nx4(py, boxes_b, "boxes_b")?;
    cbiou::linear_match(&a, &b, beta.0, min_biou.0, size_ratio_max.0).map_err(PyValueError::new_err)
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
    let (m_out, c_out) = kalman::warp_kalman_state(m, c, w).map_err(PyValueError::new_err)?;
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
        use_nsa_kalman = StrictBool(true),
        nsa_alpha_min = StrictF64(0.15),
        nsa_alpha_max = StrictF64(4.0),
        coasting_velocity_damping = StrictF64(0.5),
        sigma_p = StrictF64(0.05),
        sigma_s = StrictF64(0.05),
        sigma_qp = StrictF64(0.05),
        sigma_qs = StrictF64(0.05),
        sigma_qv = StrictF64(0.00625),
        sigma_qvs = StrictF64(0.00625)
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        use_nsa_kalman: StrictBool,
        nsa_alpha_min: StrictF64,
        nsa_alpha_max: StrictF64,
        coasting_velocity_damping: StrictF64,
        sigma_p: StrictF64,
        sigma_s: StrictF64,
        sigma_qp: StrictF64,
        sigma_qs: StrictF64,
        sigma_qv: StrictF64,
        sigma_qvs: StrictF64,
    ) -> PyResult<Self> {
        let cfg = KalmanConfig {
            use_nsa_kalman: use_nsa_kalman.0,
            nsa_alpha_min: nsa_alpha_min.0,
            nsa_alpha_max: nsa_alpha_max.0,
            coasting_velocity_damping: coasting_velocity_damping.0,
            sigma_p: sigma_p.0,
            sigma_s: sigma_s.0,
            sigma_qp: sigma_qp.0,
            sigma_qs: sigma_qs.0,
            sigma_qv: sigma_qv.0,
            sigma_qvs: sigma_qvs.0,
        };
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

    #[pyo3(signature = (mean, cov, is_lost = StrictBool(false), coasting_velocity_damping = StrictOptF64(None)))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        mean: &Bound<'py, PyAny>,
        cov: &Bound<'py, PyAny>,
        is_lost: StrictBool,
        coasting_velocity_damping: StrictOptF64,
    ) -> PyResult<PyMeanCov<'py>> {
        let m = extract_vec8(py, mean, "mean")?;
        let c = extract_cov_8x8(py, cov, "cov")?;
        let (m_out, c_out) = self
            .engine
            .predict(m, c, is_lost.0, coasting_velocity_damping.0)
            .map_err(PyValueError::new_err)?;
        mean_cov_to_py(py, m_out, c_out)
    }

    #[pyo3(signature = (mean, cov, z_xc_yc_w_h, conf = StrictF64(1.0)))]
    fn update<'py>(
        &self,
        py: Python<'py>,
        mean: &Bound<'py, PyAny>,
        cov: &Bound<'py, PyAny>,
        z_xc_yc_w_h: &Bound<'py, PyAny>,
        conf: StrictF64,
    ) -> PyResult<PyMeanCov<'py>> {
        let m = extract_vec8(py, mean, "mean")?;
        let c = extract_cov_8x8(py, cov, "cov")?;
        let z = extract_vec4(py, z_xc_yc_w_h, "z_xc_yc_w_h")?;
        let (m_out, c_out) = self
            .engine
            .update(m, c, z, conf.0)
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
        conf_low = StrictF64(0.15),
        track_activation_threshold = StrictF64(0.55),
        high_conf_det_threshold = StrictF64(0.55),
        minimum_consecutive_frames = StrictI64(3),
        frame_rate = StrictF64(30.0),
        lost_track_buffer = StrictOptI64(None),
        buffer_seconds = StrictOptF64(None),
        cbiou_beta1 = StrictF64(0.50),
        cbiou_beta2 = StrictF64(0.85),
        size_ratio_max = StrictOptF64(Some(2.5)),
        stage1_iou_threshold = StrictF64(0.20),
        stage2_iou_threshold = StrictF64(0.15),
        stage3_iou_threshold = StrictF64(0.20),
        tentative_iou_threshold = StrictF64(0.20),
        occlusion_iou_threshold = StrictF64(0.30),
        use_nsa_kalman = StrictBool(true),
        nsa_alpha_min = StrictF64(0.15),
        nsa_alpha_max = StrictF64(4.0),
        coasting_velocity_damping = StrictF64(0.5),
        sigma_p = StrictF64(0.05),
        sigma_s = StrictF64(0.05),
        sigma_qp = StrictF64(0.05),
        sigma_qs = StrictF64(0.05),
        sigma_qv = StrictF64(0.00625),
        sigma_qvs = StrictF64(0.00625)
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        conf_low: StrictF64,
        track_activation_threshold: StrictF64,
        high_conf_det_threshold: StrictF64,
        minimum_consecutive_frames: StrictI64,
        frame_rate: StrictF64,
        lost_track_buffer: StrictOptI64,
        buffer_seconds: StrictOptF64,
        cbiou_beta1: StrictF64,
        cbiou_beta2: StrictF64,
        size_ratio_max: StrictOptF64,
        stage1_iou_threshold: StrictF64,
        stage2_iou_threshold: StrictF64,
        stage3_iou_threshold: StrictF64,
        tentative_iou_threshold: StrictF64,
        occlusion_iou_threshold: StrictF64,
        use_nsa_kalman: StrictBool,
        nsa_alpha_min: StrictF64,
        nsa_alpha_max: StrictF64,
        coasting_velocity_damping: StrictF64,
        sigma_p: StrictF64,
        sigma_s: StrictF64,
        sigma_qp: StrictF64,
        sigma_qs: StrictF64,
        sigma_qv: StrictF64,
        sigma_qvs: StrictF64,
    ) -> PyResult<Self> {
        if minimum_consecutive_frames.0 < 1 {
            return Err(PyValueError::new_err(format!(
                "minimum_consecutive_frames must be >= 1, got {}",
                minimum_consecutive_frames.0
            )));
        }
        let ltb = match lost_track_buffer.0 {
            None => None,
            Some(iv) => {
                if iv < 0 {
                    return Err(PyValueError::new_err(format!(
                        "lost_track_buffer must be >= 0, got {iv}"
                    )));
                }
                Some(iv as usize)
            }
        };

        let cfg = TrackerConfig {
            conf_low: conf_low.0,
            track_activation_threshold: track_activation_threshold.0,
            high_conf_det_threshold: high_conf_det_threshold.0,
            minimum_consecutive_frames: minimum_consecutive_frames.0 as usize,
            frame_rate: frame_rate.0,
            lost_track_buffer: ltb,
            buffer_seconds: buffer_seconds.0,
            cbiou_beta1: cbiou_beta1.0,
            cbiou_beta2: cbiou_beta2.0,
            size_ratio_max: size_ratio_max.0,
            stage1_iou_threshold: stage1_iou_threshold.0,
            stage2_iou_threshold: stage2_iou_threshold.0,
            stage3_iou_threshold: stage3_iou_threshold.0,
            tentative_iou_threshold: tentative_iou_threshold.0,
            occlusion_iou_threshold: occlusion_iou_threshold.0,
            kalman: KalmanConfig {
                use_nsa_kalman: use_nsa_kalman.0,
                nsa_alpha_min: nsa_alpha_min.0,
                nsa_alpha_max: nsa_alpha_max.0,
                coasting_velocity_damping: coasting_velocity_damping.0,
                sigma_p: sigma_p.0,
                sigma_s: sigma_s.0,
                sigma_qp: sigma_qp.0,
                sigma_qs: sigma_qs.0,
                sigma_qv: sigma_qv.0,
                sigma_qvs: sigma_qvs.0,
            },
        };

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
