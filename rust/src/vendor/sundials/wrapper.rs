#![allow(non_camel_case_types)]
#![allow(non_snake_case)]

use pyo3::prelude::*;
use numpy::{PyArray1, PyArray2, ToPyArray};
use std::os::raw::{c_double, c_int, c_void};
use crate::ffi::callbacks::{Callbacks, NativeIcFn};
use crate::stepper::problem::{CprData, Problem, SolverConfig};
use crate::stepper::state::{Checkpoint, TimeStepper};
use crate::control::sequence::{run_sequence, SolverError};
use crate::api::ffi_types::{
    CprInput, ModelSpecInput, ProtocolStepInput, SolverOptionsInput, parse_protocol_inputs,
};
use crate::diagnostics::{Diagnostics, print_progress};
use crate::linear::jacobian::assemble_triplets;
use crate::linear::solver::LinearSolver;
use crate::nonlinear::solve_damped_newton_roots;
use crate::vendor::sundials::sys::*;

pub struct SundialsUserData {
    pub fns: Callbacks,
    pub p: Vec<f64>,
    pub m: Vec<f64>,
    pub cpr: CprData,
    pub triplets: Vec<(usize, usize, f64)>,
    pub is_banded: bool,
    pub sun_bw: isize,
    pub n: usize,
    pub id: Vec<f64>,
}

unsafe extern "C" fn ida_res_callback(_t: c_double, y: N_Vector, yp: N_Vector, res: N_Vector, user_data: *mut c_void) -> c_int {
    let ud = &*(user_data as *const SundialsUserData);
    (ud.fns.res_fn)(N_VGetArrayPointer(y), N_VGetArrayPointer(yp), ud.p.as_ptr(), ud.m.as_ptr(), N_VGetArrayPointer(res));
    0
}

unsafe extern "C" fn ida_jac_callback(_t: c_double, c_j: c_double, y: N_Vector, yp: N_Vector, _r: N_Vector, jac: SUNMatrix, user_data: *mut c_void, _t1: N_Vector, _t2: N_Vector, _t3: N_Vector) -> c_int {
    let ud = &mut *(user_data as *mut SundialsUserData);
    let n = ud.n;

    assemble_triplets(
        n, std::slice::from_raw_parts(N_VGetArrayPointer(y), n),
        std::slice::from_raw_parts(N_VGetArrayPointer(yp), n),
        &ud.p, &ud.m, c_j,
        ud.fns.jvp_fn, ud.fns.vjp_fn,
        &mut ud.triplets,
        &ud.cpr,
        &ud.id
    );

    if ud.is_banded {
        let a_data = SUNBandMatrix_Data(jac);
        let ldim = SUNBandMatrix_LDim(jac) as usize;
        let mu = SUNBandMatrix_UpperBandwidth(jac) as isize;

        for i in 0..(ldim * n) { *a_data.add(i) = 0.0; }

        for &(r, c, val) in &ud.triplets {
            let band_idx = (r as isize - c as isize + mu) as usize + c * ldim;
            *a_data.add(band_idx) = val;
        }
    } else {
        let a_data = SUNDenseMatrix_Data(jac);
        for i in 0..(n*n) { *a_data.add(i) = 0.0; }
        for &(r, c, val) in &ud.triplets { *a_data.add(c * n + r) = val; }
    }
    0
}

#[pyclass(unsendable)]
pub struct SundialsHandle {
    _lib: libloading::Library,
    ida_mem: *mut c_void,
    y_vec: N_Vector,
    yp_vec: N_Vector,
    id_vec: N_Vector,
    sunctx: SUNContext,
    a_mat: SUNMatrix,
    ls: SUNLinearSolver,
    user_data: Box<SundialsUserData>,
    pub n: usize,
    pub t: f64,
    pub n_obs: usize,
    
    pub _y_data: Vec<f64>,
    pub _yp_data: Vec<f64>,
    pub _id_data: Vec<f64>,
}

#[pymethods]
impl SundialsHandle {
    #[new]
    #[pyo3(signature = (lib_path, model_spec, p, cpr, options=None))]
    pub fn new(
        lib_path: String,
        model_spec: ModelSpecInput,
        p: Vec<f64>,
        cpr: CprInput,
        options: Option<SolverOptionsInput>,
    ) -> PyResult<Self> {
        let opts = options.unwrap_or_default();
        let n = model_spec.y0.len();
        Self::from_parts(
            lib_path,
            n,
            model_spec.y0,
            model_spec.ydot0,
            model_spec.id,
            p,
            model_spec.m_list,
            model_spec.n_obs,
            cpr.into(),
            opts.rel_tol,
            opts.abs_tol,
        )
    }
    
    pub fn step(&mut self, dt: f64) -> PyResult<()> {
        let tout = self.t + dt;
        let mut tret: f64 = 0.0;
        let res = unsafe { IDASolve(self.ida_mem, tout, &mut tret, self.y_vec, self.yp_vec, 1) };
        if res < 0 { return Err(pyo3::exceptions::PyRuntimeError::new_err(format!("SUNDIALS IDASolve failed with error code {}", res))); }
        self.t = tret;
        self.sync_from_sundials();
        Ok(())
    }
    
    pub fn get_state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        numpy::ndarray::Array1::from_vec(self._y_data.clone()).to_pyarray(py)
    }

    pub fn get_observables_py<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let mut obs = vec![0.0; self.n_obs];
        self.get_observables(&mut obs)?;
        Ok(numpy::ndarray::Array1::from_vec(obs).to_pyarray(py))
    }
    
    pub fn set_parameter(&mut self, idx: usize, val: f64) {
        if idx < self.user_data.p.len() { self.user_data.p[idx] = val; }
    }
    
    pub fn calc_algebraic_roots(&mut self) -> PyResult<()> {
        let mut res = vec![0.0; self.n];
        let mut dy = vec![0.0; self.n];
        let mut linear_solver = LinearSolver::new(self.n, 0);
        let mut diag = Diagnostics::new(self.n);
        let _ = solve_damped_newton_roots(
            self.n,
            &self._id_data,
            &self.user_data.p,
            &self.user_data.m,
            &self.user_data.cpr,
            self.user_data.fns,
            &mut self._y_data,
            &self._yp_data,
            None,
            0.1,
            &mut res,
            &mut dy,
            &mut linear_solver,
            &mut diag,
        );

        let y_ptr = unsafe { N_VGetArrayPointer(self.y_vec) };
        for i in 0..self.n { unsafe { *y_ptr.add(i) = self._y_data[i]; } }

        let err = unsafe { IDAReInit(self.ida_mem, self.t, self.y_vec, self.yp_vec) };
        if err < 0 { return Err(pyo3::exceptions::PyRuntimeError::new_err(format!("SUNDIALS IDAReInit failed."))); }
        let ic_res = unsafe { IDACalcIC(self.ida_mem, 1, self.t + 1e-6) }; 
        if ic_res < 0 { 
            let ic_res2 = unsafe { IDACalcIC(self.ida_mem, 1, self.t + 1e-8) };
            if ic_res2 < 0 { return Err(pyo3::exceptions::PyRuntimeError::new_err(format!("SUNDIALS IDACalcIC failed."))); }
        }
        
        self.sync_from_sundials();
        Ok(())
    }

    pub fn reach_steady_state(&mut self) -> PyResult<()> { self.step(1000.0) }
}

impl SundialsHandle {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        lib_path: String,
        n: usize,
        mut y0: Vec<f64>,
        mut ydot0: Vec<f64>,
        mut id: Vec<f64>,
        p: Vec<f64>,
        m: Vec<f64>,
        n_obs: usize,
        cpr: CprData,
        rel_tol: Option<f64>,
        abs_tol: Option<f64>,
    ) -> PyResult<Self> {
        let lib = unsafe {
            libloading::Library::new(&lib_path).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?
        };
        let fns = Callbacks::from_lib(&lib).map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        let sunctx = unsafe { get_safe_sundials_context() };

        let y_vec = unsafe { N_VMake_Serial(n as i64, y0.as_mut_ptr(), sunctx) };
        let yp_vec = unsafe { N_VMake_Serial(n as i64, ydot0.as_mut_ptr(), sunctx) };
        let id_vec = unsafe { N_VMake_Serial(n as i64, id.as_mut_ptr(), sunctx) };

        let ida_mem = unsafe { IDACreate(sunctx) };

        let mut triplets = Vec::with_capacity(n * 50);
        assemble_triplets(n, &y0, &ydot0, &p, &m, 1.0, fns.jvp_fn, fns.vjp_fn, &mut triplets, &cpr, &id);

        let mut actual_bw: isize = 0;
        for &(r, c, _) in &triplets {
            let dist: isize = (r as isize - c as isize).abs();
            if dist > actual_bw { actual_bw = dist; }
        }
        let is_banded = actual_bw < (n as isize) / 2;
        let sun_bw = actual_bw;

        let user_data = Box::new(SundialsUserData {
            fns, p, m, cpr, triplets, is_banded, sun_bw, n, id: id.clone()
        });

        unsafe {
            IDAInit(ida_mem, Some(ida_res_callback), 0.0, y_vec, yp_vec);
            IDASStolerances(ida_mem, rel_tol.unwrap_or(1e-6), abs_tol.unwrap_or(1e-8));
            IDASetSuppressAlg(ida_mem, 1);
            IDASetUserData(ida_mem, &*user_data as *const _ as *mut c_void);
            IDASetId(ida_mem, id_vec);
            IDASetMaxNumSteps(ida_mem, 15000);
        }

        let (a_mat, ls) = if is_banded {
            let a = unsafe { SUNBandMatrix(n as i64, sun_bw as i64, sun_bw as i64, sunctx) };
            let l = unsafe { SUNLinSol_Band(y_vec, a, sunctx) };
            (a, l)
        } else {
            let a = unsafe { SUNDenseMatrix(n as i64, n as i64, sunctx) };
            let l = unsafe { SUNLinSol_Dense(y_vec, a, sunctx) };
            (a, l)
        };

        unsafe {
            IDASetLinearSolver(ida_mem, ls, a_mat);
            IDASetJacFn(ida_mem, Some(ida_jac_callback));
        }

        let mut handle = SundialsHandle {
            _lib: lib, ida_mem, y_vec, yp_vec, id_vec, sunctx, a_mat, ls, user_data,
            n, t: 0.0, n_obs, _y_data: y0, _yp_data: ydot0, _id_data: id
        };

        handle.calc_algebraic_roots()?;
        Ok(handle)
    }

    pub fn get_observables(&mut self, obs: &mut [f64]) -> PyResult<()> {
        if let Some(f) = self.user_data.fns.obs_fn {
            unsafe { f(self._y_data.as_ptr(), self._yp_data.as_ptr(), self.user_data.p.as_ptr(), self.user_data.m.as_ptr(), obs.as_mut_ptr()); }
        }
        Ok(())
    }

    fn sync_from_sundials(&mut self) {
        let y_ptr = unsafe { N_VGetArrayPointer(self.y_vec) };
        let yp_ptr = unsafe { N_VGetArrayPointer(self.yp_vec) };
        for i in 0..self.n {
            self._y_data[i] = unsafe { *y_ptr.add(i) };
            self._yp_data[i] = unsafe { *yp_ptr.add(i) };
        }
    }
}

impl TimeStepper for SundialsHandle {
    fn t(&self) -> f64 { self.t }
    fn y(&self) -> &[f64] { &self._y_data }
    fn ydot(&self) -> &[f64] { &self._yp_data }
    fn p(&self) -> &[f64] { &self.user_data.p }
    fn p_mut(&mut self) -> &mut [f64] { &mut self.user_data.p }

    fn calc_algebraic_roots(&mut self, _prob: &Problem) -> Result<(), SolverError> {
        SundialsHandle::calc_algebraic_roots(self).map_err(|e| SolverError::Message(e.to_string()))
    }

    fn step(
        &mut self,
        _prob: &Problem,
        dt: f64,
        _history_cache: Option<&mut Vec<(f64, Vec<f64>, Vec<f64>)>>,
    ) -> Result<(), SolverError> {
        SundialsHandle::step(self, dt).map_err(|e| SolverError::Message(e.to_string()))
    }

    fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            t: self.t,
            y: self._y_data.clone(),
            ydot: self._yp_data.clone(),
        }
    }

    fn rollback(&mut self, ckpt: &Checkpoint) {
        self.t = ckpt.t;
        self._y_data.copy_from_slice(&ckpt.y);
        self._yp_data.copy_from_slice(&ckpt.ydot);
        unsafe {
            let y_ptr = N_VGetArrayPointer(self.y_vec);
            let yp_ptr = N_VGetArrayPointer(self.yp_vec);
            for i in 0..self.n {
                *y_ptr.add(i) = self._y_data[i];
                *yp_ptr.add(i) = self._yp_data[i];
            }
            IDAReInit(self.ida_mem, self.t, self.y_vec, self.yp_vec);
        }
    }
}

impl Drop for SundialsHandle {
    fn drop(&mut self) {
        unsafe {
            IDAFree(&mut self.ida_mem); SUNLinSolFree(self.ls); SUNMatDestroy(self.a_mat);
            N_VDestroy(self.y_vec); N_VDestroy(self.yp_vec); N_VDestroy(self.id_vec); SUNContext_Free(&mut self.sunctx);
        }
    }
}

fn evaluate_sundials_ic(lib_path: &str, n: usize, p_list: &[f64], m_list: &[f64], fallback_y0: Vec<f64>, fallback_ydot0: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    if let Ok(lib) = unsafe { libloading::Library::new(lib_path) } {
        if let Ok(ic_sym) = unsafe { lib.get::<NativeIcFn>(b"evaluate_ic\0") } {
            let ic_fn = *ic_sym;
            let mut y0 = vec![0.0; n];
            let mut ydot0 = vec![0.0; n];
            unsafe { ic_fn(p_list.as_ptr(), m_list.as_ptr(), y0.as_mut_ptr(), ydot0.as_mut_ptr()); }
            return (y0, ydot0);
        }
    }
    (fallback_y0, fallback_ydot0)
}

#[pyfunction]
#[pyo3(signature = (lib_path, model_spec, p_list, t_eval, cpr, options=None))]
pub fn solve_ida_sundials<'py>(
    py: Python<'py>,
    lib_path: String,
    model_spec: ModelSpecInput,
    p_list: Vec<f64>,
    t_eval: Vec<f64>,
    cpr: CprInput,
    options: Option<SolverOptionsInput>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let opts = options.unwrap_or_default();
    let n = model_spec.y0.len();
    let n_obs = model_spec.n_obs;
    let show_progress = opts.show_progress;
    let v_idx = opts.v_idx;
    let (y0_init, ydot0_init) = evaluate_sundials_ic(&lib_path, n, &p_list, &model_spec.m_list, model_spec.y0, model_spec.ydot0);
    let mut handle = SundialsHandle::from_parts(
        lib_path, n, y0_init, ydot0_init, model_spec.id, p_list, model_spec.m_list, n_obs,
        cpr.into(), opts.rel_tol, opts.abs_tol
    )?;
    
    let mut out_traj = vec![0.0; t_eval.len() * handle.n];
    let mut out_obs = vec![0.0; t_eval.len() * n_obs];
    for i in 0..handle.n { out_traj[i] = handle._y_data[i]; }
    
    let mut step_obs = vec![0.0; n_obs];
    handle.get_observables(&mut step_obs)?;
    for i in 0..n_obs { out_obs[i] = step_obs[i]; }
    
    let total_steps = t_eval.len().saturating_sub(1);
    
    for step in 1..t_eval.len() {
        let dt = t_eval[step] - t_eval[step - 1];
        handle.step(dt)?;
        for i in 0..handle.n { out_traj[step * handle.n + i] = handle._y_data[i]; }
        
        handle.get_observables(&mut step_obs)?;
        for i in 0..n_obs { out_obs[step * n_obs + i] = step_obs[i]; }
        
        if show_progress && total_steps > 0 {
            print_progress(
                "Sund",
                t_eval[step],
                step as f64 / total_steps as f64,
                v_idx,
                &handle._y_data,
                step == total_steps,
                None,
            );
        }
    }
    
    let res_y = numpy::ndarray::Array2::from_shape_vec((t_eval.len(), handle.n), out_traj).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?.to_pyarray(py);
    let res_obs = numpy::ndarray::Array2::from_shape_vec((t_eval.len(), n_obs), out_obs).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?.to_pyarray(py);
    let empty_t = numpy::ndarray::Array1::<f64>::zeros(0).to_pyarray(py);
    let empty_y = numpy::ndarray::Array2::<f64>::zeros((0, handle.n)).to_pyarray(py);
    Ok((res_y, res_obs, empty_t, empty_y.clone(), empty_y))
}

#[pyfunction]
#[pyo3(signature = (lib_path, model_spec, p_list, cpr, protocol_steps, options=None))]
pub fn solve_ida_sequence<'py>(
    py: Python<'py>,
    lib_path: String,
    model_spec: ModelSpecInput,
    p_list: Vec<f64>,
    cpr: CprInput,
    protocol_steps: Vec<ProtocolStepInput>,
    options: Option<SolverOptionsInput>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let opts = options.unwrap_or_default();
    let n = model_spec.y0.len();
    let n_obs = model_spec.n_obs;
    let show_progress = opts.show_progress;
    let v_idx = opts.v_idx;
    let (y0_init, ydot0_init) = evaluate_sundials_ic(&lib_path, n, &p_list, &model_spec.m_list, model_spec.y0, model_spec.ydot0);
    let mut handle = SundialsHandle::from_parts(
        lib_path,
        n,
        y0_init,
        ydot0_init,
        model_spec.id.clone(),
        p_list,
        model_spec.m_list.clone(),
        n_obs,
        cpr.into(),
        opts.rel_tol,
        opts.abs_tol,
    )?;

    let prob = Problem {
        n,
        bw: 0,
        n_obs,
        id: model_spec.id,
        constraints: vec![0.0; n],
        m: model_spec.m_list,
        spatial_diag: vec![0.0; n],
        max_steps: vec![0.0; n],
        cpr: handle.user_data.cpr.clone(),
        config: SolverConfig::default(),
        fns: Callbacks {
            set_threads_fn: None,
            ..handle.user_data.fns
        },
    };

    let steps = parse_protocol_inputs(protocol_steps);
    let mut out_t = Vec::new();
    let mut out_traj = Vec::new();
    let mut out_obs = Vec::new();

    run_sequence(&prob, &mut handle, &steps, &mut out_t, &mut out_traj, &mut out_obs, None, None, show_progress, v_idx)
        .map_err(|e| match e {
            SolverError::Crash(r) => pyo3::exceptions::PyRuntimeError::new_err(r.reason),
            SolverError::Message(m) => pyo3::exceptions::PyRuntimeError::new_err(m),
        })?;

    let len_t = out_t.len();
    let res_t = numpy::ndarray::Array1::from_vec(out_t).to_pyarray(py);
    let res_y = numpy::ndarray::Array2::from_shape_vec((len_t, n), out_traj)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?
        .to_pyarray(py);
    let res_obs = numpy::ndarray::Array2::from_shape_vec((len_t, n_obs), out_obs)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?
        .to_pyarray(py);

    Ok((res_t, res_y, res_obs))
}
