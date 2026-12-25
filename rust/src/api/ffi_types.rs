use pyo3::prelude::*;
use crate::control::bisection::TrigInfo;
use crate::control::sequence::ProtocolStep;
use crate::stepper::problem::{CprData, SolverConfig};

#[derive(FromPyObject, Clone)]
pub struct CprInput {
    pub color_seeds: Vec<Vec<f64>>,
    pub color_ptrs: Vec<usize>,
    pub color_rows: Vec<usize>,
    pub color_cols: Vec<usize>,
    pub dense_rows: Vec<usize>,
}

impl From<CprInput> for CprData {
    fn from(val: CprInput) -> Self {
        Self {
            color_seeds: val.color_seeds,
            color_ptrs: val.color_ptrs,
            color_rows: val.color_rows,
            color_cols: val.color_cols,
            dense_rows: val.dense_rows,
        }
    }
}

#[derive(FromPyObject, Clone)]
pub struct TriggerInput {
    pub has_trig: bool,
    pub idx: usize,
    pub size: usize,
    pub is_obs: bool,
    pub op: i32,
    pub val: f64,
}

impl From<TriggerInput> for TrigInfo {
    fn from(val: TriggerInput) -> Self {
        Self {
            has_trig: val.has_trig,
            idx: val.idx,
            size: val.size,
            is_obs: val.is_obs,
            op: val.op,
            val: val.val,
        }
    }
}

#[derive(FromPyObject, Clone)]
pub struct ProtocolStepInput {
    pub s_type: i32,
    pub target_val: f64,
    pub t_limit: f64,
    pub trig: TriggerInput,
    pub p_mode: usize,
    pub p_i: usize,
    pub p_v: usize,
}

impl From<ProtocolStepInput> for ProtocolStep {
    fn from(val: ProtocolStepInput) -> Self {
        Self {
            s_type: val.s_type,
            target_val: val.target_val,
            t_limit: val.t_limit,
            trig: val.trig.into(),
            p_mode: val.p_mode,
            p_i: val.p_i,
            p_v: val.p_v,
        }
    }
}

#[derive(FromPyObject, Clone)]
pub struct ModelSpecInput {
    pub y0: Vec<f64>,
    pub ydot0: Vec<f64>,
    pub id: Vec<f64>,
    pub m_list: Vec<f64>,
    pub bandwidth: isize,
    pub spatial_diag: Vec<f64>,
    pub max_steps: Vec<f64>,
    pub n_obs: usize,
}

#[derive(FromPyObject, Clone)]
pub struct SolverOptionsInput {
    pub record_tape: bool,
    pub record_trace: bool,
    pub rel_tol: Option<f64>,
    pub abs_tol: Option<f64>,
    pub max_newton_iters: Option<usize>,
    pub max_workers: usize,
    pub spatial_threads: usize,
    pub show_progress: bool,
    pub v_idx: i32,
    pub is_realtime: bool,
}

impl Default for SolverOptionsInput {
    fn default() -> Self {
        Self {
            record_tape: false,
            record_trace: false,
            rel_tol: None,
            abs_tol: None,
            max_newton_iters: None,
            max_workers: 1,
            spatial_threads: 1,
            show_progress: true,
            v_idx: -1,
            is_realtime: false,
        }
    }
}

impl SolverOptionsInput {
    pub fn to_solver_config(&self) -> SolverConfig {
        let mut config = if self.is_realtime {
            SolverConfig::realtime()
        } else {
            SolverConfig::default()
        };
        config.record_trace = self.record_trace && !self.is_realtime;
        if let Some(rt) = self.rel_tol { config.rel_tol = rt; }
        if let Some(at) = self.abs_tol { config.abs_tol = at; }
        if let Some(mi) = self.max_newton_iters { config.max_newton_iters = mi; }
        config
    }
}

pub fn parse_protocol_inputs(raw_steps: Vec<ProtocolStepInput>) -> Vec<ProtocolStep> {
    raw_steps.into_iter().map(Into::into).collect()
}
