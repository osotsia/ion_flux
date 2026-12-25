use crate::ffi::SafeEvaluator;
use crate::ffi::callbacks::Callbacks;
use crate::stepper::problem::{CprData, Problem};
use crate::stepper::state::{SystemState, StepScratchpad};
use crate::stepper::history::BdfHistory;
use crate::linear::solver::LinearSolver;
use crate::linear::jacobian;
use crate::diagnostics::Diagnostics;

const ALG_RES_TOL: f64 = 1e-8;
const ALG_DAMPING: f64 = 0.8;
const ALG_MAX_ITERS: usize = 50;

/// Evaluates `res` and returns `(max_abs_res, max_row_scaled_res)` across algebraic rows (`id < 0.5`).
fn eval_alg_residual_norms(
    n: usize,
    id: &[f64],
    m: &[f64],
    p: &[f64],
    y: &[f64],
    ydot: &[f64],
    evaluator: &SafeEvaluator,
    res_buf: &mut [f64],
    row_scales: Option<&[f64]>,
) -> (f64, f64) {
    evaluator.evaluate_residual(y, ydot, p, m, res_buf);

    let mut max_res = 0.0_f64;
    let mut max_scaled_res = 0.0_f64;
    for i in 0..n {
        if id[i] < 0.5 {
            let r = res_buf[i].abs();
            if !r.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            max_res = max_res.max(r);

            let scale = row_scales.and_then(|s| s.get(i).copied()).unwrap_or(1.0);
            let sr = r * scale;
            if !sr.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            max_scaled_res = max_scaled_res.max(sr);
        }
    }
    (max_res, max_scaled_res)
}

#[inline]
fn clamp_step(raw: f64, limit: f64) -> f64 {
    if limit > 0.0 && raw.abs() > limit {
        raw.signum() * limit
    } else {
        raw
    }
}

/// Damped-Newton algebraic manifold root solver shared across Native and SUNDIALS handles.
#[allow(clippy::too_many_arguments)]
pub fn solve_damped_newton_roots(
    n: usize,
    id: &[f64],
    p: &[f64],
    m: &[f64],
    cpr: &CprData,
    fns: Callbacks,
    y: &mut [f64],
    ydot: &[f64],
    max_steps: Option<&[f64]>,
    fallback_max_step: f64,
    res_buf: &mut [f64],
    dy_buf: &mut [f64],
    linear_solver: &mut LinearSolver,
    diag: &mut Diagnostics,
) -> (bool, f64, usize) {
    let evaluator = SafeEvaluator::new(fns, n, p.len(), 0);
    let y_backup = y.to_vec();
    let mut prev_max_res = f64::INFINITY;
    let mut converged = false;
    let mut final_max_res = 0.0_f64;
    let mut iters_used = 0_usize;
    let mut active_row_scales: Option<Vec<f64>> = None;

    for iter in 0..ALG_MAX_ITERS {
        let (max_res, max_scaled_res) = eval_alg_residual_norms(
            n, id, m, p, y, ydot, &evaluator, res_buf, active_row_scales.as_deref(),
        );
        final_max_res = max_res;
        iters_used = iter;

        if !max_res.is_finite() {
            break;
        }
        let check_metric = if active_row_scales.is_some() { max_scaled_res } else { max_res };
        if check_metric < ALG_RES_TOL {
            converged = true;
            break;
        }

        let needs_refactor = iter == 0 || max_res >= prev_max_res * 0.7;
        prev_max_res = max_res;
        if needs_refactor {
            jacobian::assemble_raw(n, y, ydot, p, m, cpr, id, fns, linear_solver, 0.0);
        }

        iters_used = iter + 1;
        if linear_solver.is_gmres() {
            for &(r, c, val) in linear_solver.triplets() {
                if r == c && id[r] < 0.5 && val.abs() > 1e-12 {
                    let limit = max_steps.map_or(fallback_max_step, |ms| ms[r]);
                    let step = clamp_step(-res_buf[r] / val, limit);
                    if step.is_finite() {
                        y[r] += step * ALG_DAMPING;
                    }
                }
            }
            continue;
        }

        for i in 0..n {
            dy_buf[i] = if id[i] > 0.5 { 0.0 } else { -res_buf[i] };
        }
        if needs_refactor {
            if linear_solver.factorize_from_triplets(diag).is_err() {
                break;
            }
            if let Some(lu) = linear_solver.as_sparse_lu() {
                active_row_scales = Some(lu.row_scales.clone());
            }
        }
        if linear_solver.solve(dy_buf, diag).is_err() {
            break;
        }

        let mut max_step = 0.0_f64;
        for i in 0..n {
            if id[i] < 0.5 {
                let limit = max_steps.map_or(fallback_max_step, |ms| ms[i]);
                let step = clamp_step(dy_buf[i], limit);
                if !step.is_finite() {
                    max_step = f64::INFINITY;
                    break;
                }
                y[i] += step * ALG_DAMPING;
                max_step = max_step.max(step.abs());
            }
        }
        if !max_step.is_finite() || max_step < 1e-14 {
            break;
        }
    }

    if !y.iter().all(|v| v.is_finite()) {
        y.copy_from_slice(&y_backup);
        converged = false;
    }

    if !converged && y.iter().all(|v| v.is_finite()) {
        let (max_res, max_scaled_res) = eval_alg_residual_norms(
            n, id, m, p, y, ydot, &evaluator, res_buf, active_row_scales.as_deref(),
        );
        if max_res.is_finite() {
            final_max_res = max_res;
            let check_metric = if active_row_scales.is_some() { max_scaled_res } else { max_res };
            converged = check_metric.is_finite() && check_metric < ALG_RES_TOL;
        } else {
            y.copy_from_slice(&y_backup);
            final_max_res = f64::NAN;
            converged = false;
        }
    }

    (converged, final_max_res, iters_used)
}

/// Solves `F(y_diff, y_alg, ydot_diff=0, p) = 0` for consistent initial algebraic states `y_alg`.
pub fn calc_algebraic_roots(
    prob: &Problem,
    state: &mut SystemState,
    history: &mut BdfHistory,
    scratch: &mut StepScratchpad,
    linear_solver: &mut LinearSolver,
    diag: &mut Diagnostics,
) -> Result<(), String> {
    let (converged, final_max_res, iters_used) = solve_damped_newton_roots(
        prob.n,
        &prob.id,
        &state.p,
        &prob.m,
        &prob.cpr,
        prob.fns,
        &mut state.y,
        &state.ydot,
        Some(&prob.max_steps),
        0.0,
        &mut scratch.res,
        &mut scratch.dy,
        linear_solver,
        diag,
    );

    diag.ic_converged = converged;
    diag.ic_final_max_res = final_max_res;
    diag.ic_iters = iters_used;

    history.restore_state();
    linear_solver.mark_stale();
    diag.accepted_steps = 0;
    Ok(())
}
