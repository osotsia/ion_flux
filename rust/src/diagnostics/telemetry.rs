use std::io::Write;
use crate::diagnostics::crash_report::{Offender, CrashReport};

pub fn print_progress(
    tag: &str,
    t: f64,
    pct: f64,
    v_idx: i32,
    y: &[f64],
    is_final: bool,
    completed: Option<(usize, usize)>,
) {
    let v_str = if v_idx >= 0 && (v_idx as usize) < y.len() {
        format!(" | V: {:.3}V", y[v_idx as usize])
    } else {
        String::new()
    };
    let batch_str = if let Some((c, tot)) = completed {
        format!(" | {}/{} models", c, tot)
    } else {
        String::new()
    };

    if is_final {
        print!("\r▶ {:<4} [██████████████████████████████] 100.0% | t: {:.1}s{}{}   \n", tag, t, v_str, batch_str);
    } else if pct.is_nan() || pct.is_infinite() {
        print!("\r▶ {:<4} ⏳ t: {:.1}s{}{}   ", tag, t, v_str, batch_str);
    } else {
        let p = pct.clamp(0.0, 1.0);
        let filled = (p * 30.0) as usize;
        let bar: String = std::iter::repeat('█').take(filled).chain(std::iter::repeat('-').take(30 - filled)).collect();
        print!("\r▶ {:<4} [{}] {:.1}% | t: {:.1}s{}{}   ", tag, bar, p * 100.0, t, v_str, batch_str);
    }
    let _ = std::io::stdout().flush();
}

pub fn get_peak_rss_bytes() -> u64 {
    unsafe {
        let mut usage = std::mem::zeroed::<libc::rusage>();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
            #[cfg(target_os = "macos")]
            {
                usage.ru_maxrss as u64
            }
            #[cfg(not(target_os = "macos"))]
            {
                (usage.ru_maxrss as u64) * 1024
            }
        } else {
            0
        }
    }
}

#[derive(Clone, Debug)]
pub struct SequenceTransition {
    pub step_idx: usize,
    pub termination_reason: String,
    pub trigger_t: f64,
    pub bisection_width: f64,
    pub trigger_residual: f64,
}

pub struct PmuGuard {
    #[cfg(target_os = "linux")]
    fd_cycles: libc::c_int,
    #[cfg(target_os = "linux")]
    fd_instr: libc::c_int,
}

impl PmuGuard {
    pub fn new() -> Self {
        #[cfg(target_os = "linux")]
        {
            let open_counter = |config: u64| -> libc::c_int {
                #[repr(C)]
                struct PerfAttr {
                    r#type: u32,
                    size: u32,
                    config: u64,
                    sample_period: u64,
                    sample_type: u64,
                    read_format: u64,
                    flags: u64,
                    wakeup_events: u32,
                    bp_type: u32,
                    config1: u64,
                    config2: u64,
                    branch_sample_type: u64,
                    sample_regs_user: u64,
                    sample_stack_user: u32,
                    clockid: i32,
                    sample_user_regs: u64,
                    aux_watermark: u32,
                    sample_max_stack: u16,
                    reserved_size: u16,
                }
                let mut attr: PerfAttr = unsafe { std::mem::zeroed() };
                attr.size = std::mem::size_of::<PerfAttr>() as u32;
                attr.r#type = 0; // PERF_TYPE_HARDWARE
                attr.config = config;
                attr.flags = 1 | 2; // disabled = 1, exclude_kernel = 1

                unsafe {
                    libc::syscall(
                        libc::SYS_perf_event_open,
                        &attr as *const _,
                        0 as libc::pid_t,
                        -1 as libc::c_int,
                        -1 as libc::c_int,
                        0 as libc::c_ulong,
                    ) as libc::c_int
                }
            };

            let fd_cycles = open_counter(0); // PERF_COUNT_HW_CPU_CYCLES
            let fd_instr = if fd_cycles >= 0 { open_counter(1) } else { -1 }; // PERF_COUNT_HW_INSTRUCTIONS

            if fd_cycles >= 0 && fd_instr >= 0 {
                unsafe {
                    libc::ioctl(fd_cycles, 0x2400); // PERF_EVENT_IOC_ENABLE
                    libc::ioctl(fd_instr, 0x2400);
                }
                Self { fd_cycles, fd_instr }
            } else {
                if fd_cycles >= 0 { unsafe { libc::close(fd_cycles); } }
                Self { fd_cycles: -1, fd_instr: -1 }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self {}
        }
    }

    pub fn finish(self) -> (u64, u64) {
        #[cfg(target_os = "linux")]
        {
            if self.fd_cycles >= 0 && self.fd_instr >= 0 {
                let mut cycles: u64 = 0;
                let mut instr: u64 = 0;
                unsafe {
                    libc::ioctl(self.fd_cycles, 0x2401); // PERF_EVENT_IOC_DISABLE
                    libc::ioctl(self.fd_instr, 0x2401);
                    libc::read(self.fd_cycles, &mut cycles as *mut _ as *mut _, 8);
                    libc::read(self.fd_instr, &mut instr as *mut _ as *mut _, 8);
                    libc::close(self.fd_cycles);
                    libc::close(self.fd_instr);
                }
                return (cycles, instr);
            }
        }
        (0, 0)
    }
}

#[derive(Clone)]
pub struct Diagnostics {
    pub total_steps: usize,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    pub newton_iterations: usize,
    pub jacobian_evaluations: usize,
    pub numeric_factorizations: usize,
    pub symbolic_factorizations: usize,
    
    pub jacobian_assembly_time_us: u128,
    pub linear_solve_time_us: u128,
    pub residual_time_us: u128,

    pub peak_rss_bytes: u64,
    pub cpu_cycles: u64,
    pub instructions: u64,
    
    pub trace_t: Vec<f64>,
    pub trace_dt: Vec<f64>,
    pub trace_order: Vec<usize>,
    pub trace_iters: Vec<usize>,
    pub trace_err: Vec<f64>,
    
    pub last_res: Vec<f64>,
    pub last_dy: Vec<f64>,
    pub last_weights: Vec<f64>,
    pub last_rho: f64,

    pub ic_converged: bool,
    pub ic_final_max_res: f64,
    pub ic_iters: usize,
    pub realtime_frozen_steps: usize,
    pub init_jac_max: f64,
    pub init_jac_min: f64,

    pub jac_max: f64,
    pub jac_min: f64,
    pub t0_max_res: f64,
    pub t0_max_res_idx: usize,
    pub recent_newton_norms: std::collections::VecDeque<(usize, f64, f64)>,
    pub sequence_transitions: Vec<SequenceTransition>,
}

impl Diagnostics {
    pub fn new(n: usize) -> Self {
        Self {
            total_steps: 0, accepted_steps: 0, rejected_steps: 0, newton_iterations: 0,
            jacobian_evaluations: 0, numeric_factorizations: 0, symbolic_factorizations: 0,
            jacobian_assembly_time_us: 0, linear_solve_time_us: 0, residual_time_us: 0,
            peak_rss_bytes: 0, cpu_cycles: 0, instructions: 0,
            trace_t: Vec::new(), trace_dt: Vec::new(),
            trace_order: Vec::new(), trace_iters: Vec::new(),
            trace_err: Vec::new(),
            last_res: vec![0.0; n], last_dy: vec![0.0; n], last_weights: vec![0.0; n], last_rho: 0.0,
            ic_converged: true, ic_final_max_res: 0.0, ic_iters: 0,
            realtime_frozen_steps: 0, init_jac_max: 0.0, init_jac_min: 0.0,
            jac_max: 0.0, jac_min: 0.0, t0_max_res: 0.0, t0_max_res_idx: 0,
            recent_newton_norms: std::collections::VecDeque::with_capacity(10),
            sequence_transitions: Vec::new(),
        }
    }

    pub fn record_pmu(&mut self, cycles: u64, instructions: u64) {
        self.cpu_cycles = cycles;
        self.instructions = instructions;
        self.peak_rss_bytes = get_peak_rss_bytes();
    }

    pub fn build_crash_report(&self, y: &[f64], ydot: &[f64], id: &[f64], reason: String) -> CrashReport {
        let mut raw_offenders: Vec<(usize, f64, f64, f64, f64, f64, f64, bool)> = self.last_res.iter().enumerate()
            .map(|(i, &res)| {
                let weight = self.last_weights.get(i).copied().unwrap_or(0.0);
                let dy = self.last_dy.get(i).copied().unwrap_or(0.0);
                let err = dy * weight;
                let is_diff = id.get(i).unwrap_or(&0.0) > &0.5;
                let y_v = y.get(i).copied().unwrap_or(0.0);
                let ydot_v = ydot.get(i).copied().unwrap_or(0.0);
                (i, res, err.abs(), y_v, ydot_v, dy, weight, is_diff)
            }).collect();
        
        raw_offenders.sort_by(|a, b| {
            let a_nan = !a.1.is_finite() || !a.3.is_finite() || !a.4.is_finite();
            let b_nan = !b.1.is_finite() || !b.3.is_finite() || !b.4.is_finite();
            if a_nan && !b_nan { return std::cmp::Ordering::Less; }
            if !a_nan && b_nan { return std::cmp::Ordering::Greater; }
            b.1.abs().partial_cmp(&a.1.abs()).unwrap_or(std::cmp::Ordering::Equal)
        });
        
        let offenders: Vec<Offender> = raw_offenders.into_iter().take(15).map(|(i, res, _err, y_v, ydot_v, dy, weight, is_diff)| {
            Offender {
                index: i, is_diff, y_val: y_v, ydot_val: ydot_v,
                residual: res, proposed_step_dy: dy, solver_weight: weight, weighted_error: _err,
            }
        }).collect();

        let trace = self.recent_newton_norms.iter().map(|&(iter, fnorm, dynorm)| (iter, fnorm, dynorm)).collect();
        let cond_warning = self.jac_max > 0.0 && self.jac_min > 0.0 && (self.jac_max / self.jac_min) > 1e12;

        CrashReport {
            reason,
            accepted_steps: self.accepted_steps,
            t0_max_res: self.t0_max_res,
            t0_max_res_idx: self.t0_max_res_idx,
            jac_max: self.jac_max,
            jac_min: self.jac_min,
            cond_warning,
            trace,
            offenders,
        }
    }
}
