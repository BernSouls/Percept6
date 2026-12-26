//! Edge activation, settling, temporal mixing and threshold channels.
//! Mirrors the activation/channel block of `parameters/_text.py`.

use serde::{Deserialize, Serialize};

/// Edge activation and channel-threshold dynamics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActivationParams {
    /// Numerical floor for divisions.
    pub epsilon: f64,
    /// Time quantum for settling and edge mixing.
    pub q_t: f64,
    /// Upper bound of edge activation.
    pub theta_act_max: f64,
    /// Lower bound of edge activation after decay.
    pub theta_act_floor: f64,
    /// Edge-weight decay (β_edge).
    pub beta_w: f64,
    /// Pruning threshold per edge type.
    pub tau_edge_inactive: u32,
    /// Presence EMA decay (all lenses).
    pub presence_ema_beta: f64,
    /// Maximum settle iterations.
    pub settle_max_iters: u32,
    /// Activation change below which settling stops.
    pub settle_stability_eps: f64,
    /// Per-step temporal mass decay of edge mixtures (half-life ~34 steps).
    pub edge_mix_gamma: f64,
    /// L-infinity bin tolerance for prototype clustering.
    pub edge_mix_merge_tol: f64,
    /// Maximum joint modes per edge mixture.
    pub edge_mix_max_modes: u32,
    /// Bootstrap default for the contact median radius.
    pub contact_r_med_bootstrap: f64,
    /// Initial base threshold of a channel.
    pub theta_channel_base_init: f64,
    /// Hysteresis band of channel thresholds.
    pub delta_channel_hyst: f64,
    /// Gain of threshold adaptation per channel.
    pub kappa_channel_theta: f64,
    /// Target activity for threshold adaptation.
    pub rho_channel_target: f64,
    /// Context threshold adaptation rate.
    pub eta_ctx_channel: f64,
    /// Fatigue threshold adaptation rate.
    pub eta_fat_channel: f64,
    /// Fatigue decay of channel activity.
    pub beta_f_channel: f64,
    /// Cue threshold adaptation gain.
    pub kappa_c_channel: f64,
    /// Reference threshold adaptation gain.
    pub kappa_r_channel: f64,
    /// Minimum channel threshold.
    pub theta_channel_min: f64,
    /// Maximum channel threshold.
    pub theta_channel_max: f64,
}
