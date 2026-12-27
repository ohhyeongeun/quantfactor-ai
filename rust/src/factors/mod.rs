pub mod analytics;
pub mod library;
pub mod preprocessing;

pub use analytics::{
    compute_factor_analytics, compute_factor_correlation, compute_factor_returns, compute_ic_series,
    FactorStats,
};
pub use library::{
    compute_all_factor_scores, factor_catalog, DuPontRow, FactorEngine, SingleFactorSpec,
};
pub use preprocessing::{mad_clip, normalize_cross_section, sector_neutralize, winsorize};
