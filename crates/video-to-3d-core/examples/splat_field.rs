//! Assess a Gaussian splat optimization against the accepted registration, then
//! compare the field with the exported mesh scene. Splat problems never exit
//! with an error; they mark the field unavailable in the printed report.
use std::{env, fs};
use video_to_3d_core::splat_field::{assess, compare, SplatFieldReport};

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let read = |p: &str| fs::read_to_string(p).map_err(|e| format!("{p}: {e}"));
    let report = match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["assess", registration, cameras, optimization, ply] => {
            let optimization = serde_json::from_str(&read(optimization)?)
                .map_err(|e| format!("{optimization}: {e}"))?;
            // A missing export is reported, not fatal.
            let bytes = (*ply != "-").then(|| fs::read(ply).ok()).flatten();
            assess(
                &read(registration)?,
                &read(cameras)?,
                optimization,
                bytes.as_deref(),
            )?
        }
        ["compare", report, glb] => {
            let report: SplatFieldReport =
                serde_json::from_str(&read(report)?).map_err(|e| e.to_string())?;
            compare(report, &fs::read(glb).map_err(|e| format!("{glb}: {e}"))?)?
        }
        _ => {
            return Err("usage: splat_field assess REGISTRATION CAMERAS OPTIMIZATION (PLY | -)\n       splat_field compare REPORT FURNISHED_GLB".into())
        }
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    Ok(())
}
