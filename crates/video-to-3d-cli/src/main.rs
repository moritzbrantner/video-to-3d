//! `video-to-3d` command line: build, status, inspect, and export a scene
//! project from its manifest.
//!
//! Every command takes the manifest path explicitly; the project root is the
//! manifest's directory, never the working directory. Every invocation prints
//! exactly one JSON document on stdout (results, or `{command, error,
//! exit_code}` on failure); human-readable diagnostics go to stderr.

mod accept;
mod appearance;
mod audio;
mod build;
mod colmap_surface;
mod complete_scene;
mod detect;
mod export;
mod generate_objects;
mod outcome;
mod providers;
mod revise;
mod settings;
mod status;

use outcome::{Exit, Outcome};
use revise::EditSource;
use serde_json::json;
use std::path::PathBuf;
use std::process::ExitCode;
use video_to_3d_core::scene_audio::AudioExport;
use video_to_3d_core::scene_export::SceneMode;

const USAGE: &str = "usage:
  video-to-3d build <project.json> [--jobs <n>]
  video-to-3d accept <project.json> [<project.json>...]
  video-to-3d detect <keyframes.json> [object labels...]
  video-to-3d provider-benchmark <runs.json>
  video-to-3d native-provider <parity.json> <real-video-corpus.json>
  video-to-3d learned-surface <keyframes.json> <predictions.json> <output.glb> [--registration registered.json] [inventory.json]
  video-to-3d object-library <object-directory> <output.glb>
  video-to-3d complete-scene <observed.glb> <object-directory> <completed.glb>
  video-to-3d generate-objects <keyframes.json> <inventory.json> <geometry.json> <output-dir>
  video-to-3d appearance <scene.json> <keyframes.json> <output-scene.json> [adjustments.json]
  video-to-3d audio-request <scene.json> <request.json> [--objects <id,id,...>]
  video-to-3d attach-audio <scene.json> <request.json> <results.json> <project-root> <output-scene.json>
  video-to-3d review <project.json> <corrections.json>
  video-to-3d edit <project.json> <edits.json> | --undo
  video-to-3d status <project.json>
  video-to-3d inspect <project.json>
  video-to-3d export <project.json> --target web|glb [--scene-mode completed|observed] [--audio include|omit]

exit codes: 0 success, 1 internal error, 2 invalid project, 3 unsupported capability,
            4 operation/provider failure, 5 incomplete build, 6 acceptance failure,
            64 usage error";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (output, exit) = match dispatch(&args) {
        Ok((output, exit)) => (output, exit),
        Err((message, exit)) => {
            eprintln!("error: {message}");
            if exit == Exit::Usage {
                eprintln!("{USAGE}");
            }
            // Errors are part of the machine-readable contract too.
            (
                json!({
                    "command": args.first(),
                    "error": message,
                    "exit_code": exit as u8,
                }),
                exit,
            )
        }
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&output).expect("JSON values serialize")
    );
    ExitCode::from(exit as u8)
}

fn dispatch(args: &[String]) -> Outcome {
    let usage = |message: &str| Err((message.to_owned(), Exit::Usage));
    let Some(command) = args.first() else {
        return usage("missing command");
    };
    if command == "accept" {
        return accept::run(&args[1..]);
    }
    let Some(manifest) = args.get(1) else {
        return usage("missing project manifest path");
    };
    let manifest = PathBuf::from(manifest);
    let options = &args[2..];
    match command.as_str() {
        "generate-objects" => match options {
            [inventory, geometry, output] => generate_objects::run(&manifest, inventory.as_ref(), geometry.as_ref(), output.as_ref())
                .map(|result| (result, Exit::Success)).map_err(|reason| (reason, Exit::OperationFailure)),
            _ => usage("generate-objects needs keyframes.json, inventory.json, geometry.json and an output directory")
        },
        "appearance" => match options {
            [keyframes, output, adjustments @ ..] if adjustments.len() <= 1 => appearance::run(
                &manifest,
                keyframes.as_ref(),
                output.as_ref(),
                adjustments.first().map(|path| path.as_ref()),
            )
            .map(|report| (report, Exit::Success))
            .map_err(|e| (e, Exit::OperationFailure)),
            _ => usage("appearance needs scene.json, keyframes.json, an output scene path and optionally adjustments.json"),
        },
        "audio-request" => match options {
            [output] => audio::request(&manifest, output.as_ref(), None),
            [output, flag, objects] if flag == "--objects" => {
                audio::request(&manifest, output.as_ref(), Some(objects))
            }
            _ => return usage("audio-request needs scene.json, an output request path and optionally --objects <id,id,...>"),
        }
        .map(|result| (result, Exit::Success))
        .map_err(|e| (e, Exit::OperationFailure)),
        "attach-audio" => match options {
            [request, results, root, output] => audio::attach(
                &manifest,
                request.as_ref(),
                results.as_ref(),
                root.as_ref(),
                output.as_ref(),
            )
            .map(|result| (result, Exit::Success))
            .map_err(|e| (e, Exit::OperationFailure)),
            _ => usage("attach-audio needs scene.json, request.json, results.json, the project root and an output scene path"),
        },
        "object-library" => match options{
            [destination] => complete_scene::run(None,&manifest,std::path::Path::new(destination))
                .map(|report|(report,Exit::Success)).map_err(|e|(e,Exit::OperationFailure)),
            _=>usage("object-library requires <object-directory> <output.glb>"),
        },
        "complete-scene" => match options {
            [objects, destination] => complete_scene::run(Some(&manifest), std::path::Path::new(objects), std::path::Path::new(destination))
                .map(|report|(report,Exit::Success)).map_err(|e|(e,Exit::OperationFailure)),
            _ => usage("complete-scene requires <observed.glb> <object-directory> <completed.glb>"),
        },
        "learned-surface" => match options {
            [grids, output, rest @ ..] => {
                let (registration, inventory) = match rest {
                    [flag, path, inventory @ ..] if flag == "--registration" && inventory.len() <= 1 => (Some(path.as_ref()), inventory),
                    inventory if inventory.len() <= 1 => (None, inventory),
                    _ => return usage("expected [--registration registered.json] [inventory.json]"),
                };
                colmap_surface::run(&manifest, colmap_surface::Input::Learned(registration), grids.as_ref(), output.as_ref(), inventory.first().map(|path| path.as_ref()))
                    .map(|report| (report, Exit::Success))
                    .map_err(|e| (e, Exit::OperationFailure))
            }
            _ => usage("learned-surface needs keyframes.json, learned grids, a GLB destination and optionally an inventory"),
        },
        "colmap-surface" => match options {
            [registered, grids, output, inventory @ ..] if inventory.len() <= 1 => {
                colmap_surface::run(
                    &manifest,
                    colmap_surface::Input::Stereo(registered.as_ref()),
                    grids.as_ref(),
                    output.as_ref(),
                    inventory.first().map(|path| path.as_ref()),
                )
                .map(|report| (report, Exit::Success))
                .map_err(|e| (e, Exit::OperationFailure))
            }
            _ => usage("colmap-surface needs keyframes.json, registered.json, depth grids, a GLB destination and optionally an inventory"),
        },
        "provider-benchmark" if options.is_empty() => providers::provider_benchmark(&manifest),
        "native-provider" => match options {
            [corpus] => providers::native_provider(&manifest, corpus.as_ref()),
            _ => usage("native-provider needs parity.json and real-video-corpus.json"),
        },
        "detect" => detect::run(&manifest, options),
        "review" => match options {
            [corrections] => revise::review(&manifest, corrections.as_ref()),
            _ => usage("review needs one corrections.json"),
        },
        "edit" => match options {
            [flag] if flag == "--undo" => revise::edit(&manifest, EditSource::Undo),
            [edits] => revise::edit(&manifest, EditSource::Document(edits.as_ref())),
            _ => usage("edit needs one edits.json or --undo"),
        },
        "build" => {
            let jobs = match options {
                [] => 1,
                [flag, value] if flag == "--jobs" => match value.parse::<usize>() {
                    Ok(jobs) if jobs > 0 => jobs,
                    _ => return usage("--jobs expects a positive integer"),
                },
                _ => return usage("build accepts only --jobs <n>"),
            };
            build::run(&manifest, jobs)
        }
        "status" if options.is_empty() => status::status(&manifest),
        "inspect" if options.is_empty() => status::inspect(&manifest),
        "export" => {
            let mut target = None;
            let mut scene_mode = None;
            let mut audio = None;
            for pair in options.chunks(2) {
                let [flag, value] = pair else {
                    return usage("export options require flag/value pairs");
                };
                match flag.as_str() {
                    "--target" if target.is_none() => target = Some(value.as_str()),
                    "--scene-mode" if scene_mode.is_none() => {
                        scene_mode = Some(match value.as_str() {
                            "completed" => SceneMode::Completed,
                            "observed" => SceneMode::Observed,
                            _ => return usage("--scene-mode expects completed or observed"),
                        });
                    }
                    "--audio" if audio.is_none() => {
                        audio = Some(match value.as_str() {
                            "include" => AudioExport::Include,
                            "omit" => AudioExport::Omit,
                            _ => return usage("--audio expects include or omit"),
                        });
                    }
                    _ => return usage("unknown or repeated export option"),
                }
            }
            let audio = audio.unwrap_or_default();
            match target {
                Some("web") if scene_mode.is_none() => export::web(&manifest, audio),
                Some("glb") => {
                    export::glb(&manifest, scene_mode.unwrap_or(SceneMode::Completed), audio)
                }
                _ => usage("export requires --target web or --target glb"),
            }
        }
        "status" | "inspect" => usage(&format!("{command} takes no options")),
        _ => usage(&format!("unknown command `{command}`")),
    }
}
