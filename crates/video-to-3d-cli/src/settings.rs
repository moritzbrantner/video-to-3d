//! The environment variables of the command line. Only this module reads them;
//! `docs/configuration.md` lists them. An empty value counts as not set.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use video_to_3d_core::scene_artifacts::{
    CLEAN_PLATE_ENVIRONMENT, DEFAULT_CLEAN_PLATE_SIDECAR, DEFAULT_GENERATION_SIDECAR,
    DEFAULT_SIDECAR, GENERATION_ENVIRONMENT, SIDECAR_ENVIRONMENT,
};

const CAMERA_ENVIRONMENT: &str = "VIDEO_TO_3D_CAMERA_SIDECAR";
/// Where a checkout keeps the camera provider, below its root.
const CHECKOUT_CAMERA_SIDECAR: &str = "tools/colmap-sparse/run.sh";
/// The camera provider looked up on the `PATH` outside a checkout.
const DEFAULT_CAMERA_SIDECAR: &str = "video-to-3d-camera-sidecar";
const CANDIDATE_CACHE_ENVIRONMENT: &str = "VIDEO_TO_3D_OBJECT_CANDIDATE_CACHE";

type Lookup<'a> = &'a dyn Fn(&str) -> Option<OsString>;

pub(crate) fn camera_sidecar() -> PathBuf {
    let executable = std::env::current_exe().ok();
    provider_program(
        CAMERA_ENVIRONMENT,
        default_camera_sidecar(executable.as_deref()),
    )
}

pub(crate) fn semantic_sidecar() -> PathBuf {
    provider_program(SIDECAR_ENVIRONMENT, DEFAULT_SIDECAR.into())
}

pub(crate) fn clean_plate_sidecar() -> PathBuf {
    provider_program(CLEAN_PLATE_ENVIRONMENT, DEFAULT_CLEAN_PLATE_SIDECAR.into())
}

pub(crate) fn object_generation_sidecar() -> PathBuf {
    provider_program(GENERATION_ENVIRONMENT, DEFAULT_GENERATION_SIDECAR.into())
}

/// The directory of an earlier `generate-objects` run whose candidates may be reused.
pub(crate) fn candidate_cache() -> Result<Option<PathBuf>, String> {
    read_candidate_cache(&|name| std::env::var_os(name))
}

/// Providers are optional: an operation whose program cannot run records that
/// and the command goes on. A wrong path is therefore a warning here.
fn provider_program(name: &str, default: PathBuf) -> PathBuf {
    let (program, problem) = read_program(&|name| std::env::var_os(name), name, default);
    if let Some(problem) = problem {
        eprintln!("warning: {problem}; continuing without this provider");
    }
    program
}

fn read_program(lookup: Lookup, name: &str, default: PathBuf) -> (PathBuf, Option<String>) {
    let Some(program) = set(lookup, name) else {
        return (default, None);
    };
    let problem = (!is_program(&program, lookup))
        .then(|| format!("{name} names `{}`, which does not exist", program.display()));
    (program, problem)
}

fn read_candidate_cache(lookup: Lookup) -> Result<Option<PathBuf>, String> {
    let Some(directory) = set(lookup, CANDIDATE_CACHE_ENVIRONMENT) else {
        return Ok(None);
    };
    if !directory.is_dir() {
        return Err(format!(
            "{CANDIDATE_CACHE_ENVIRONMENT} names `{}`, which is not a directory",
            directory.display()
        ));
    }
    Ok(Some(directory))
}

fn set(lookup: Lookup, name: &str) -> Option<PathBuf> {
    lookup(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// The provider of the checkout this executable was built in, else the `PATH`.
fn default_camera_sidecar(executable: Option<&Path>) -> PathBuf {
    executable
        .into_iter()
        .flat_map(|path| path.ancestors().skip(1))
        .map(|directory| directory.join(CHECKOUT_CAMERA_SIDECAR))
        .find(|script| script.is_file())
        .unwrap_or_else(|| DEFAULT_CAMERA_SIDECAR.into())
}

/// Whether starting this program can succeed: a path must be a file, a bare
/// name must be on the `PATH`.
fn is_program(program: &Path, lookup: Lookup) -> bool {
    if program.components().count() > 1 || program.is_absolute() {
        return program.is_file();
    }
    lookup("PATH").is_some_and(|path| {
        std::env::split_paths(&path).any(|directory| directory.join(program).is_file())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup<'a>(values: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<OsString> + 'a {
        |name| {
            values
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.into())
        }
    }

    #[test]
    fn a_program_that_is_not_set_is_the_default() {
        for values in [&[][..], &[(SIDECAR_ENVIRONMENT, "")]] {
            let read = read_program(&lookup(values), SIDECAR_ENVIRONMENT, DEFAULT_SIDECAR.into());
            assert_eq!(read, (DEFAULT_SIDECAR.into(), None));
        }
    }

    #[test]
    fn an_executable_inside_a_checkout_finds_its_camera_provider() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .unwrap();
        assert_eq!(
            default_camera_sidecar(Some(&root.join("target/debug/video-to-3d"))),
            root.join(CHECKOUT_CAMERA_SIDECAR)
        );
        assert_eq!(
            default_camera_sidecar(None),
            Path::new(DEFAULT_CAMERA_SIDECAR)
        );
    }

    #[test]
    fn a_missing_program_is_reported_with_its_variable() {
        let read = |program: &str| {
            let values = [(CAMERA_ENVIRONMENT, program), ("PATH", "/usr/bin:/bin")];
            let lookup = lookup(&values);
            read_program(&lookup, CAMERA_ENVIRONMENT, "unused".into())
        };
        let existing = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
        assert_eq!(read(existing), (existing.into(), None));
        for missing in ["/missing/camera", "missing/camera", "not-on-the-path"] {
            let (program, problem) = read(missing);
            assert_eq!(program, Path::new(missing));
            assert_eq!(
                problem.unwrap(),
                format!("VIDEO_TO_3D_CAMERA_SIDECAR names `{missing}`, which does not exist")
            );
        }
    }

    #[test]
    fn the_candidate_cache_must_be_a_directory() {
        assert_eq!(read_candidate_cache(&lookup(&[])), Ok(None));
        let directory = env!("CARGO_MANIFEST_DIR");
        assert_eq!(
            read_candidate_cache(&lookup(&[(CANDIDATE_CACHE_ENVIRONMENT, directory)])),
            Ok(Some(directory.into()))
        );
        let error = read_candidate_cache(&lookup(&[(CANDIDATE_CACHE_ENVIRONMENT, "/missing")]))
            .unwrap_err();
        assert!(error.contains(CANDIDATE_CACHE_ENVIRONMENT), "{error}");
    }
}
