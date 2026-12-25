//! Provider and pipeline fault injection (#85).
//!
//! Every scenario injects one external or long-running failure into a
//! receipt-backed whole-scene build, persists, reopens the project as a fresh
//! process would, recovers, and checks the same five properties:
//!
//! 1. nothing unverifiable is promoted: the faulted operation and its
//!    descendants have neither records nor receipts, and everything recorded
//!    verifies in full;
//! 2. completed operations the fault does not reach are reused, not rerun;
//! 3. the retry after recovery executes exactly the faulted operation and its
//!    descendants;
//! 4. the diagnostics name the operation, its state and the injected cause;
//! 5. the recovered project is byte-for-byte equivalent to a clean run.

use super::*;
use crate::scene_runner::{AttemptOutcome, OperationRequest, OperationState, ResolvedInput};
use serde_json::json;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const CLIP: &[u8] = b"pretend this is a whole-scene webm clip";
/// The provider-backed operation every provider fault targets.
const TARGET: &str = "learned";
const LEARNED_ATTEMPTS: u32 = 3;

struct TempProject {
    root: PathBuf,
}

impl TempProject {
    fn new(name: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "video-to-3d-fault-{name}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("media")).unwrap();
        fs::write(root.join("media/clip.webm"), CLIP).unwrap();
        let (hash, length) = hash_file(&root.join("media/clip.webm")).unwrap();
        // `learned` prefers a GPU provider and falls back to a CPU one;
        // `decompose` is an independent provider branch the faults never reach.
        let document = json!({
            "schema_version": 1,
            "project_id": "fault-injection",
            "quality_mode": "standard",
            "inputs": [
                { "id": "clip", "path": "media/clip.webm", "content_hash": hash.as_str(), "byte_length": length }
            ],
            "provider_policy": {
                "execution": "local_only",
                "providers": [
                    { "id": "depth-gpu", "location": "local", "capabilities": ["learned_reconstruction"] },
                    { "id": "depth-cpu", "location": "local", "capabilities": ["learned_reconstruction"] },
                    { "id": "segmenter", "location": "local", "capabilities": ["scene_decomposition"] }
                ],
                "fallback_order": ["depth-gpu", "depth-cpu", "segmenter"]
            },
            "operations": [
                { "id": "ingest", "kind": "ingest_video", "inputs": [{ "media": "clip" }] },
                { "id": "sparse", "kind": "sparse_reconstruction", "inputs": [{ "operation": "ingest" }] },
                { "id": "learned", "kind": "learned_reconstruction", "inputs": [{ "operation": "sparse" }], "provider": "depth-gpu", "max_attempts": LEARNED_ATTEMPTS },
                { "id": "dense", "kind": "dense_reconstruction", "inputs": [{ "operation": "sparse" }, { "operation": "learned" }] },
                { "id": "mesh", "kind": "surface_mesh", "inputs": [{ "operation": "dense" }] },
                { "id": "decompose", "kind": "scene_decomposition", "inputs": [{ "operation": "ingest" }], "provider": "segmenter" },
                { "id": "assemble", "kind": "scene_assembly", "inputs": [{ "operation": "sparse" }, { "operation": "mesh" }, { "operation": "decompose" }] }
            ],
            "requested_outputs": ["assembled_scene"]
        });
        fs::write(root.join("project.json"), document.to_string()).unwrap();
        Self { root }
    }

    fn open(&self) -> (ProjectStore, SceneProjectManifest) {
        ProjectStore::open(&self.root.join("project.json")).unwrap()
    }

    fn build(&self, executor: &dyn OperationExecutor, cancel: &CancellationToken) -> BuildReport {
        let (store, mut manifest) = self.open();
        store
            .build(
                &mut manifest,
                executor,
                RunOptions { max_concurrency: 2 },
                cancel,
            )
            .unwrap()
    }

    /// Manifest, receipts and recorded artifact bytes: everything a consumer
    /// of the project can observe.
    fn snapshot(&self) -> (String, BTreeMap<String, Vec<u8>>) {
        let (store, manifest) = self.open();
        let mut files = BTreeMap::new();
        for artifact in &manifest.artifacts {
            files.insert(
                artifact.path.as_str().to_owned(),
                fs::read(store.resolve(&artifact.path)).unwrap(),
            );
            let receipt = OperationReceipt::path_for(&artifact.produced_by);
            files.insert(
                receipt.as_str().to_owned(),
                fs::read(store.resolve(&receipt)).unwrap(),
            );
        }
        (manifest.to_canonical_json().unwrap(), files)
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// One injected failure of the `learned` provider operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    ProviderTimeout,
    MalformedResponse,
    QuotaExhausted,
    InterruptedDownload,
    CorruptedModelOutput,
    GpuUnavailable,
    MemoryLimitRejection,
    UserCancellation,
}

const PROVIDER_FAULTS: [Fault; 8] = [
    Fault::ProviderTimeout,
    Fault::MalformedResponse,
    Fault::QuotaExhausted,
    Fault::InterruptedDownload,
    Fault::CorruptedModelOutput,
    Fault::GpuUnavailable,
    Fault::MemoryLimitRejection,
    Fault::UserCancellation,
];

impl Fault {
    /// Words the diagnostic must contain: the run state and the cause.
    fn expected_diagnostic(self) -> [&'static str; 2] {
        match self {
            Self::ProviderTimeout => ["transient failure", "timed out after 600 s"],
            Self::MalformedResponse => ["failed", "malformed response"],
            Self::QuotaExhausted => ["transient failure", "quota exhausted"],
            Self::InterruptedDownload => ["transient failure", "download interrupted"],
            Self::CorruptedModelOutput => ["failed", "output verification failed"],
            Self::GpuUnavailable => ["unsupported", "no usable GPU"],
            Self::MemoryLimitRejection => ["failed", "exceeds the 8 GiB memory limit"],
            Self::UserCancellation => ["canceled", "rerun the build to resume"],
        }
    }
}

/// Writes deterministic outputs (a function of request identity and input
/// hashes, independent of the provider) and injects `fault` into every
/// attempt of `learned`.
struct FaultyExecutor {
    root: PathBuf,
    fault: Option<Fault>,
    cancel: CancellationToken,
    executed: Mutex<Vec<String>>,
}

impl FaultyExecutor {
    fn new(root: &Path, fault: Option<Fault>, cancel: &CancellationToken) -> Self {
        Self {
            root: root.to_path_buf(),
            fault,
            cancel: cancel.clone(),
            executed: Mutex::new(Vec::new()),
        }
    }

    fn clean(root: &Path) -> Self {
        Self::new(root, None, &CancellationToken::new())
    }

    fn executed(&self) -> BTreeSet<String> {
        self.executed.lock().unwrap().iter().cloned().collect()
    }

    fn attempts(&self, operation: &str) -> usize {
        let executed = self.executed.lock().unwrap();
        executed.iter().filter(|id| *id == operation).count()
    }
}

impl OperationExecutor for FaultyExecutor {
    fn execute(&self, request: &OperationRequest, cancel: &CancellationToken) -> AttemptOutcome {
        self.executed
            .lock()
            .unwrap()
            .push(request.operation.id.clone());
        let mut bytes = request.identity.as_str().as_bytes().to_vec();
        for input in &request.inputs {
            let hash = match input {
                ResolvedInput::Media(media) => &media.content_hash,
                ResolvedInput::Artifact(artifact) => &artifact.content_hash,
            };
            bytes.extend_from_slice(hash.as_str().as_bytes());
        }
        let path = ProjectPath::new(format!("artifacts/{}.bin", request.operation.id)).unwrap();
        let file = path.resolve(&self.root);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        let produced = || {
            ProducedArtifact::new(
                path.clone(),
                ContentHash::of_bytes(&bytes),
                Reproducibility::Deterministic,
            )
        };
        let fault = self.fault.filter(|_| request.operation.id == TARGET);
        let Some(fault) = fault else {
            fs::write(&file, &bytes).unwrap();
            return AttemptOutcome::Succeeded(produced());
        };
        let provider = request.provider.as_ref().map_or("none", |p| p.id.as_str());
        match fault {
            Fault::ProviderTimeout => AttemptOutcome::RetryableFailure(format!(
                "provider `{provider}` timed out after 600 s"
            )),
            Fault::MalformedResponse => AttemptOutcome::Failed(format!(
                "provider `{provider}` returned a malformed response: expected a depth grid"
            )),
            Fault::QuotaExhausted => AttemptOutcome::RetryableFailure(format!(
                "provider `{provider}` quota exhausted; resets in 3600 s"
            )),
            Fault::InterruptedDownload => {
                // Half of the model checkpoint and half of the output land on
                // disk before the connection drops.
                fs::write(&file, &bytes[..bytes.len() / 2]).unwrap();
                AttemptOutcome::RetryableFailure(format!(
                    "provider `{provider}` model download interrupted at 50%"
                ))
            }
            Fault::CorruptedModelOutput => {
                // The provider reports the hash of what it meant to write.
                let mut corrupted = bytes.clone();
                corrupted[0] ^= 0xff;
                fs::write(&file, &corrupted).unwrap();
                AttemptOutcome::Succeeded(produced())
            }
            Fault::GpuUnavailable => AttemptOutcome::Unsupported(format!(
                "provider `{provider}` found no usable GPU on this machine"
            )),
            Fault::MemoryLimitRejection => AttemptOutcome::Failed(format!(
                "provider `{provider}` needs 12 GiB, which exceeds the 8 GiB memory limit"
            )),
            Fault::UserCancellation => {
                self.cancel.cancel();
                assert!(cancel.is_canceled());
                AttemptOutcome::Canceled
            }
        }
    }
}

fn names(ids: &[&str]) -> BTreeSet<String> {
    ids.iter().map(|id| (*id).to_owned()).collect()
}

fn recorded(manifest: &SceneProjectManifest) -> BTreeSet<String> {
    manifest
        .artifacts
        .iter()
        .map(|artifact| artifact.produced_by.clone())
        .collect()
}

fn clean_reference() -> (String, BTreeMap<String, Vec<u8>>) {
    let project = TempProject::new("clean");
    let report = project.build(
        &FaultyExecutor::clean(&project.root),
        &CancellationToken::new(),
    );
    assert!(report.run.is_complete());
    project.snapshot()
}

#[test]
fn every_injected_provider_fault_fails_locally_and_recovers_to_the_clean_result() {
    let clean = clean_reference();
    let unaffected = names(&["ingest", "sparse", "decompose"]);
    let affected = names(&["learned", "dense", "mesh", "assemble"]);
    for fault in PROVIDER_FAULTS {
        let project = TempProject::new(&format!("{fault:?}"));
        let cancel = CancellationToken::new();
        let faulty = FaultyExecutor::new(&project.root, Some(fault), &cancel);
        let report = project.build(&faulty, &cancel);
        assert!(!report.run.is_complete(), "{fault:?}");
        for id in &unaffected {
            assert!(report.run.states[id].is_complete(), "{fault:?}: {id}");
        }

        // (1) A fresh process sees only verified work.
        let (store, mut persisted) = project.open();
        assert_eq!(recorded(&persisted), unaffected, "{fault:?}");
        for id in &affected {
            assert!(
                store.read_receipt(id).unwrap().is_none(),
                "{fault:?}: {id} has a receipt"
            );
        }
        let reconcile = store.reconcile(&mut persisted, VerifyMode::Full).unwrap();
        assert!(reconcile.invalidated.is_empty(), "{fault:?}");
        assert_eq!(reconcile.verified.len(), unaffected.len(), "{fault:?}");

        // (4) Actionable diagnostics: the operation, its state and the cause;
        // descendants point at it.
        let diagnostics = report.run.diagnostics();
        let line = diagnostics
            .iter()
            .find(|line| line.starts_with("learned: "))
            .unwrap_or_else(|| panic!("{fault:?}: no learned diagnostic in {diagnostics:?}"));
        for expected in fault.expected_diagnostic() {
            assert!(
                line.contains(expected),
                "{fault:?}: `{line}` lacks `{expected}`"
            );
        }
        if fault != Fault::UserCancellation {
            assert!(
                diagnostics.contains(&"dense: blocked by incomplete upstream learned".to_owned()),
                "{fault:?}: {diagnostics:?}"
            );
        }
        match &report.run.states[TARGET] {
            OperationState::RetryableFailure { .. } => {
                // Transient faults use the whole in-run budget on the same
                // provider but leave nothing charged for the next run.
                assert_eq!(faulty.attempts(TARGET), LEARNED_ATTEMPTS as usize);
                assert!(persisted.attempt_usage.is_empty(), "{fault:?}");
                assert!(diagnostics
                    .iter()
                    .any(|line| line.contains("rerun the build")));
            }
            OperationState::Failed { attempts, .. } => {
                // Permanent faults try each reachable provider once and stay
                // charged.
                assert_eq!(*attempts, 2, "{fault:?}");
                assert_eq!(persisted.attempt_usage.len(), 1, "{fault:?}");
                assert_eq!(persisted.attempt_usage[0].attempts, 2, "{fault:?}");
            }
            OperationState::Unsupported { .. } | OperationState::Canceled { .. } => {
                assert!(persisted.attempt_usage.is_empty(), "{fault:?}");
            }
            other => panic!("{fault:?}: unexpected {other:?}"),
        }

        // (2) + (3) Recovery reuses the unaffected work and resumes at the
        // faulted boundary.
        let recovery = FaultyExecutor::clean(&project.root);
        let resumed = project.build(&recovery, &CancellationToken::new());
        assert!(resumed.run.is_complete(), "{fault:?}: {:?}", resumed.run);
        assert_eq!(recovery.executed(), affected, "{fault:?}");
        for id in &unaffected {
            assert_eq!(resumed.run.states[id], OperationState::Reused, "{fault:?}");
        }
        assert!(
            resumed.reconcile.invalidated.is_empty(),
            "{fault:?}: {:?}",
            resumed.reconcile
        );

        // (5) Equivalent to the clean run.
        assert!(project.snapshot() == clean, "{fault:?}: differs from clean");
    }
}

#[test]
fn a_partial_cache_is_rebuilt_from_the_last_verified_boundary() {
    let clean = clean_reference();
    let project = TempProject::new("partial-cache");
    project.build(
        &FaultyExecutor::clean(&project.root),
        &CancellationToken::new(),
    );
    // A crash or full disk left the cached dense output half written and the
    // mesh receipt truncated.
    let dense = project.root.join("artifacts/dense.bin");
    let bytes = fs::read(&dense).unwrap();
    fs::write(&dense, &bytes[..bytes.len() / 2]).unwrap();
    let receipt = project
        .root
        .join(OperationReceipt::path_for("mesh").as_str());
    let bytes = fs::read(&receipt).unwrap();
    fs::write(&receipt, &bytes[..bytes.len() / 2]).unwrap();

    let recovery = FaultyExecutor::clean(&project.root);
    let report = project.build(&recovery, &CancellationToken::new());
    assert!(report.run.is_complete());
    let invalidated: BTreeMap<&str, &Invalidation> = report
        .reconcile
        .invalidated
        .iter()
        .map(|(id, reason)| (id.as_str(), reason))
        .collect();
    assert!(matches!(
        invalidated["dense"],
        Invalidation::CorruptOutput { .. }
    ));
    assert!(matches!(
        invalidated["mesh"],
        Invalidation::UnreadableReceipt(_)
    ));
    let diagnostics = report.reconcile.diagnostics();
    assert!(
        diagnostics.iter().any(|line| line.contains("dense")),
        "{diagnostics:?}"
    );
    assert_eq!(
        recovery.executed(),
        names(&["dense", "mesh"]),
        "only the corrupt work reruns; rebuilt bytes match, so assemble is reused"
    );
    for id in ["ingest", "sparse", "learned", "decompose", "assemble"] {
        assert_eq!(report.run.states[id], OperationState::Reused);
    }
    assert!(project.snapshot() == clean);
}

#[test]
fn an_unavailable_gpu_falls_back_to_the_cpu_provider_with_honest_provenance() {
    struct GpuMissing(FaultyExecutor);
    impl OperationExecutor for GpuMissing {
        fn execute(
            &self,
            request: &OperationRequest,
            cancel: &CancellationToken,
        ) -> AttemptOutcome {
            let gpu = request.provider.as_ref().map(|p| p.id.as_str()) == Some("depth-gpu");
            if gpu {
                return AttemptOutcome::Unsupported("no usable GPU on this machine".into());
            }
            self.0.execute(request, cancel)
        }
    }
    let project = TempProject::new("gpu-fallback");
    let executor = GpuMissing(FaultyExecutor::clean(&project.root));
    let report = project.build(&executor, &CancellationToken::new());
    assert!(report.run.is_complete());
    let (store, manifest) = project.open();
    assert_eq!(
        report.run.states[TARGET],
        OperationState::Succeeded {
            attempts: 2,
            provider: Some("depth-cpu".into())
        },
        "the GPU probe is dispatched, then the CPU provider succeeds"
    );
    let receipt = store.read_receipt(TARGET).unwrap().unwrap();
    assert_eq!(receipt.provider.unwrap().id, "depth-cpu");
    assert!(manifest.attempt_usage.is_empty());
}

#[test]
fn transient_failures_stay_retryable_across_runs() {
    let project = TempProject::new("transient-repeat");
    for _ in 0..3 {
        let cancel = CancellationToken::new();
        let busy = FaultyExecutor::new(&project.root, Some(Fault::QuotaExhausted), &cancel);
        let report = project.build(&busy, &cancel);
        assert!(matches!(
            report.run.states[TARGET],
            OperationState::RetryableFailure {
                attempts: LEARNED_ATTEMPTS,
                ..
            }
        ));
        assert_eq!(busy.attempts(TARGET), LEARNED_ATTEMPTS as usize);
    }
    let recovery = FaultyExecutor::clean(&project.root);
    assert!(project
        .build(&recovery, &CancellationToken::new())
        .run
        .is_complete());
}
