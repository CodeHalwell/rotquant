//! Requires the project .venv and a cached mcp==2.3.0 for uv.
//! cargo test --manifest-path app/Cargo.toml assignment::e2e -- --ignored --nocapture

use super::*;
use std::{process::Command, thread, time::Instant};

#[test]
#[ignore = "offline integration with the real Python optimiser and MCP SDK"]
fn offline_study() {
    let app = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo = app.parent().unwrap();
    let peer = app.join("tests/assignment_peer.py");
    // Re-enter in a child so the temporary root and offline flags never affect
    // other tests. The fixture creates and removes the whole workspace.
    let Some(uv) = std::env::var_os("RQ_TEST_MCP_UV") else {
        let result = Command::new(repo.join(".venv/bin/python"))
            .arg(peer)
            .arg(std::env::current_exe().unwrap())
            .arg(thread::current().name().unwrap())
            .env("UV_OFFLINE", "1")
            .env("HF_HUB_OFFLINE", "1")
            .env("HF_DATASETS_OFFLINE", "1")
            .env("OMP_NUM_THREADS", "1")
            .status()
            .expect("Run uv sync with the compression dependencies first");
        assert!(result.success());
        return;
    };

    let ctx = Context::default();
    let mut studio = crate::Studio::new(&ctx);
    // The study CLI uses the installed project. Recipe, cache, observations
    // and assignment IPC all live under the isolated ROTQUANT_ROOT.
    studio.engine = Engine::new(repo.to_owned());
    studio.agent.providers = vec![adapter::Adapter {
        name: "Offline peer".into(),
        path: Some(uv.into()),
        args: [
            "run",
            "--no-project",
            "--with",
            "mcp==2.3.0",
            "python",
            peer.to_str().unwrap(),
        ]
        .map(String::from)
        .into(),
        install: String::new(),
    }];
    let run = Run {
        recipe: "recipe.json".into(),
        tiers: vec!["RQ1".into(), "RQ4".into()],
        rounds: 2,
        offline: true,
        ..Default::default()
    };
    studio.agent.start(&run, &studio.planner).unwrap();
    let deadline = Instant::now() + Duration::from_secs(120);
    while studio.agent.client.is_some() || studio.engine.active(Kind::Job) {
        studio.handle(&ctx);
        assert!(!studio.agent.pending());
        assert!(
            studio.error.is_none() && Instant::now() < deadline,
            "{} {:?} {:?}",
            studio.agent.message,
            studio.error,
            studio.activity
        );
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(
        studio.agent.message, "Turn complete",
        "{}",
        studio.agent.transcript
    );
    let report = studio.report.expect("study must return a report");
    assert_eq!(report["status"], "development_only");
    assert_eq!(report["qualified"], false);
    let task = studio.agent.task.as_ref().unwrap();
    assert_eq!(task.run.tiers, ["RQ1"]);
    assert_eq!(run.tiers, ["RQ1", "RQ4"]);
    let trials = report["trials"].as_array().unwrap();
    assert_eq!(trials.len(), 2);
    assert_eq!(trials[0]["widths"], json!({"1": 7}));
    let received: Value = serde_json::from_str(&studio.agent.transcript).unwrap();
    let samples: Vec<_> = trials
        .iter()
        .map(|trial| {
            assert_eq!(trial["tier"], "RQ1");
            assert!(trial["bytes"].as_u64().unwrap() > 0);
            assert!(trial["increase"].as_f64().unwrap().is_finite());
            json!({"number":trial["number"],"tier":"RQ1","widths":trial["widths"],
               "status":trial["status"], "passes_selection":trial["passes_selection"],
               "within_budget":trial["within_budget"],
               "bytes":trial["bytes"],"selection_increase":trial["increase"]})
        })
        .collect();
    assert_eq!(
        received,
        json!({"state":"completed","development":samples,"frontier":report["frontier"]})
    );
    println!("ACP received {received}");
}
