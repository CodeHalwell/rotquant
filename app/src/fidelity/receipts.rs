use serde_json::Value;
use std::{
    fs,
    io::{ErrorKind, Read},
    path::Path,
};

const SOURCE: &str = "5754d54108838c66e904365697f25be902e804ec4d08b5725efd4df336cfe4cc";
const DOCS: usize = 512;
const TARGETS: usize = DOCS * 127;
pub(super) const LIMIT: f64 = 2.;
type Checked<T> = Result<T, &'static str>;
type Entry<T> = Checked<Option<T>>;

pub(super) struct Release {
    pub label: &'static str,
    pub bytes: u64,
    pub manifest: &'static str,
    encoding: &'static str,
    file: &'static str,
    prior: PriorRun,
}

#[derive(Clone, Copy)]
enum PriorRun {
    Blind,
    Metal,
}

impl PriorRun {
    fn file(self) -> &'static str {
        match self {
            Self::Blind => "qwen4_blind_2026_12_14.json",
            Self::Metal => "qwen4_metal_recovery_2026_12_14.json",
        }
    }
}

impl Release {
    pub const ALL: [Self; 2] = [
        Self {
            label: "12 GB",
            bytes: 11_994_454_509,
            manifest: "3118aaf96126ef05f11529389816c7961ca64ab23d9f2355928d82b0e4871c22",
            encoding: "trellis10",
            file: "qwen4_fidelity_12gb_2026_12_15.json",
            prior: PriorRun::Blind,
        },
        Self {
            label: "15 GB",
            bytes: 14_998_010_288,
            manifest: "19818dc99372200949b0aa936dbaa129e73aa0d4c5c71a8d4083fbf2d14f8ccb",
            encoding: "rotquant-qwen4-small-ngram-v1",
            file: "qwen4_fidelity_15gb_2026_12_15.json",
            prior: PriorRun::Metal,
        },
    ];
}

pub(super) struct Evidence {
    pub releases: [Entry<Fresh>; 2],
    pub earlier: [Entry<Earlier>; 2],
    pub development: Entry<Development>,
}

impl Evidence {
    pub fn load(root: &Path) -> Self {
        let base = root.join("research/results");
        Self {
            releases: Release::ALL.map(|r| read(&base.join(r.file), |v| fresh(v, &r))),
            earlier: Release::ALL.map(|r| read(&base.join(r.prior.file()), |v| earlier(v, &r))),
            development: read(
                &base.join("qwen4_distill_12gb_2026_12_15.json"),
                development,
            ),
        }
    }

    pub fn cohorts(&self) -> &'static str {
        match &self.releases {
            [Ok(Some(a)), Ok(Some(b))] if a.records != b.records => {
                "Different document sets. Compare each release with its own teacher and controls."
            }
            [Ok(Some(_)), Ok(Some(_))] => {
                "Both reports reference the same documents. These are not independent tests."
            }
            _ => "Each release is evaluated against the BF16 teacher on 512 fresh documents.",
        }
    }
}

fn read<T>(path: &Path, parse: impl FnOnce(&Value) -> Checked<T>) -> Entry<T> {
    let info = match path.symlink_metadata() {
        Ok(info) => info,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err("Cannot inspect receipt"),
    };
    const MAX: u64 = 1 << 20;
    if !info.is_file() || info.len() > MAX {
        return Err("Expected a regular receipt under 1 MiB");
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|f| f.take(MAX + 1).read_to_end(&mut bytes))
        .map_err(|_| "Cannot read receipt")?;
    if bytes.len() as u64 != info.len() {
        return Err("Receipt changed while reading");
    }
    parse(&serde_json::from_slice(&bytes).map_err(|_| "Invalid JSON")?).map(Some)
}

fn pin(value: &Value) -> Checked<&str> {
    value
        .as_str()
        .filter(|s| {
            s.len() == 64
                && s.bytes()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        })
        .ok_or("Invalid receipt identity")
}

fn number(value: &Value) -> Checked<f64> {
    value
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or("Missing measurement")
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-8
}

fn interval(value: &Value) -> Checked<[f64; 2]> {
    let Some([lo, hi]) = value.as_array().map(Vec::as_slice) else {
        return Err("Missing 95% interval");
    };
    let (lo, hi) = (number(lo)?, number(hi)?);
    if lo > hi {
        return Err("Invalid 95% interval");
    }
    Ok([lo, hi])
}

#[derive(Clone, Copy)]
pub(super) struct Metrics {
    nll: f64,
    pub ppl: f64,
    pub kl: f64,
    pub top1: f64,
}

impl Metrics {
    fn parse(v: &Value, dev: bool) -> Checked<Self> {
        let m = Self {
            nll: number(&v["nll"])?,
            ppl: number(&v["ppl"])?,
            kl: number(&v[if dev { "kl" } else { "teacher_topk_tail_kl" }])?,
            top1: number(&v[if dev { "top1" } else { "top1_agreement" }])?,
        };
        if m.ppl < 1.
            || m.kl < 0.
            || !(0.0..=1.).contains(&m.top1)
            || m.nll < 0.
            || !near(m.nll.exp(), m.ppl)
        {
            return Err("Inconsistent metrics");
        }
        Ok(m)
    }
}

pub(super) struct Score {
    pub metrics: Metrics,
    pub delta: f64,
    pub ci: [f64; 2],
    pub upper: f64,
    pub lower_loss: usize,
}

// Every document in these four runs contributes exactly 127 targets.
// Recompute PPL from paired NLLs, keeping the two samples separate.
fn paired(a: &Value, b: &Value, count: usize) -> Checked<(f64, f64, usize)> {
    let teacher = a
        .as_array()
        .filter(|rows| rows.len() == count)
        .ok_or("Incomplete teacher document scores")?;
    let candidate = b
        .as_array()
        .filter(|rows| rows.len() == count)
        .ok_or("Incomplete release document scores")?;
    let (mut base, mut model, mut lower) = (0., 0., 0);
    for (a, b) in teacher.iter().zip(candidate) {
        let (a, b) = (number(a)?, number(b)?);
        if a < 0. || b < 0. {
            return Err("Invalid document loss");
        }
        base += a;
        model += b;
        lower += usize::from(b < a);
    }
    Ok((
        (base / count as f64).exp(),
        (model / count as f64).exp(),
        lower,
    ))
}

pub(super) struct Earlier {
    pub records: String,
    pub metal: bool,
    pub docs: usize,
    pub teacher: f64,
    pub ppl: f64,
    pub delta: f64,
    pub ci: [f64; 2],
    pub lower_loss: usize,
}

fn earlier(r: &Value, release: &Release) -> Checked<Earlier> {
    let (package, source, candidate, q, a, b, docs) = match release.prior {
        PriorRun::Blind => {
            let split = &r["splits"]["final"];
            let receipts = &split["receipts"];
            let nll = &split["document_mean_nll"];
            let model = &receipts["t4"];
            if model["device"] != "Tesla T4"
                || model["kind"] != "hybrid-teacher"
                || model["source_sha256"] != SOURCE
            {
                return Err("Earlier T4 run unavailable");
            }
            (
                &r["checkpoint"],
                &receipts["original"],
                model,
                &split["comparisons"]["t4_vs_original"],
                &nll["original"],
                &nll["t4"],
                512,
            )
        }
        PriorRun::Metal => {
            let confirm = &r["confirmation"];
            let q = &confirm["quality"];
            let model = &confirm["candidate"];
            pin(&model["libraries"]["ggml-metal"])?;
            if model["gpu_layers"].as_u64().unwrap_or_default() == 0 || model["kind"] != "hybrid" {
                return Err("Earlier Metal run unavailable");
            }
            (
                &r["package"],
                &confirm["original"],
                model,
                q,
                &q["teacher_document_nll"],
                &q["document_nll"],
                256,
            )
        }
    };
    let records = pin(&source["records_sha256"])?;
    if [package, candidate]
        .iter()
        .any(|p| p["manifest_sha256"] != release.manifest || p["artifact_bytes"] != release.bytes)
        || source["source_sha256"] != SOURCE
        || source["device"] != "Tesla T4"
        || source["role"] != "original"
        || candidate["role"] != "candidate"
        || candidate["records_sha256"] != records
        || source["split"] != "final"
        || candidate["split"] != "final"
        || [source, candidate, q]
            .iter()
            .any(|p| p["documents"] != docs || p["targets"] != docs * 127)
    {
        return Err("Earlier checkpoint, teacher or document set does not match");
    }
    let (teacher, ppl, lower_loss) = paired(a, b, docs)?;
    let delta = (ppl / teacher - 1.) * 100.;
    let boot = &q["paired_bootstrap"];
    if !near(teacher, number(&source["ppl"])?)
        || !near(teacher, number(&q["teacher_ppl"])?)
        || !near(ppl, number(&candidate["ppl"])?)
        || !near(ppl, number(&q["ppl"])?)
        || !near(delta, number(&q["ppl_change_percent"])?)
        || boot["unit"] != "document"
        || boot["draws"] != 2000
        || boot["seed"] != 17
        || q.get("documents_improved").is_some_and(|v| v != lower_loss)
    {
        return Err("Earlier PPL and document scores disagree");
    }
    Ok(Earlier {
        records: records.to_owned(),
        metal: matches!(release.prior, PriorRun::Metal),
        docs,
        teacher,
        ppl,
        delta,
        lower_loss,
        ci: interval(&boot["ppl_change_percent_ci95"])?,
    })
}

fn score(v: &Value, teacher: f64) -> Checked<Score> {
    let metrics = Metrics::parse(v, false)?;
    let delta = number(&v["ppl_change_percent"])?;
    let upper = number(&v["one_sided_upper_95_percent"])?;
    let boot = &v["paired_bootstrap"];
    let ci = interval(&boot["ppl_change_percent_ci95"])?;
    let (reference, ppl, lower_loss) =
        paired(&v["teacher_document_nll"], &v["document_nll"], DOCS)?;
    if v["documents"] != DOCS
        || v["targets"] != TARGETS
        || v["teacher_top_k"] != 64
        || !near(number(&v["teacher_ppl"])?, teacher)
        || !near(reference, teacher)
        || !near(ppl, metrics.ppl)
        || !near((metrics.ppl / teacher - 1.) * 100., delta)
        || boot["unit"] != "document"
        || boot["draws"] != 2000
        || boot["seed"] != 17
        || !(ci[0]..=ci[1]).contains(&upper)
        || v["point_below_2_percent"] != (delta < LIMIT)
        || v["upper_95_below_2_percent"] != (ci[1] < LIMIT)
        || v["confirmed_below_2_percent"] != (delta.max(upper) < LIMIT)
    {
        return Err("Inconsistent comparison or confidence gate");
    }
    for (field, expected) in [
        ("teacher_topk_tail_kl_by_document", metrics.kl),
        ("top1_agreement_by_document", metrics.top1),
    ] {
        let rows = v[field].as_array().ok_or("Missing document scores")?;
        let sum = rows.iter().try_fold(0., |s, r| number(r).map(|n| s + n))?;
        if rows.len() != DOCS || !near(sum / DOCS as f64, expected) {
            return Err("Incomplete document scores");
        }
    }
    Ok(Score {
        metrics,
        delta,
        ci,
        upper,
        lower_loss,
    })
}

pub(super) struct Fresh {
    pub records: String,
    pub teacher: f64,
    pub candidate: Score,
    pub controls: [Option<Score>; 2],
    pub kl_ci: [f64; 2],
    pub top1_ci: [f64; 2],
    pub mass: f64,
    pub t4: bool,
}

fn fresh(r: &Value, release: &Release) -> Checked<Fresh> {
    let lock = pin(&r["lock_sha256"])?;
    let source = &r["original"];
    let model = &r["candidate"];
    pin(&source["scores_sha256"])?;
    pin(&source["manifest_sha256"])?;
    pin(&model["ggml_sha256"])?;
    if model["manifest_sha256"] != release.manifest
        || model["artifact_bytes"] != release.bytes
        || model["kind"] != "hybrid-teacher"
        || model["table_encoding"] != release.encoding
        || source["source_sha256"] != SOURCE
        || source["role"] != "BF16 streamed FP32 teacher"
        || source["lock_sha256"] != lock
        || r["holdout"]["run_id"] != lock
        || source["targets"] != TARGETS
        || r["candidate_timing"]["targets"] != TARGETS
    {
        return Err("Receipt does not match the release, teacher or run");
    }
    for key in ["reservation", "holdout"] {
        let claim = &r[key];
        pin(&claim["digest"])?;
        pin(&claim["run_id"])?;
        if claim["fresh"] != true
            || claim["status"] != "fresh"
            || claim["overlap_count"] != 0
            || claim["documents"] != DOCS
            || claim["previous_runs"]
                .as_array()
                .is_none_or(|s| !s.is_empty())
        {
            return Err("Fresh holdout evidence is incomplete");
        }
    }
    let q = &r["quality"];
    let teacher = number(&q["teacher_ppl"])?;
    let mass = number(&q["teacher_top_k_mass"])?;
    let kl_ci = interval(&q["paired_bootstrap"]["teacher_topk_tail_kl_ci95"])?;
    let top1_ci = interval(&q["paired_bootstrap"]["top1_agreement_ci95"])?;
    if teacher < 1.
        || !(0.0..=1.).contains(&mass)
        || kl_ci[0] < 0.
        || top1_ci[0] < 0.
        || top1_ci[1] > 1.
    {
        return Err("Invalid teacher metrics");
    }
    let controls = &r["controls"];
    let control = |key: &str| -> Entry<Score> {
        let item = &controls[key];
        let inputs = &controls["inputs"];
        if item["status"] == "absent" {
            return Ok(None);
        }
        if item["status"] != "scored"
            || inputs["variant"] != "UD-IQ1_S"
            || inputs["repo"] != "unsloth/Qwen4-35B-A3B-GGUF"
            || inputs["revision"] != "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
            || inputs["shards"][0]["sha256"]
                != "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee"
            || (key == "stock"
                && inputs["shards"][1]["sha256"]
                    != "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
            || item["quality"]["teacher_document_nll"] != q["teacher_document_nll"]
            || item["candidate_vs_control"]["document_nll"] != q["document_nll"]
            || item["candidate_vs_control"]["teacher_document_nll"]
                != item["quality"]["document_nll"]
        {
            return Err("Control identity or paired documents differ");
        }
        score(&item["quality"], teacher).map(Some)
    };
    Ok(Fresh {
        records: pin(&r["records_sha256"])?.to_owned(),
        teacher,
        candidate: score(q, teacher)?,
        controls: [control("stock")?, control("uncalibrated")?],
        mass,
        // The evaluator requires the same CUDA device for both forwards.
        t4: source["device"] == "Tesla T4",
        kl_ci,
        top1_ci,
    })
}

pub(super) struct Development {
    pub lower_kl: usize,
    pub lower_ppl: usize,
    pub selected: String,
    pub selection: [Metrics; 2],
    pub check: Option<[Metrics; 2]>,
}

fn improves([parent, trial]: [Metrics; 2]) -> bool {
    trial.nll < parent.nll && trial.kl < parent.kl && trial.top1 >= parent.top1
}

// Frozen by qwen4_distill_fit.Moments.propose before development scoring.
const SHORTLIST: [&str; 13] = [
    "release",
    "teacher100",
    "teacher100-half",
    "teacher50",
    "teacher50-half",
    "teacher25",
    "teacher25-half",
    "bias1",
    "joint1",
    "bias8",
    "joint8",
    "bias64",
    "joint64",
];

fn development(r: &Value) -> Checked<Development> {
    let release = &Release::ALL[0];
    if r["format"] != "qwen4-head-distill-v1"
        || r["role"] != "development only"
        || r["parent_sha256"] != release.manifest
        || r["artifact_bytes"] != release.bytes
        || r["teacher_sha256"] != SOURCE
        || r["excluded_dev_row"] != 4130
        || r["train_targets"] != 8128
        || r["train_sha256"] != "16b9b6d3696a5b3038ea94b5fdd8bc71f99bbb90f8485847388b9bd207064562"
        || r["dev_sha256"] != "0bc812d48468f846d3c97627a30edced80cd2c35758d29a5b48e593d5061b936"
        || r["check_dev_sha256"]
            != "5d1fe4337290480ce2ce42b214b0fd4d0c4e40200b82e31deb5e6d809822d588"
    {
        return Err("Unexpected model or development data");
    }
    pin(&r["selection_sha256"])?;
    let scores = &r["selection"];
    let trials = scores
        .as_object()
        .filter(|m| m.len() == SHORTLIST.len())
        .ok_or("Incomplete shortlist")?;
    let parent = Metrics::parse(&scores["release"], true)?;
    let mut best = None;
    let mut lower_kl = 0;
    let mut lower_ppl = 0;
    for (name, v) in trials {
        if v["documents"] != 31 || !SHORTLIST.contains(&name.as_str()) {
            return Err("Invalid selection entry");
        }
        let m = Metrics::parse(v, true)?;
        lower_kl += usize::from(m.kl < parent.kl);
        lower_ppl += usize::from(m.nll < parent.nll);
        let key = (m.kl, m.nll, -m.top1, name.as_str());
        if improves([parent, m]) && best.is_none_or(|prev| key < prev) {
            best = Some(key);
        }
    }
    let chosen = best.map_or("release", |(_, _, _, name)| name);
    if r["selected"] != chosen {
        return Err("Selection disagrees with development scores");
    }
    let check = if chosen == "release" {
        if r.get("check") != Some(&Value::Null) || r.get("head_sha256").is_some() {
            return Err("Unexpected check without a winner");
        }
        None
    } else {
        pin(&r["head_sha256"])?;
        let pair = &r["check"];
        if pair.as_object().is_none_or(|m| m.len() != 2)
            || pair["release"]["documents"] != 64
            || pair[chosen]["documents"] != 64
        {
            return Err("Incomplete development check");
        }
        Some([
            Metrics::parse(&pair["release"], true)?,
            Metrics::parse(&pair[chosen], true)?,
        ])
    };
    if r["development_pass"] != check.is_some_and(improves) {
        return Err("Check decision disagrees with paired scores");
    }
    Ok(Development {
        lower_kl,
        lower_ppl,
        selected: chosen.into(),
        selection: [parent, Metrics::parse(&scores[chosen], true)?],
        check,
    })
}

impl Development {
    pub fn passed(&self) -> bool {
        self.check.is_some_and(improves)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap()
    }

    fn release() -> Value {
        let bytes = fs::read(root().join("research/results").join(Release::ALL[0].file)).unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[test]
    fn real_receipt_uses_the_one_sided_gate_and_keeps_controls_separate() {
        let evidence = Evidence::load(root());
        let first = evidence.releases[0].as_ref().unwrap().as_ref().unwrap();
        assert!(first.candidate.delta < LIMIT && first.candidate.upper > LIMIT);
        assert_eq!(super::super::gate(&first.candidate).1, super::super::AMBER);
        assert!(first.controls[0].as_ref().unwrap().delta < 0.);
        assert!(first.controls[1].as_ref().unwrap().delta > LIMIT);
        assert!(evidence.releases[1].is_ok());
        let dev = evidence.development.unwrap().unwrap();
        assert_eq!((dev.lower_kl, dev.lower_ppl), (11, 0));
        assert!(dev.check.is_none() && !dev.passed());
    }

    #[test]
    fn history_uses_the_t4_blind_run_and_the_metal_confirmation() {
        let evidence = Evidence::load(root());
        for (i, docs, teacher, ppl, change, lower, now, upper) in [
            (
                0,
                512,
                15.2053195568,
                15.5056622622,
                1.97524757235,
                238,
                234,
                2.35925194159,
            ),
            (
                1,
                256,
                16.3167095527,
                16.2570134806,
                -0.36585851995,
                134,
                220,
                1.9942895118,
            ),
        ] {
            let old = evidence.earlier[i].as_ref().unwrap().as_ref().unwrap();
            let new = evidence.releases[i].as_ref().unwrap().as_ref().unwrap();
            assert_ne!(old.records, new.records);
            assert_eq!(old.metal, i == 1);
            assert!(new.t4);
            assert_eq!(old.docs, docs);
            assert!(near(old.teacher, teacher) && near(old.ppl, ppl) && near(old.delta, change));
            assert_eq!((old.lower_loss, new.candidate.lower_loss), (lower, now));
            assert!(near(new.candidate.upper, upper));
            assert_eq!(new.candidate.upper < LIMIT, i == 1);
            assert_eq!(old.ci[0] < 0. && old.ci[1] > 0., i == 1);
        }
    }

    #[test]
    fn history_refuses_other_packages_and_unpaired_or_invalid_scores() {
        for release in &Release::ALL {
            let path = root().join("research/results").join(release.prior.file());
            let raw = fs::read(path).unwrap();
            let original: Value = serde_json::from_slice(&raw).unwrap();
            let (package, scores, model) = match release.prior {
                PriorRun::Blind => (
                    "/checkpoint",
                    "/splits/final/document_mean_nll/t4",
                    "/splits/final/receipts/t4",
                ),
                PriorRun::Metal => (
                    "/package",
                    "/confirmation/quality/document_nll",
                    "/confirmation/candidate",
                ),
            };
            for (target, replacement) in [
                (format!("{package}/manifest_sha256"), json!("0".repeat(64))),
                (
                    format!("{package}/artifact_bytes"),
                    json!(release.bytes - 1),
                ),
                (format!("{model}/records_sha256"), json!("d".repeat(64))),
                (format!("{model}/ppl"), json!(1.)),
                (format!("{scores}/0"), Value::Null),
                (format!("{scores}/0"), json!(-1.)),
                (format!("{scores}/0"), json!(1e308)),
                (scores.to_owned(), json!([1.0])),
            ] {
                let mut damaged = original.clone();
                *damaged.pointer_mut(&target).unwrap() = replacement;
                assert!(earlier(&damaged, release).is_err(), "{target}");
            }
        }
    }

    #[test]
    fn wrong_release_reused_documents_or_a_forged_pass_are_rejected() {
        let r = release();
        assert!(fresh(&r, &Release::ALL[1]).is_err());
        for path in [
            "/original/lock_sha256",
            "/holdout/fresh",
            "/reservation/overlap_count",
            "/quality/confirmed_below_2_percent",
            "/quality/teacher_topk_tail_kl",
            "/controls/stock/quality/teacher_document_nll/0",
        ] {
            let mut damaged = r.clone();
            *damaged.pointer_mut(path).unwrap() = json!(true);
            if path == "/holdout/fresh" {
                damaged["holdout"]["fresh"] = json!(false);
            }
            assert!(fresh(&damaged, &Release::ALL[0]).is_err(), "{path}");
        }
        let mut no_stock = r;
        no_stock["controls"]["stock"] = json!({"status": "absent"});
        assert!(fresh(&no_stock, &Release::ALL[0]).unwrap().controls[0].is_none());
    }

    #[test]
    fn pending_and_distinct_cohorts_are_not_paired() {
        let mut evidence = Evidence::load(&root().join("nonexistent"));
        assert!(matches!(evidence.releases, [Ok(None), Ok(None)]));
        assert!(matches!(evidence.earlier, [Ok(None), Ok(None)]));
        assert!(matches!(evidence.development, Ok(None)));
        let mut second = release();
        evidence.releases[0] = fresh(&second, &Release::ALL[0]).map(Some);
        let spec = &Release::ALL[1];
        second["candidate"]["manifest_sha256"] = json!(spec.manifest);
        second["candidate"]["artifact_bytes"] = json!(spec.bytes);
        second["candidate"]["table_encoding"] = json!(spec.encoding);
        evidence.releases[1] = fresh(&second, spec).map(Some);
        assert!(evidence.cohorts().contains("same documents"));
        second["records_sha256"] = json!("d".repeat(64));
        evidence.releases[1] = fresh(&second, spec).map(Some);
        assert!(evidence.cohorts().contains("Different"));
    }

    #[test]
    fn development_check_can_veto_selection_and_never_confirms_a_release() {
        let spec = &Release::ALL[0];
        let mut r = json!({
            "format":"qwen4-head-distill-v1","role":"development only",
            "parent_sha256":spec.manifest, "artifact_bytes":spec.bytes, "teacher_sha256":SOURCE,
            "excluded_dev_row":4130, "train_targets":8128,
            "train_sha256":"16b9b6d3696a5b3038ea94b5fdd8bc71f99bbb90f8485847388b9bd207064562",
            "dev_sha256":"0bc812d48468f846d3c97627a30edced80cd2c35758d29a5b48e593d5061b936",
            "check_dev_sha256":"5d1fe4337290480ce2ce42b214b0fd4d0c4e40200b82e31deb5e6d809822d588",
            "selection_sha256":"f".repeat(64), "selected":"release", "check":null, "development_pass":false
        });
        let scores = |n, ppl: f64, kl| json!({"documents":n, "ppl":ppl, "nll":ppl.ln(), "top1":0.65,"kl":kl});
        r["selection"]["release"] = scores(31, 12., 0.4);
        for &name in &SHORTLIST[1..] {
            r["selection"][name] = scores(31, 13., 0.5);
        }
        assert!(development(&r).unwrap().check.is_none());
        r["selected"] = json!("bias1");
        r["selection"]["bias1"] = scores(31, 11., 0.3);
        r["head_sha256"] = json!("a".repeat(64));
        r["check"] = json!({"release": scores(64, 11., 0.45), "bias1":scores(64, 10., 0.5)});
        assert!(!development(&r).unwrap().passed());
        r["development_pass"] = json!(true);
        assert!(development(&r).is_err());
        r["check"]["bias1"] = scores(64, 10., 0.4);
        assert!(development(&r).unwrap().passed());
    }
}
