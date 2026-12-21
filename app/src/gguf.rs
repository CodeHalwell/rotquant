//! Offline inspection of one ordinary text GGUF. Read the directory only.
//! The llama.cpp loader remains responsible for model-specific tensor checks.
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::{
    collections::{HashMap, HashSet},
    fs::{File, OpenOptions},
    io::{self, BufRead, BufReader, Read, Take},
    path::Path,
};

const MAX_HEADER: u64 = 128 << 20;
const INVALID: &str = "Invalid or truncated GGUF directory.";
const SINGLE: &str = "Choose a single, complete GGUF model. Split files require merging first.";
const MODEL: &str =
    "Choose the complete text GGUF. Projectors, adapters and sidecars need a separate model.";

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Info {
    pub name: String,
    pub architecture: String,
    pub bytes: u64,
    pub context: Option<u32>,
    pub tensors: u64,
    pub file_type: Option<u32>,
    pub chat_template: bool,
    pub kv_per_token: Option<u64>,
}

impl Info {
    /// One llama.cpp slot using default FP16 K and V. Never infer a zero cache.
    pub fn kv_bytes(&self, context: u32) -> Option<u64> {
        if context == 0 || self.context.is_some_and(|max| context > max) {
            return None;
        }
        let stride = self.kv_per_token.filter(|&n| n > 0)?;
        stride.checked_mul(u64::from(context).next_multiple_of(256))
    }
}

// Decoder architectures in the pinned llama.cpp build. Encoders, draft-only
// models and media projectors need different launch paths.
const DECODERS: &str = "
llama llama4 deci falcon grok gpt2 gptj gptneox mpt baichuan starcoder refact bloom stablelm
qwen qwen2 qwen2moe qwen2vl qwen3 qwen3moe qwen3next qwen3vl qwen3vlmoe qwen35 qwen35moe qwen4exp
phi2 phi3 phimoe plamo plamo2 plamo3 codeshell orion internlm2 minicpm minicpm3 gemma gemma2
gemma3 gemma3n gemma4 starcoder2 mamba mamba2 jamba falcon-h1 xverse command-r cohere2 cohere2moe
dbrx olmo olmo2 olmoe openelm arctic deepseek deepseek2 deepseek32 deepseek4 chatglm glm4 glm4moe
glm-dsa bitnet jais jais2 nemotron nemotron_h nemotron_h_moe exaone exaone4 exaone-moe rwkv6
rwkv6qwen2 rwkv7 arwkv7 granite granitemoe granitehybrid graniteswitch granite_swa chameleon plm
bailingmoe bailingmoe2 bailingmoe3 dots1 dots3note arcee afmoe laguna ernie4_5 ernie4_5-moe
hunyuan-moe hunyuan-dense hunyuan_vl hy_v3 smollm3 gpt-oss lfm2 lfm2moe smallthinker seed_oss
grovemoe apertus minimax-01 minimax-m2 minimax-m3 cogvlm rnd1 pangu-embedded mistral3 mistral4
mimo2 step35 maincoder kimi-linear kimi-k3 talkie mellum nanbeige";

enum Value {
    Text(String),
    U32(u32),
    Other,
}
type Metadata = HashMap<String, Value>;
type Parsed<T> = Result<T, &'static str>;

fn uint(meta: &Metadata, key: &str) -> Parsed<Option<u32>> {
    match meta.get(key) {
        None => Ok(None),
        Some(Value::U32(n)) => Ok(Some(*n)),
        _ => Err(INVALID),
    }
}

fn kv_stride(meta: &Metadata, arch: &str) -> Option<u64> {
    // Exclude architectures with implicit hybrid attention. Per-layer arrays
    // also deliberately fail the scalar reads, even if the first entry looks valid.
    if !matches!(
        arch,
        "llama"
            | "qwen"
            | "qwen2"
            | "qwen2moe"
            | "qwen3"
            | "qwen3moe"
            | "phi2"
            | "phi3"
            | "gemma"
            | "mistral3"
            | "gpt2"
            | "gptj"
            | "gptneox"
            | "olmo"
            | "olmo2"
            | "falcon"
            | "granite"
            | "granitemoe"
            | "starcoder2"
    ) || meta.keys().any(|k| {
        [
            ".sliding_window",
            ".shared_kv",
            ".recurrent",
            ".ssm.",
            ".nextn_",
            ".indexer.",
            ".kv_lora",
            "_mla",
            "_swa",
            ".full_attention_interval",
            ".compress_ratios",
            ".loop.",
            ".num_loops",
            ".cross_attention",
        ]
        .iter()
        .any(|s| k.contains(s))
    }) {
        return None;
    }
    let number = |suffix: &str, default: Option<u32>| {
        uint(meta, &format!("{arch}.{suffix}"))
            .ok()?
            .or(default)
            .filter(|n| *n > 0)
    };
    let layers = number("block_count", None)?;
    let heads = number("attention.head_count", None)?;
    let kv = number("attention.head_count_kv", Some(heads))?;
    if layers > 4096 || heads > 65536 || !heads.is_multiple_of(kv) {
        return None;
    }
    let width = number("embedding_length", None)
        .filter(|n| n.is_multiple_of(heads))
        .map(|n| n / heads);
    let k = number("attention.key_length", width)?;
    let v = number("attention.value_length", width)?;
    u64::from(layers)
        .checked_mul(u64::from(kv))?
        .checked_mul(u64::from(k) + u64::from(v))?
        .checked_mul(2)
}

struct Header(Take<BufReader<File>>);

impl Header {
    fn read<const N: usize>(&mut self) -> Parsed<[u8; N]> {
        let mut bytes = [0; N];
        self.0.read_exact(&mut bytes).map_err(|_| INVALID)?;
        Ok(bytes)
    }
    fn u32(&mut self) -> Parsed<u32> {
        Ok(u32::from_le_bytes(self.read()?))
    }
    fn u64(&mut self) -> Parsed<u64> {
        Ok(u64::from_le_bytes(self.read()?))
    }
    fn text(&mut self, max: u64) -> Parsed<String> {
        let len = self.u64()?;
        if len == 0 || len > max {
            return Err(INVALID);
        }
        let mut value = vec![0; len as usize];
        self.0.read_exact(&mut value).map_err(|_| INVALID)?;
        let value = String::from_utf8(value).map_err(|_| INVALID)?;
        if value.chars().any(char::is_control) || value.trim().is_empty() {
            return Err(INVALID);
        }
        Ok(value)
    }
    fn skip(&mut self, mut n: u64) -> Parsed<()> {
        if n > self.0.limit() {
            return Err(INVALID);
        }
        while n > 0 {
            let size = self
                .0
                .fill_buf()
                .map_err(|_| INVALID)?
                .len()
                .min(n as usize);
            if size == 0 {
                return Err(INVALID);
            }
            self.0.consume(size);
            n -= size as u64;
        }
        Ok(())
    }
    fn skip_values(&mut self, kind: u32, count: u64) -> Parsed<()> {
        let width = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 if count <= 1_048_576 => {
                for _ in 0..count {
                    let n = self.u64()?;
                    self.skip(n)?;
                }
                return Ok(());
            }
            _ => return Err(INVALID),
        };
        self.skip(count.checked_mul(width).ok_or(INVALID)?)
    }

    fn metadata(&mut self, count: u64) -> Parsed<Metadata> {
        let mut meta = HashMap::new();
        for _ in 0..count {
            let key = self.text(255)?;
            if key.starts_with("rotquant.") {
                return Err("Use the published RotQuant package with its original n-gram table.");
            }
            if key.starts_with("adapter.") || key.starts_with("clip.") {
                return Err(MODEL);
            }
            let kind = self.u32()?;
            let val = match (key.as_str(), kind) {
                ("tokenizer.ggml.model", 8) => Value::Text(self.text(64)?),
                ("tokenizer.ggml.tokens", 9) => {
                    let ty = self.u32()?;
                    let n = self.u64()?;
                    if ty != 8 || n == 0 {
                        return Err(INVALID);
                    }
                    self.skip_values(ty, n)?;
                    Value::Other
                }
                ("tokenizer.ggml.model" | "tokenizer.ggml.tokens", _) => return Err(INVALID),
                ("general.architecture" | "general.type" | "general.name", 8) => {
                    Value::Text(self.text(1024)?)
                }
                ("general.architecture" | "general.type" | "general.name", _) => {
                    return Err(INVALID);
                }
                ("split.no" | "split.count", 2) => {
                    Value::U32(u16::from_le_bytes(self.read()?).into())
                }
                ("tokenizer.chat_template", 8) => {
                    let n = self.u64()?;
                    self.skip(n)?;
                    Value::U32(u32::from(n > 0))
                }
                ("tokenizer.chat_template", _) => return Err(INVALID),
                ("split.tensors.count", 5) | (_, 4) => Value::U32(self.u32()?),
                (_, 9) => {
                    let ty = self.u32()?;
                    let n = self.u64()?;
                    self.skip_values(ty, n)?;
                    Value::Other
                }
                _ => {
                    self.skip_values(kind, 1)?;
                    Value::Other
                }
            };
            if meta.insert(key, val).is_some() {
                return Err(INVALID);
            }
        }
        Ok(meta)
    }

    fn tensors(&mut self, count: u64, align: u64, bytes: u64) -> Parsed<()> {
        let mut names = HashSet::new();
        let mut end = 0_u64;
        let mut block = false;
        for _ in 0..count {
            let name = self.text(63)?;
            block |= name.starts_with("blk.0.");
            if !names.insert(name) {
                return Err(INVALID);
            }
            let rank = self.u32()?;
            if !(1..=4).contains(&rank) {
                return Err(INVALID);
            }
            let row = self.u64()?;
            let mut elements = row;
            for _ in 1..rank {
                elements = elements.checked_mul(self.u64()?).ok_or(INVALID)?;
            }
            let (width, size) = block_size(self.u32()?).ok_or("Unsupported GGUF tensor type.")?;
            let start = self.u64()?;
            if elements == 0
                || !row.is_multiple_of(width)
                || start != end.checked_next_multiple_of(align).ok_or(INVALID)?
            {
                return Err(INVALID);
            }
            end = (elements / width)
                .checked_mul(size)
                .and_then(|n| start.checked_add(n))
                .ok_or(INVALID)?;
        }
        if !names.contains("token_embd.weight") || !block {
            return Err(MODEL);
        }
        let offset = (MAX_HEADER - self.0.limit()).next_multiple_of(align);
        let padded = end.checked_next_multiple_of(align).ok_or(INVALID)?;
        if bytes
            .checked_sub(offset)
            .is_none_or(|n| n < end || n > padded)
        {
            return Err(INVALID);
        }
        Ok(())
    }
}

// (elements, bytes) per block from the pinned ggml.h and ggml-common.h.
fn block_size(kind: u32) -> Option<(u64, u64)> {
    Some(match kind {
        0 | 26 => (1, 4),
        1 | 25 | 30 => (1, 2),
        24 => (1, 1),
        27 | 28 => (1, 8),
        2 | 20 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 | 35 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        21 => (256, 110),
        22 => (256, 82),
        23 => (256, 136),
        29 => (256, 56),
        34 => (256, 54),
        39 => (32, 17),
        40 => (64, 36),
        41 => (128, 18),
        42 => (64, 18),
        _ => return None,
    })
}

fn parse(file: File, bytes: u64, fallback: &str) -> Parsed<Info> {
    let mut header = Header(BufReader::new(file).take(MAX_HEADER));
    if header.read::<4>()? != *b"GGUF" || !matches!(header.u32()?, 2 | 3) {
        return Err("Expected a little-endian GGUF v2 or v3 file.");
    }
    let tensors = header.u64()?;
    let fields = header.u64()?;
    if !(1..=65_536).contains(&tensors) || !(1..=8192).contains(&fields) {
        return Err(INVALID);
    }
    let mut meta = header.metadata(fields)?;
    if uint(&meta, "split.count")?.unwrap_or(1) != 1
        || uint(&meta, "split.no")?.unwrap_or(0) != 0
        || uint(&meta, "split.tensors.count")?.is_some_and(|n| u64::from(n) != tensors)
    {
        return Err(SINGLE);
    }
    if let Some(Value::Text(kind)) = meta.get("general.type")
        && kind != "model"
    {
        return Err(MODEL);
    }
    let Some(Value::Text(architecture)) = meta.remove("general.architecture") else {
        return Err("Missing GGUF architecture.");
    };
    if !DECODERS
        .split_ascii_whitespace()
        .any(|name| name == architecture)
    {
        return Err("Unsupported GGUF architecture for the local text server.");
    }
    if !matches!(meta.get("tokenizer.ggml.model"),Some(Value::Text(name)) if name != "none" && name != "no_vocab")
        || !meta.contains_key("tokenizer.ggml.tokens")
    {
        return Err("This GGUF does not contain a text tokenizer.");
    }
    let name = match meta.remove("general.name") {
        Some(Value::Text(name)) => name,
        _ => fallback.to_owned(),
    };
    let context = uint(&meta, &format!("{architecture}.context_length"))?;
    let alignment = uint(&meta, "general.alignment")?.unwrap_or(32);
    if context == Some(0) || !alignment.is_power_of_two() || alignment > 65536 {
        return Err(INVALID);
    }
    header.tensors(tensors, alignment.into(), bytes)?;
    Ok(Info {
        name,
        bytes,
        tensors,
        context,
        kv_per_token: kv_stride(&meta, &architecture),
        architecture,
        file_type: uint(&meta, "general.file_type")?,
        chat_template: matches!(meta.get("tokenizer.chat_template"), Some(Value::U32(1))),
    })
}

/// Run from an import or launch worker, never from a UI render pass.
pub fn inspect(path: &Path) -> Result<Info, String> {
    let error = |e: io::Error| format!("Cannot read the selected GGUF ({e}).");
    let stem = path.file_stem().and_then(|s| s.to_str()).ok_or(INVALID)?;
    if !path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("gguf"))
        || !path.symlink_metadata().map_err(error)?.is_file()
        || stem.chars().any(char::is_control)
    {
        return Err("Choose an original, regular local .gguf file.".into());
    }
    let lower = stem.to_ascii_lowercase();
    if lower.starts_with("mmproj") || lower.starts_with("adapter_model") {
        return Err(MODEL.into());
    }
    if lower.rsplit_once("-of-").is_some_and(|(left, right)| {
        right.parse::<u32>().is_ok()
            && left
                .rsplit('-')
                .next()
                .is_some_and(|s| s.parse::<u32>().is_ok())
    }) {
        return Err(SINGLE.into());
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    let file = options.open(path).map_err(error)?;
    let stat = file.metadata().map_err(error)?;
    if !stat.is_file() {
        return Err(INVALID.into());
    }
    parse(file, stat.len(), stem).map_err(String::from)
}

#[cfg(test)]
pub(crate) fn fixture() -> Vec<u8> {
    tests::model("llama", &[])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        io::Write,
        sync::atomic::{AtomicU32, Ordering},
    };

    fn inspect_data(name: &str, data: &[u8]) -> Result<Info, String> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let file = std::env::temp_dir().join(format!(
            "rq-inspect-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        File::create_new(&file).unwrap().write_all(data).unwrap();
        let result = inspect(&file);
        fs::remove_file(file).unwrap();
        result
    }

    fn parse_model(data: &[u8]) -> Result<Info, String> {
        inspect_data("test.gguf", data)
    }

    fn text(value: &str) -> Vec<u8> {
        [
            (value.len() as u64).to_le_bytes().as_slice(),
            value.as_bytes(),
        ]
        .concat()
    }

    fn field(name: &str, ty: u32, value: &[u8]) -> Vec<u8> {
        [text(name), ty.to_le_bytes().to_vec(), value.to_vec()].concat()
    }

    fn number(name: &str, value: u32) -> Vec<u8> {
        field(name, 4, &value.to_le_bytes())
    }

    pub(super) fn model(arch: &str, extra: &[Vec<u8>]) -> Vec<u8> {
        let mut data = b"GGUF".to_vec();
        data.extend(3_u32.to_le_bytes());
        data.extend(2_u64.to_le_bytes());
        data.extend((10 + extra.len() as u64).to_le_bytes());
        for field in extra {
            data.extend(field);
        }
        data.extend(number(&format!("{arch}.attention.head_count"), 4));
        data.extend(field("general.architecture", 8, &text(arch)));
        data.extend(field("general.name", 8, &text("Tiny Llama")));
        data.extend(field("tokenizer.ggml.model", 8, &text("llama")));
        let tokens = [
            8_u32.to_le_bytes().to_vec(),
            2_u64.to_le_bytes().to_vec(),
            text("hello"),
            text("world"),
        ]
        .concat();
        data.extend(field("tokenizer.ggml.tokens", 9, &tokens));
        data.extend(field(
            "tokenizer.chat_template",
            8,
            &text("{{ placeholder }}"),
        ));
        data.extend(number(&format!("{arch}.context_length"), 4096));
        data.extend(number(&format!("{arch}.block_count"), 1));
        data.extend(number(&format!("{arch}.embedding_length"), 32));
        data.extend(number("general.file_type", 1));
        for (name, offset) in [
            ("token_embd.weight", 0_u64),
            ("blk.0.attn_norm.weight", 128),
        ] {
            data.extend(text(name));
            data.extend(1_u32.to_le_bytes());
            data.extend(32_u64.to_le_bytes());
            data.extend(0_u32.to_le_bytes());
            data.extend(offset.to_le_bytes());
        }
        data.resize(data.len().next_multiple_of(32) + 256, 0);
        data
    }

    #[test]
    fn loads_fp16_kv_plan_independent_of_metadata_order() {
        let mut data = fixture();
        let info = parse_model(&data).unwrap();
        assert_eq!(info.name, "Tiny Llama");
        assert_eq!(info.architecture, "llama");
        assert_eq!(info.bytes, data.len() as u64);
        assert_eq!(info.tensors, 2);
        assert_eq!(info.context, Some(4096));
        assert_eq!(info.file_type, Some(1));
        assert!(info.chat_template);
        assert_eq!(info.kv_bytes(0), None);
        assert_eq!(info.kv_bytes(257), Some(512 * 128));
        assert_eq!(info.kv_bytes(4097), None);
        data[4] = 2;
        assert_eq!(parse_model(&data).unwrap(), info);
        let json = serde_json::to_string(&info).unwrap();
        assert_eq!(serde_json::from_str::<Info>(&json).unwrap(), info);
    }

    #[test]
    fn skips_token_arrays_and_uses_explicit_gqa_widths() {
        let scores = [
            6_u32.to_le_bytes().to_vec(),
            2_u64.to_le_bytes().to_vec(),
            vec![0; 8],
        ]
        .concat();
        let data = model(
            "qwen3",
            &[
                field("tokenizer.ggml.scores", 9, &scores),
                number("qwen3.attention.head_count_kv", 2),
                number("qwen3.attention.key_length", 16),
                number("qwen3.attention.value_length", 12),
            ],
        );
        let info = parse_model(&data).unwrap();
        assert_eq!(info.kv_bytes(1024), Some(1024 * 2 * 2 * (16 + 12)));
    }

    #[test]
    fn unknown_layout_is_inspectable_with_no_synthetic_cache_size() {
        let array = [
            4_u32.to_le_bytes().to_vec(),
            1_u64.to_le_bytes().to_vec(),
            4_u32.to_le_bytes().to_vec(),
        ]
        .concat();
        for data in [
            model("qwen35", &[]),
            model("gemma3", &[]),
            model("llama", &[number("llama.attention.sliding_window", 512)]),
            model("llama", &[number("llama.attention.kv_lora_rank", 32)]),
            model(
                "llama",
                &[field("llama.attention.head_count_kv", 9, &array)],
            ),
            model("llama", &[number("llama.attention.head_count_kv", 3)]),
        ] {
            assert_eq!(parse_model(&data).unwrap().kv_bytes(512), None);
        }
    }

    #[test]
    fn rejects_shards_projectors_rotquant_and_wrong_extensions() {
        for data in [
            model("clip", &[]),
            model("invented", &[]),
            model("llama", &[field("general.type", 8, &text("adapter"))]),
            model("llama", &[field("split.count", 2, &2_u16.to_le_bytes())]),
            model("llama", &[number("split.no", 1)]),
            model("llama", &[number("split.tensors.count", 500)]),
            model(
                "qwen4exp",
                &[field("rotquant.qwen4.format", 8, &text("ngram-v1"))],
            ),
        ] {
            assert!(parse_model(&data).is_err());
        }
        assert!(inspect_data("shard-00001-of-00002.gguf", &fixture()).is_err());
        assert!(inspect_data("demo.txt", &fixture()).is_err());
    }

    #[test]
    fn bounds_untrusted_sizes_and_rejects_invalid_tensor_ranges() {
        let mut data = fixture();
        let mut no_vocab = data.clone();
        let key = b"tokenizer.ggml.tokens";
        let start = no_vocab.windows(key.len()).position(|s| s == key).unwrap();
        no_vocab[start] = b'_';
        assert!(parse_model(&no_vocab).unwrap_err().contains("tokenizer"));
        for end in [0, 4, 22, 27, data.len() - 257, data.len() - 1] {
            assert!(parse_model(&data[..end]).is_err());
        }
        let name = b"blk.0.attn_norm.weight";
        let pos = data.windows(name.len()).position(|n| n == name).unwrap() + name.len();
        // Q4_K uses 144 bytes per 256 weights and aligns the following offset to 32.
        let mut mixed = data.clone();
        let embedding = b"token_embd.weight";
        let row = mixed
            .windows(embedding.len())
            .position(|n| n == embedding)
            .unwrap()
            + embedding.len()
            + 4;
        mixed[row..row + 8].copy_from_slice(&256_u64.to_le_bytes());
        mixed[row + 8] = 12;
        mixed[pos + 16] = 160;
        mixed.extend([0; 32]);
        assert!(parse_model(&mixed).is_ok());
        mixed[row] = 1;
        assert!(parse_model(&mixed).is_err());
        for (i, byte) in [
            (0, 0),
            (4, 1),
            (8, 255),
            (16, 5),
            (pos, 5),
            (pos + 12, 99),
            (pos + 16, 0),
        ] {
            let mut bad = data.clone();
            bad[i] = byte;
            assert!(parse_model(&bad).is_err(), "byte {i}");
        }
        data[pos + 4..pos + 12].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(parse_model(&data).is_err());
        let array = [
            10_u32.to_le_bytes().to_vec(),
            u64::MAX.to_le_bytes().to_vec(),
        ]
        .concat();
        for extra in [
            number("general.alignment", 3),
            number("llama.context_length", 16),
            field("notes", 8, &u64::MAX.to_le_bytes()),
            field("scores", 9, &array),
        ] {
            assert!(parse_model(&model("llama", &[extra])).is_err());
        }
    }
}
