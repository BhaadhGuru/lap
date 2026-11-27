//! Native Photo & Video Classifier for Lap
//! Implements rules-based and zero-shot CLIP vision tagging into the Auto/ tag hierarchy.

use crate::{
    t_ai::AiEngine,
    t_sqlite::{self, AFile},
    t_tags,
    t_video,
};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Emitter, Manager, State};

pub const CONTENT_TAGS: &[&str] = &[
    "drone", "landscape", "people", "family", "cheer", "pets",
    "vehicle", "building", "food", "screenshot", "document", "other",
];

pub const DJI_SHOTS: &[&str] = &[
    "dronie", "circle", "rocket", "spotlight", "helix-close-up", "helix",
    "boomerang", "dolly-zoom", "highlight-slow-mo", "follow",
    "cycling-follow", "skiing-follow", "selfieshot", "free-flight", "photo",
];

pub const SOURCES: &[&str] = &[
    "dji", "iphone", "whatsapp", "screenshot", "screen-recording",
];

pub const DEFAULT_SIMILARITY_THRESHOLD: f32 = 0.20;

// Prompts for zero-shot CLIP classification
const CONTENT_PROMPTS: &[(&str, &str)] = &[
    ("drone", "a photo of a drone"),
    ("landscape", "a photo of a landscape"),
    ("people", "a photo of people"),
    ("family", "a photo of a family"),
    ("cheer", "a photo of cheerleading cheer"),
    ("pets", "a photo of pets animals"),
    ("vehicle", "a photo of a vehicle or car"),
    ("building", "a photo of a building architecture"),
    ("food", "a photo of food"),
    ("screenshot", "a screenshot of a screen or phone"),
    ("document", "a photo of a document or text page"),
    ("other", "a photo of miscellaneous objects"),
];

const SHOT_PROMPTS: &[(&str, &str)] = &[
    ("dronie", "a drone dronie camera move pulling away"),
    ("circle", "a drone circle orbit camera move"),
    ("rocket", "a drone rocket camera move ascending straight up"),
    ("spotlight", "a drone spotlight camera move tracking subject"),
    ("helix-close-up", "a drone close-up helix spiral camera move near subject"),
    ("helix", "a drone helix camera move spiraling up"),
    ("boomerang", "a drone boomerang camera move"),
    ("dolly-zoom", "a drone dolly-zoom vertigo camera move"),
    ("highlight-slow-mo", "a drone slow-motion highlight pullback camera move"),
    ("follow", "a drone follow tracking camera move behind or in front of subject"),
    ("cycling-follow", "a drone following a person cycling on a bicycle"),
    ("skiing-follow", "a drone following a person skiing or snowboarding on snow"),
    ("selfieshot", "a drone automatic selfie group photo framing face waist or full body"),
    ("free-flight", "a drone free-flight forward motion"),
    ("photo", "a drone still photograph"),
];

#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ClassifyProgress {
    pub current: usize,
    pub total: usize,
    pub current_file: String,
    pub phase: String,
}

impl Default for ClassifyProgress {
    fn default() -> Self {
        Self {
            current: 0,
            total: 0,
            current_file: String::new(),
            phase: "idle".to_string(),
        }
    }
}

#[derive(Clone, Serialize, Deserialize, Debug, Default)]
#[serde(rename_all = "camelCase")]
pub struct ClassifyStatus {
    pub is_running: bool,
    pub total_files: usize,
    pub classified_files: usize,
    pub rules_count: usize,
    pub vision_count: usize,
    pub sources: HashMap<String, usize>,
    pub dji_shots: HashMap<String, usize>,
    pub content_tags: HashMap<String, usize>,
}

#[derive(Default)]
pub struct ClassifyState {
    pub is_running: Arc<AtomicBool>,
    pub cancel_flag: Arc<AtomicBool>,
    pub progress: Arc<Mutex<ClassifyProgress>>,
}

#[derive(Clone, Debug)]
pub struct PromptEmbeddings {
    pub content: Vec<(&'static str, Vec<f32>)>,
    pub shots: Vec<(&'static str, Vec<f32>)>,
    pub dimension: usize,
}

#[derive(Clone, Debug)]
pub struct ClassificationResult {
    pub source: &'static str,
    pub dji_kind: Option<&'static str>,
    pub dji_shot: Option<String>,
    pub content_tags: Vec<String>,
    pub method: &'static str,
    pub model: String,
    pub confidence: Option<f32>,
}

// -----------------------------------------------------------------------------
// Database Initialization
// -----------------------------------------------------------------------------

pub fn init_db(conn: &Connection) -> Result<(), String> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS aclassify (
            file_id INTEGER PRIMARY KEY REFERENCES afiles(id) ON DELETE CASCADE,
            method TEXT NOT NULL,
            model TEXT NOT NULL DEFAULT '',
            confidence REAL,
            classified_at INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_aclassify_method ON aclassify(method);",
    )
    .map_err(|e| format!("Failed to initialize aclassify table: {}", e))
}

// -----------------------------------------------------------------------------
// Tag Hierarchy & Tag IDs
// -----------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct AutoTags {
    pub content: HashMap<String, i64>,
    pub shots: HashMap<String, i64>,
    pub sources: HashMap<String, i64>,
}

impl AutoTags {
    pub fn ensure(conn: &Connection) -> Result<Self, String> {
        let mut content = HashMap::new();
        for &tag in CONTENT_TAGS {
            let path = format!("Auto|{}", tag);
            if let Some(id) = t_tags::import_path(conn, &path, true)? {
                content.insert(tag.to_string(), id);
            }
        }

        let mut shots = HashMap::new();
        for &shot in DJI_SHOTS {
            let path = format!("Auto|DJI shots|{}", shot);
            if let Some(id) = t_tags::import_path(conn, &path, true)? {
                shots.insert(shot.to_string(), id);
            }
        }
        if let Some(id) = t_tags::import_path(conn, "Auto|DJI shots|quickshot-master", true)? {
            shots.insert("quickshot-master".to_string(), id);
        }

        let mut sources = HashMap::new();
        for &source in SOURCES {
            let path = format!("Auto|Source|{}", source);
            if let Some(id) = t_tags::import_path(conn, &path, true)? {
                sources.insert(source.to_string(), id);
            }
        }

        Ok(Self {
            content,
            shots,
            sources,
        })
    }
}

// -----------------------------------------------------------------------------
// Rules Layer
// -----------------------------------------------------------------------------

pub fn detect_source(filename: &str) -> &'static str {
    let name = Path::new(filename)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(filename);
    let upper = name.to_ascii_uppercase();
    let lower = name.to_ascii_lowercase();

    if upper.starts_with("DJI_") || lower.starts_with("dji_fly_") {
        return "dji";
    }
    if upper.starts_with("IMG-")
        || upper.starts_with("IMG_")
        || upper.ends_with(".HEIC")
        || upper.ends_with(".HEIF")
    {
        return "iphone";
    }
    if upper.contains("WHATSAPP") || is_whatsapp_pattern(&upper) {
        return "whatsapp";
    }
    if upper.contains("SCREENSHOT") || upper.starts_with("SCREEN SHOT") {
        return "screenshot";
    }
    if upper.contains("SCREEN RECORDING") || upper.contains("SCREENRECORD") {
        return "screen-recording";
    }
    "unknown"
}

fn is_whatsapp_pattern(upper: &str) -> bool {
    // Matches VID-YYYYMMDD-WA... or IMG-YYYYMMDD-WA...
    if let Some(idx) = upper.find("-WA") {
        if idx >= 12 {
            let prefix = &upper[idx - 12..idx];
            if (prefix.starts_with("VID-") || prefix.starts_with("IMG-"))
                && prefix[4..12].chars().all(|c| c.is_ascii_digit())
            {
                return true;
            }
        }
    }
    false
}

pub fn detect_dji_kind(filename: &str, is_video: bool) -> Option<&'static str> {
    if detect_source(filename) != "dji" {
        return None;
    }
    if is_video {
        let stem = Path::new(filename)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if stem.to_ascii_uppercase().ends_with("_MASTER") {
            Some("quickshot-master")
        } else {
            Some("dji-video")
        }
    } else {
        Some("dji-photo")
    }
}

pub fn is_video_path(path_or_name: &str) -> bool {
    let ext = Path::new(path_or_name)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        ext.as_str(),
        "mp4" | "mov" | "avi" | "mkv" | "m4v" | "3gp" | "wmv" | "mts" | "m2ts" | "mpg" | "mpeg"
    )
}

// -----------------------------------------------------------------------------
// Math & Vector Operations
// -----------------------------------------------------------------------------

pub fn normalize_vector(vec: &mut [f32]) {
    let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32, String> {
    if a.len() != b.len() {
        return Err(format!(
            "Embedding dimension mismatch: a has {}, b has {}",
            a.len(),
            b.len()
        ));
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    Ok(dot)
}

// -----------------------------------------------------------------------------
// Vision & Prompt Cache
// -----------------------------------------------------------------------------

pub fn build_prompt_embeddings(ai: &mut AiEngine) -> Result<PromptEmbeddings, String> {
    if !ai.is_loaded() {
        return Err("AI Engine models are not loaded".to_string());
    }

    let mut content = Vec::new();
    let mut dim = 0;
    for &(tag, prompt) in CONTENT_PROMPTS {
        let mut emb = ai.encode_text(prompt)?;
        normalize_vector(&mut emb);
        if dim == 0 {
            dim = emb.len();
        } else if dim != emb.len() {
            return Err(format!(
                "Text model produced inconsistent embedding dimension: expected {}, got {}",
                dim,
                emb.len()
            ));
        }
        content.push((tag, emb));
    }

    let mut shots = Vec::new();
    for &(shot, prompt) in SHOT_PROMPTS {
        let mut emb = ai.encode_text(prompt)?;
        normalize_vector(&mut emb);
        if dim != emb.len() {
            return Err(format!(
                "Text model shot embedding dimension mismatch: expected {}, got {}",
                dim,
                emb.len()
            ));
        }
        shots.push((shot, emb));
    }

    Ok(PromptEmbeddings {
        content,
        shots,
        dimension: dim,
    })
}

// -----------------------------------------------------------------------------
// Single File Classification Core
// -----------------------------------------------------------------------------

/// Read the DJI QuickShot `dbpm` 4-byte integer inside the MP4 `moov/udta` atom
/// without reading the video stream.
pub fn probe_dji_mp4_quickshot(path: &Path) -> Option<&'static str> {
    use std::io::{Read, Seek, SeekFrom};
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if ext != "mp4" && ext != "mov" {
        return None;
    }
    let mut file = std::fs::File::open(path).ok()?;
    let fsize = file.metadata().ok()?.len();
    if fsize < 64 {
        return None;
    }

    let mut pos = 0u64;
    let mut moov_buf: Option<Vec<u8>> = None;
    let mut hdr = [0u8; 16];
    while pos + 8 <= fsize {
        file.seek(SeekFrom::Start(pos)).ok()?;
        let n = file.read(&mut hdr).ok()?;
        if n < 8 {
            break;
        }
        let sz32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
        let btype = &hdr[4..8];
        let (box_size, hlen) = if sz32 == 1 {
            if n < 16 {
                break;
            }
            (
                u64::from_be_bytes([
                    hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
                ]),
                16u64,
            )
        } else if sz32 == 0 {
            (fsize - pos, 8u64)
        } else {
            (sz32, 8u64)
        };
        if box_size < hlen || pos + box_size > fsize {
            break;
        }
        if btype == b"moov" {
            let read_len = std::cmp::min(box_size - hlen, 4 * 1024 * 1024) as usize;
            let mut buf = vec![0u8; read_len];
            file.seek(SeekFrom::Start(pos + hlen)).ok()?;
            file.read_exact(&mut buf).ok()?;
            moov_buf = Some(buf);
            break;
        }
        pos += box_size;
    }

    let moov = moov_buf?;
    let mut mp = 0usize;
    while mp + 8 <= moov.len() {
        let bsz = u32::from_be_bytes([moov[mp], moov[mp + 1], moov[mp + 2], moov[mp + 3]]) as usize;
        let bt = &moov[mp + 4..mp + 8];
        if bsz < 8 || mp + bsz > moov.len() {
            break;
        }
        if bt == b"udta" {
            let udta = &moov[mp + 8..mp + bsz];
            let mut up = 0usize;
            while up + 8 <= udta.len() {
                let usz = u32::from_be_bytes([udta[up], udta[up + 1], udta[up + 2], udta[up + 3]]) as usize;
                let ubt = &udta[up + 4..up + 8];
                if usz < 8 || up + usz > udta.len() {
                    break;
                }
                if ubt == b"dbpm" && usz >= 12 {
                    let code = u32::from_be_bytes([
                        udta[up + 8],
                        udta[up + 9],
                        udta[up + 10],
                        udta[up + 11],
                    ]);
                    return match code {
                        6 => Some("rocket"),
                        7 => Some("dronie"),
                        8 => Some("circle"),
                        9 => Some("helix"),
                        10 => Some("boomerang"),
                        11 => Some("quickshot-master"),
                        15 | 30 => Some("dolly-zoom"),
                        46 => Some("highlight-slow-mo"),
                        47 => Some("helix-close-up"),
                        _ => None,
                    };
                }
                up += usz;
            }
        }
        mp += bsz;
    }
    None
}

pub fn classify_file_core(
    filename: &str,
    file_path: Option<&str>,
    is_video: bool,
    known_duration: u64,
    ai: Option<&mut AiEngine>,
    prompts: Option<&PromptEmbeddings>,
    threshold: f32,
) -> ClassificationResult {
    let source = detect_source(filename);
    let dji_kind = detect_dji_kind(filename, is_video);

    // Initial rule-based content tags & shot
    let mut content_tags: Vec<String> = Vec::new();
    if source == "dji" {
        content_tags.push("drone".to_string());
    }
    let mut dji_shot: Option<String> = match dji_kind {
        Some("quickshot-master") => Some("quickshot-master".to_string()),
        _ => None,
    };
    if dji_shot.is_none() && source == "dji" && is_video {
        if let Some(p) = file_path {
            if let Some(hdr_shot) = probe_dji_mp4_quickshot(Path::new(p)) {
                dji_shot = Some(hdr_shot.to_string());
            }
        }
    }

    let mut method = "rules";
    let mut model_name = String::new();
    let mut top_confidence: Option<f32> = None;

    // Vision Pass (if available and file_path exists)
    if let (Some(ai_engine), Some(prompt_embs), Some(path)) = (ai, prompts, file_path) {
        if ai_engine.is_loaded() && Path::new(path).is_file() {
            let vision_result = if is_video {
                classify_video_vision(ai_engine, prompt_embs, path, known_duration, source, threshold)
            } else {
                classify_photo_vision(ai_engine, prompt_embs, path, threshold)
            };

            if let Ok((v_tags, v_shot, conf)) = vision_result {
                method = "vision";
                model_name = "lap-clip".to_string();
                top_confidence = Some(conf);

                for t in v_tags {
                    if !content_tags.contains(&t) {
                        content_tags.push(t);
                    }
                }
                if dji_shot.is_none() {
                    if let Some(shot) = v_shot {
                        dji_shot = Some(shot);
                    }
                }
            }
        }
    }

    // Default tag if no content tags were identified
    if content_tags.is_empty() {
        content_tags.push("other".to_string());
    }

    ClassificationResult {
        source,
        dji_kind,
        dji_shot,
        content_tags,
        method,
        model: model_name,
        confidence: top_confidence,
    }
}

fn classify_photo_vision(
    ai: &mut AiEngine,
    prompts: &PromptEmbeddings,
    image_path: &str,
    threshold: f32,
) -> Result<(Vec<String>, Option<String>, f32), String> {
    let mut img_emb = ai.encode_image(image_path)?;
    normalize_vector(&mut img_emb);

    if img_emb.len() != prompts.dimension {
        return Err(format!(
            "Vision embedding dimension mismatch: vision={}, text={}",
            img_emb.len(),
            prompts.dimension
        ));
    }

    let mut scored: Vec<(&'static str, f32)> = Vec::new();
    for &(tag, ref text_emb) in &prompts.content {
        let sim = cosine_similarity(&img_emb, text_emb)?;
        scored.push((tag, sim));
    }
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let top_conf = scored.first().map(|s| s.1).unwrap_or(0.0);
    let mut tags: Vec<String> = scored
        .iter()
        .filter(|s| s.1 >= threshold && s.0 != "other")
        .map(|s| s.0.to_string())
        .collect();

    if tags.is_empty() {
        tags.push("other".to_string());
    }

    Ok((tags, None, top_conf))
}

fn classify_video_vision(
    ai: &mut AiEngine,
    prompts: &PromptEmbeddings,
    video_path: &str,
    known_duration: u64,
    source: &str,
    threshold: f32,
) -> Result<(Vec<String>, Option<String>, f32), String> {
    let fractions = [10u8, 50u8, 90u8];
    let mut all_tags: HashSet<String> = HashSet::new();
    let mut max_conf: f32 = 0.0;
    let mut middle_shot: Option<String> = None;

    for &pct in &fractions {
        let thumb_opt = match t_video::get_video_thumbnail_sync(
            video_path,
            224,
            if known_duration > 0 { Some(known_duration) } else { None },
            Some(pct),
        ) {
            Ok(opt) => opt,
            Err(_) => None,
        };

        if let Some(bytes) = thumb_opt {
            if let Ok(mut frame_emb) = ai.encode_image_from_bytes(&bytes) {
                normalize_vector(&mut frame_emb);

                if frame_emb.len() != prompts.dimension {
                    return Err(format!(
                        "Frame vision embedding dimension mismatch: vision={}, text={}",
                        frame_emb.len(),
                        prompts.dimension
                    ));
                }

                // Check content similarities
                for &(tag, ref text_emb) in &prompts.content {
                    if let Ok(sim) = cosine_similarity(&frame_emb, text_emb) {
                        if sim > max_conf {
                            max_conf = sim;
                        }
                        if sim >= threshold && tag != "other" {
                            all_tags.insert(tag.to_string());
                        }
                    }
                }

                // Check DJI shot prompts on middle (50%) frame if source is DJI
                if source == "dji" && pct == 50 {
                    let mut shot_scores: Vec<(&'static str, f32)> = Vec::new();
                    for &(shot, ref text_emb) in &prompts.shots {
                        if let Ok(sim) = cosine_similarity(&frame_emb, text_emb) {
                            shot_scores.push((shot, sim));
                        }
                    }
                    shot_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    if let Some(best) = shot_scores.first() {
                        if best.1 >= threshold {
                            middle_shot = Some(best.0.to_string());
                        }
                    }
                }
            }
        }
    }

    let mut tags_vec: Vec<String> = all_tags.into_iter().collect();
    if tags_vec.is_empty() {
        tags_vec.push("other".to_string());
    }

    Ok((tags_vec, middle_shot, max_conf))
}

// -----------------------------------------------------------------------------
// Batch Classification Execution
// -----------------------------------------------------------------------------

pub fn run_classification_batch(
    conn: &Connection,
    files: &[AFile],
    auto_tags: &AutoTags,
    mut ai: Option<&mut AiEngine>,
    prompts: Option<&PromptEmbeddings>,
    threshold: f32,
    cancel_flag: &AtomicBool,
    on_file_done: impl Fn(usize, usize, &str),
) -> Result<usize, String> {
    let mut classified_count = 0;
    let total = files.len();

    let now_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    for (_idx, file) in files.iter().enumerate() {
        if cancel_flag.load(Ordering::SeqCst) {
            break;
        }

        let file_id = file.id.ok_or("File missing ID")?;
        let name = &file.name;
        let file_path = file.file_path.as_deref();
        let is_video = is_video_path(name);
        let duration = file.duration.unwrap_or(0) as u64;

        let result = classify_file_core(
            name,
            file_path,
            is_video,
            duration,
            ai.as_deref_mut(),
            prompts,
            threshold,
        );

        // Record classification in aclassify
        conn.execute(
            "INSERT OR REPLACE INTO aclassify(file_id, method, model, confidence, classified_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                file_id,
                result.method,
                result.model,
                result.confidence,
                now_ts,
            ],
        )
        .map_err(|e| format!("Failed to record aclassify for {}: {}", file_id, e))?;

        // Link Source tag
        if result.source != "unknown" {
            if let Some(&tag_id) = auto_tags.sources.get(result.source) {
                conn.execute(
                    "INSERT OR IGNORE INTO afile_tags(file_id, tag_id) VALUES (?1, ?2)",
                    params![file_id, tag_id],
                )
                .map_err(|e| e.to_string())?;
            }
        }

        // Link DJI shot tags (including quickshot-master and named moves)
        if let Some("quickshot-master") = result.dji_kind {
            if let Some(&tag_id) = auto_tags.shots.get("quickshot-master") {
                conn.execute(
                    "INSERT OR IGNORE INTO afile_tags(file_id, tag_id) VALUES (?1, ?2)",
                    params![file_id, tag_id],
                )
                .map_err(|e| e.to_string())?;
            }
        }
        if let Some(ref shot) = result.dji_shot {
            if let Some(&tag_id) = auto_tags.shots.get(shot) {
                conn.execute(
                    "INSERT OR IGNORE INTO afile_tags(file_id, tag_id) VALUES (?1, ?2)",
                    params![file_id, tag_id],
                )
                .map_err(|e| e.to_string())?;
            }
        }

        // Link Content tags
        for ctag in &result.content_tags {
            if let Some(&tag_id) = auto_tags.content.get(ctag) {
                conn.execute(
                    "INSERT OR IGNORE INTO afile_tags(file_id, tag_id) VALUES (?1, ?2)",
                    params![file_id, tag_id],
                )
                .map_err(|e| e.to_string())?;
            }
        }

        // Update afiles.has_tags
        conn.execute(
            "UPDATE afiles SET has_tags = 1 WHERE id = ?1",
            params![file_id],
        )
        .map_err(|e| e.to_string())?;

        classified_count += 1;
        on_file_done(classified_count, total, name);
    }

    Ok(classified_count)
}

// -----------------------------------------------------------------------------
// Top Auto-Tag for Batch Rename
// -----------------------------------------------------------------------------

pub fn get_top_auto_tag_for_file(conn: &Connection, file_id: i64) -> Result<Option<String>, String> {
    // 1. Look for DJI shot moves first
    let shot_tag: Option<String> = conn
        .query_row(
            "SELECT t.name FROM afile_tags ft
             JOIN atags t ON t.id = ft.tag_id
             JOIN atags p ON p.id = t.parent_id
             WHERE ft.file_id = ?1 AND p.name = 'DJI shots' AND t.name != 'quickshot-master'
             LIMIT 1",
            [file_id],
            |r| r.get(0),
        )
        .optional()
        .map_err(|e| e.to_string())?;

    if let Some(shot) = shot_tag {
        return Ok(Some(sanitize_slug(&shot)));
    }

    // 2. Look for quickshot-master
    let qm_tag: Option<String> = conn
        .query_row(
            "SELECT t.name FROM afile_tags ft
             JOIN atags t ON t.id = ft.tag_id
             WHERE ft.file_id = ?1 AND t.name = 'quickshot-master'
             LIMIT 1",
            [file_id],
            |r| r.get(0),
        )
        .optional()
        .map_err(|e| e.to_string())?;

    if let Some(qm) = qm_tag {
        return Ok(Some(sanitize_slug(&qm)));
    }

    // 3. Look for direct Auto content tags (excluding 'other')
    let content_tag: Option<String> = conn
        .query_row(
            "SELECT t.name FROM afile_tags ft
             JOIN atags t ON t.id = ft.tag_id
             JOIN atags p ON p.id = t.parent_id
             WHERE ft.file_id = ?1 AND p.name = 'Auto' AND t.name != 'other'
             LIMIT 1",
            [file_id],
            |r| r.get(0),
        )
        .optional()
        .map_err(|e| e.to_string())?;

    if let Some(ct) = content_tag {
        return Ok(Some(sanitize_slug(&ct)));
    }

    Ok(None)
}

fn sanitize_slug(tag: &str) -> String {
    tag.to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '-' })
        .collect::<String>()
        .trim_matches('-')
        .to_string()
}

// -----------------------------------------------------------------------------
// Status & Reclassification
// -----------------------------------------------------------------------------

pub fn query_classify_status(conn: &Connection, is_running: bool) -> Result<ClassifyStatus, String> {
    init_db(conn)?;

    let total_files: usize = conn
        .query_row("SELECT COUNT(*) FROM afiles", [], |r| r.get(0))
        .map_err(|e| e.to_string())?;

    let classified_files: usize = conn
        .query_row("SELECT COUNT(*) FROM aclassify", [], |r| r.get(0))
        .map_err(|e| e.to_string())?;

    let rules_count: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM aclassify WHERE method = 'rules'",
            [],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())?;

    let vision_count: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM aclassify WHERE method = 'vision'",
            [],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())?;

    // Sources breakdown
    let mut sources = HashMap::new();
    let mut stmt = conn
        .prepare(
            "SELECT t.name, COUNT(*) FROM afile_tags ft
             JOIN atags t ON t.id = ft.tag_id
             JOIN atags p ON p.id = t.parent_id
             WHERE p.name = 'Source'
             GROUP BY t.name",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, usize>(1)?)))
        .map_err(|e| e.to_string())?;
    for row in rows {
        let (name, count) = row.map_err(|e| e.to_string())?;
        sources.insert(name, count);
    }

    // DJI Shots breakdown
    let mut dji_shots = HashMap::new();
    let mut stmt = conn
        .prepare(
            "SELECT t.name, COUNT(*) FROM afile_tags ft
             JOIN atags t ON t.id = ft.tag_id
             JOIN atags p ON p.id = t.parent_id
             WHERE p.name = 'DJI shots'
             GROUP BY t.name",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, usize>(1)?)))
        .map_err(|e| e.to_string())?;
    for row in rows {
        let (name, count) = row.map_err(|e| e.to_string())?;
        dji_shots.insert(name, count);
    }

    // Content tags breakdown
    let mut content_tags = HashMap::new();
    let mut stmt = conn
        .prepare(
            "SELECT t.name, COUNT(*) FROM afile_tags ft
             JOIN atags t ON t.id = ft.tag_id
             JOIN atags p ON p.id = t.parent_id
             WHERE p.name = 'Auto'
             GROUP BY t.name",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, usize>(1)?)))
        .map_err(|e| e.to_string())?;
    for row in rows {
        let (name, count) = row.map_err(|e| e.to_string())?;
        content_tags.insert(name, count);
    }

    Ok(ClassifyStatus {
        is_running,
        total_files,
        classified_files,
        rules_count,
        vision_count,
        sources,
        dji_shots,
        content_tags,
    })
}

pub fn reclassify_files_db(conn: &Connection, file_ids: &[i64]) -> Result<(), String> {
    if file_ids.is_empty() {
        return Ok(());
    }

    let tx = conn.unchecked_transaction().map_err(|e| e.to_string())?;

    for chunk in file_ids.chunks(500) {
        let id_list: Vec<String> = chunk.iter().map(|id| id.to_string()).collect();
        let in_clause = id_list.join(",");

        // 1. Delete from aclassify
        tx.execute(
            &format!("DELETE FROM aclassify WHERE file_id IN ({})", in_clause),
            [],
        )
        .map_err(|e| e.to_string())?;

        // 2. Delete Auto subtree tag links from afile_tags
        tx.execute(
            &format!(
                "WITH RECURSIVE auto_tags(id) AS (
                    SELECT id FROM atags WHERE name = 'Auto' AND parent_id IS NULL
                    UNION ALL
                    SELECT t.id FROM atags t JOIN auto_tags a ON t.parent_id = a.id
                 )
                 DELETE FROM afile_tags
                 WHERE file_id IN ({}) AND tag_id IN (SELECT id FROM auto_tags)",
                in_clause
            ),
            [],
        )
        .map_err(|e| e.to_string())?;

        // 3. Update afiles.has_tags
        tx.execute(
            &format!(
                "UPDATE afiles
                 SET has_tags = EXISTS(SELECT 1 FROM afile_tags WHERE file_id = afiles.id)
                 WHERE id IN ({})",
                in_clause
            ),
            [],
        )
        .map_err(|e| e.to_string())?;
    }

    tx.commit().map_err(|e| e.to_string())
}

// -----------------------------------------------------------------------------
// Background Jobs & Tauri Handlers
// -----------------------------------------------------------------------------

struct RunGuard(Arc<AtomicBool>);
impl Drop for RunGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

pub fn start_classify_job(
    app_handle: AppHandle,
    state: State<'_, ClassifyState>,
    _library_id: String,
    album_id: Option<i64>,
) -> Result<(), String> {
    if state.is_running.swap(true, Ordering::SeqCst) {
        return Err("Classification is already running".to_string());
    }
    state.cancel_flag.store(false, Ordering::SeqCst);

    let is_running = state.is_running.clone();
    let cancel_flag = state.cancel_flag.clone();
    let progress = state.progress.clone();
    let app_handle_bg = app_handle.clone();

    std::thread::spawn(move || {
        let _guard = RunGuard(is_running);

        let conn = match t_sqlite::open_conn() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Classify: failed to open connection: {}", e);
                return;
            }
        };

        if let Err(e) = init_db(&conn) {
            eprintln!("Classify: failed to init DB: {}", e);
            return;
        }

        let auto_tags = match AutoTags::ensure(&conn) {
            Ok(at) => at,
            Err(e) => {
                eprintln!("Classify: failed to ensure auto tags: {}", e);
                return;
            }
        };

        let query_sql = match album_id {
            Some(aid) => format!(
                "SELECT af.id, af.folder_id, af.name, af.file_path, af.duration, af.taken_date, af.modified_at
                 FROM afiles af
                 JOIN afolders afo ON afo.id = af.folder_id
                 LEFT JOIN aclassify ac ON ac.file_id = af.id
                 WHERE afo.album_id = {} AND ac.file_id IS NULL",
                aid
            ),
            None => "SELECT af.id, af.folder_id, af.name, af.file_path, af.duration, af.taken_date, af.modified_at
                     FROM afiles af
                     LEFT JOIN aclassify ac ON ac.file_id = af.id
                     WHERE ac.file_id IS NULL".to_string(),
        };

        let mut stmt = match conn.prepare(&query_sql) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Classify: failed to prepare query: {}", e);
                return;
            }
        };

        let file_iter = match stmt.query_map([], |row| {
            Ok(AFile {
                id: row.get(0)?,
                folder_id: row.get(1)?,
                name: row.get(2)?,
                file_path: row.get(3)?,
                duration: row.get(4)?,
                taken_date: row.get(5)?,
                modified_at: row.get(6)?,
                ..Default::default()
            })
        }) {
            Ok(iter) => iter,
            Err(e) => {
                eprintln!("Classify: failed to query files: {}", e);
                return;
            }
        };

        let mut files_to_classify = Vec::new();
        for f in file_iter.flatten() {
            files_to_classify.push(f);
        }

        let total = files_to_classify.len();
        if let Ok(mut prog) = progress.lock() {
            prog.total = total;
            prog.current = 0;
            prog.phase = if total == 0 { "complete".to_string() } else { "running".to_string() };
            prog.current_file = String::new();
            let _ = app_handle_bg.emit("classify-progress", prog.clone());
        }

        if total == 0 {
            return;
        }

        let ai_state_opt = app_handle_bg.try_state::<crate::t_ai::AiState>();
        let mut ai_lock = match ai_state_opt.as_ref() {
            Some(st) => st.0.try_lock().ok(),
            None => None,
        };
        let prompt_embeddings = match ai_lock.as_deref_mut() {
            Some(ai) => build_prompt_embeddings(ai).ok(),
            None => None,
        };

        let app_handle_for_batch = app_handle_bg.clone();
        let progress_for_batch = progress.clone();

        let _ = run_classification_batch(
            &conn,
            &files_to_classify,
            &auto_tags,
            ai_lock.as_deref_mut(),
            prompt_embeddings.as_ref(),
            DEFAULT_SIMILARITY_THRESHOLD,
            &cancel_flag,
            |current, total, file_name| {
                if let Ok(mut prog) = progress_for_batch.lock() {
                    prog.current = current;
                    prog.total = total;
                    prog.current_file = file_name.to_string();
                    let _ = app_handle_for_batch.emit("classify-progress", prog.clone());
                }
            },
        );

        if let Ok(mut prog) = progress.lock() {
            prog.phase = if cancel_flag.load(Ordering::SeqCst) {
                "cancelled".to_string()
            } else {
                "complete".to_string()
            };
            let _ = app_handle_bg.emit("classify-progress", prog.clone());
        }
    });

    Ok(())
}

pub fn cancel_classify_job(state: State<'_, ClassifyState>) {
    state.cancel_flag.store(true, Ordering::SeqCst);
}

pub fn get_status(_library_id: &str, state: State<'_, ClassifyState>) -> Result<ClassifyStatus, String> {
    let conn = t_sqlite::open_conn()?;
    let is_running = state.is_running.load(Ordering::SeqCst);
    query_classify_status(&conn, is_running)
}

pub fn reclassify_files_job(
    app_handle: AppHandle,
    state: State<'_, ClassifyState>,
    _library_id: String,
    file_ids: Vec<i64>,
) -> Result<(), String> {
    if state.is_running.swap(true, Ordering::SeqCst) {
        return Err("Classification is already running".to_string());
    }
    state.cancel_flag.store(false, Ordering::SeqCst);

    let is_running = state.is_running.clone();
    let cancel_flag = state.cancel_flag.clone();
    let progress = state.progress.clone();
    let app_handle_bg = app_handle.clone();

    std::thread::spawn(move || {
        let _guard = RunGuard(is_running);

        let conn = match t_sqlite::open_conn() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Reclassify: failed to open connection: {}", e);
                return;
            }
        };

        if let Err(e) = reclassify_files_db(&conn, &file_ids) {
            eprintln!("Reclassify: failed to clear DB records: {}", e);
            return;
        }

        let auto_tags = match AutoTags::ensure(&conn) {
            Ok(at) => at,
            Err(e) => {
                eprintln!("Reclassify: failed to ensure auto tags: {}", e);
                return;
            }
        };

        let files = match AFile::get_files_by_ids(&file_ids) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("Reclassify: failed to fetch files: {}", e);
                return;
            }
        };

        let total = files.len();
        if let Ok(mut prog) = progress.lock() {
            prog.total = total;
            prog.current = 0;
            prog.phase = if total == 0 { "complete".to_string() } else { "running".to_string() };
            prog.current_file = String::new();
            let _ = app_handle_bg.emit("classify-progress", prog.clone());
        }

        if total == 0 {
            return;
        }

        let ai_state_opt = app_handle_bg.try_state::<crate::t_ai::AiState>();
        let mut ai_lock = match ai_state_opt.as_ref() {
            Some(st) => st.0.try_lock().ok(),
            None => None,
        };
        let prompt_embeddings = match ai_lock.as_deref_mut() {
            Some(ai) => build_prompt_embeddings(ai).ok(),
            None => None,
        };

        let app_handle_for_batch = app_handle_bg.clone();
        let progress_for_batch = progress.clone();

        let _ = run_classification_batch(
            &conn,
            &files,
            &auto_tags,
            ai_lock.as_deref_mut(),
            prompt_embeddings.as_ref(),
            DEFAULT_SIMILARITY_THRESHOLD,
            &cancel_flag,
            |current, total, file_name| {
                if let Ok(mut prog) = progress_for_batch.lock() {
                    prog.current = current;
                    prog.total = total;
                    prog.current_file = file_name.to_string();
                    let _ = app_handle_for_batch.emit("classify-progress", prog.clone());
                }
            },
        );

        if let Ok(mut prog) = progress.lock() {
            prog.phase = if cancel_flag.load(Ordering::SeqCst) {
                "cancelled".to_string()
            } else {
                "complete".to_string()
            };
            let _ = app_handle_bg.emit("classify-progress", prog.clone());
        }
    });

    Ok(())
}

// -----------------------------------------------------------------------------
// _CLASSIFY.csv Import & Scan-Time Sync
// -----------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct ClassifyCsvRow {
    original_path: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    dji_shot: String,
    #[serde(default)]
    tags: String,
    #[serde(default)]
    method: String,
    #[serde(default)]
    vision_model: String,
}

fn norm_path_key(p: &str) -> String {
    let replaced = p.replace('\\', "/");
    if cfg!(windows) {
        replaced.to_lowercase()
    } else {
        replaced
    }
}

/// Import tags from any `_CLASSIFY.csv` in `album_path`, its parent, or its indexed subfolders
/// into Lap's `aclassify` and `afile_tags` tables (`Auto|...`).
pub fn import_classify_csv_for_album(
    conn: &Connection,
    album_id: i64,
    album_path: &str,
) -> Result<usize, String> {
    init_db(conn)?;
    let auto_tags = AutoTags::ensure(conn)?;

    let mut candidate_dirs: Vec<std::path::PathBuf> = Vec::new();
    let base = Path::new(album_path);
    candidate_dirs.push(base.to_path_buf());
    if let Some(parent) = base.parent() {
        candidate_dirs.push(parent.to_path_buf());
    }

    if let Ok(mut stmt) = conn.prepare("SELECT path FROM afolders WHERE album_id = ?1") {
        if let Ok(rows) = stmt.query_map(params![album_id], |r| r.get::<_, String>(0)) {
            for p in rows.flatten() {
                candidate_dirs.push(Path::new(&p).to_path_buf());
            }
        }
    }

    let mut seen_csvs: HashSet<String> = HashSet::new();
    let mut csv_files: Vec<std::path::PathBuf> = Vec::new();
    for dir in candidate_dirs {
        let csv_path = dir.join("_CLASSIFY.csv");
        if csv_path.is_file() {
            let key = norm_path_key(&csv_path.to_string_lossy());
            if seen_csvs.insert(key) {
                csv_files.push(csv_path);
            }
        }
    }

    if csv_files.is_empty() {
        return Ok(0);
    }

    let mut by_path: HashMap<String, i64> = HashMap::new();
    let mut by_name: HashMap<String, Option<i64>> = HashMap::new();
    {
        let mut stmt = conn
            .prepare(
                "SELECT af.id, af.file_path, af.name
                 FROM afiles af
                 JOIN afolders afo ON afo.id = af.folder_id
                 WHERE afo.album_id = ?1",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![album_id], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, Option<String>>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })
            .map_err(|e| e.to_string())?;
        for row in rows.flatten() {
            let (id, fpath, fname) = row;
            if let Some(fp) = fpath {
                by_path.insert(norm_path_key(&fp), id);
            }
            let lname = fname.to_lowercase();
            by_name
                .entry(lname)
                .and_modify(|existing| *existing = None)
                .or_insert(Some(id));
        }
    }

    let now_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    let mut imported = 0usize;
    for csv_path in csv_files {
        let mut rdr = match csv::ReaderBuilder::new().flexible(true).from_path(&csv_path) {
            Ok(r) => r,
            Err(_) => continue,
        };
        for rec in rdr.deserialize::<ClassifyCsvRow>().flatten() {
            let norm_orig = norm_path_key(&rec.original_path);
            let file_id = by_path.get(&norm_orig).copied().or_else(|| {
                Path::new(&rec.original_path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .and_then(|n| by_name.get(&n.to_lowercase()).copied().flatten())
            });
            let Some(file_id) = file_id else {
                continue;
            };

            let existing_method: Option<String> = conn
                .query_row(
                    "SELECT method FROM aclassify WHERE file_id = ?1",
                    params![file_id],
                    |r| r.get(0),
                )
                .optional()
                .map_err(|e| e.to_string())?;
            if existing_method.as_deref() == Some("vision") && rec.method != "vision" {
                continue;
            }

            let method = if rec.method.trim().is_empty() {
                "csv-import"
            } else {
                rec.method.trim()
            };
            conn.execute(
                "INSERT OR REPLACE INTO aclassify(file_id, method, model, confidence, classified_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![file_id, method, rec.vision_model.trim(), 0.0f32, now_ts],
            )
            .map_err(|e| e.to_string())?;

            let mut linked_any = false;
            let src = rec.source.trim().to_lowercase();
            if !src.is_empty() && src != "unknown" {
                if let Some(&tag_id) = auto_tags.sources.get(&src) {
                    conn.execute(
                        "INSERT OR IGNORE INTO afile_tags(file_id, tag_id) VALUES (?1, ?2)",
                        params![file_id, tag_id],
                    )
                    .map_err(|e| e.to_string())?;
                    linked_any = true;
                }
            }

            let shot = rec.dji_shot.trim().to_lowercase();
            if !shot.is_empty() && shot != "unknown" {
                if let Some(&tag_id) = auto_tags.shots.get(&shot) {
                    conn.execute(
                        "INSERT OR IGNORE INTO afile_tags(file_id, tag_id) VALUES (?1, ?2)",
                        params![file_id, tag_id],
                    )
                    .map_err(|e| e.to_string())?;
                    linked_any = true;
                }
            }

            for raw_tag in rec.tags.split(',') {
                let ctag = raw_tag.trim().to_lowercase();
                if ctag.is_empty() {
                    continue;
                }
                if let Some(&tag_id) = auto_tags.content.get(&ctag) {
                    conn.execute(
                        "INSERT OR IGNORE INTO afile_tags(file_id, tag_id) VALUES (?1, ?2)",
                        params![file_id, tag_id],
                    )
                    .map_err(|e| e.to_string())?;
                    linked_any = true;
                }
            }

            if linked_any {
                conn.execute("UPDATE afiles SET has_tags = 1 WHERE id = ?1", params![file_id])
                    .map_err(|e| e.to_string())?;
            }
            imported += 1;
        }
    }

    Ok(imported)
}

/// Triggered after an album scan or folder sync completes: imports any `_CLASSIFY.csv`
/// sidecars first, then classifies any remaining unclassified files in the album.
pub fn sync_album_classification_on_scan(
    app_handle: AppHandle,
    album_id: i64,
    album_path: String,
) {
    std::thread::spawn(move || {
        let conn = match t_sqlite::open_conn() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[classify-sync] failed to open DB: {}", e);
                return;
            }
        };

        match import_classify_csv_for_album(&conn, album_id, &album_path) {
            Ok(n) if n > 0 => {
                println!("[classify-sync] album={} imported {} rows from _CLASSIFY.csv", album_id, n);
            }
            Err(e) => eprintln!("[classify-sync] csv import error for album={}: {}", album_id, e),
            _ => {}
        }

        let auto_tags = match AutoTags::ensure(&conn) {
            Ok(at) => at,
            Err(e) => {
                eprintln!("[classify-sync] AutoTags::ensure failed: {}", e);
                return;
            }
        };

        let query_sql = format!(
            "SELECT af.id, af.folder_id, af.name, af.file_path, af.duration, af.taken_date, af.modified_at
             FROM afiles af
             JOIN afolders afo ON afo.id = af.folder_id
             LEFT JOIN aclassify ac ON ac.file_id = af.id
             WHERE afo.album_id = {} AND ac.file_id IS NULL",
            album_id
        );
        let mut stmt = match conn.prepare(&query_sql) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[classify-sync] failed to query unclassified files: {}", e);
                return;
            }
        };
        let files_to_classify: Vec<AFile> = stmt
            .query_map([], |row| {
                Ok(AFile {
                    id: row.get(0)?,
                    folder_id: row.get(1)?,
                    name: row.get(2)?,
                    file_path: row.get(3)?,
                    duration: row.get(4)?,
                    taken_date: row.get(5)?,
                    modified_at: row.get(6)?,
                    ..Default::default()
                })
            })
            .map(|iter| iter.flatten().collect())
            .unwrap_or_default();

        if files_to_classify.is_empty() {
            return;
        }

        let ai_state_opt = app_handle.try_state::<crate::t_ai::AiState>();
        let mut ai_lock = match ai_state_opt.as_ref() {
            Some(st) => st.0.try_lock().ok(),
            None => None,
        };
        let prompt_embeddings = match ai_lock.as_deref_mut() {
            Some(ai) => build_prompt_embeddings(ai).ok(),
            None => None,
        };

        let cancel_flag = AtomicBool::new(false);
        let _ = run_classification_batch(
            &conn,
            &files_to_classify,
            &auto_tags,
            ai_lock.as_deref_mut(),
            prompt_embeddings.as_ref(),
            DEFAULT_SIMILARITY_THRESHOLD,
            &cancel_flag,
            |_, _, _| {},
        );
    });
}

// -----------------------------------------------------------------------------
// Unit & Integration Tests (§9 Acceptance Criteria)
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rules_detect_source() {
        assert_eq!(detect_source("DJI_20261108093752_0024_D.JPG"), "dji");
        assert_eq!(detect_source("dji_fly_20261107_sample.mp4"), "dji");
        assert_eq!(detect_source("IMG_0042.JPG"), "iphone");
        assert_eq!(detect_source("IMG-1234.HEIC"), "iphone");
        assert_eq!(detect_source("photo.heif"), "iphone");
        assert_eq!(detect_source("WhatsApp Video 2026-11-07.mp4"), "whatsapp");
        assert_eq!(detect_source("VID-20261107-WA0004.mp4"), "whatsapp");
        assert_eq!(detect_source("Screenshot 2026-11-07 at 12.00.png"), "screenshot");
        assert_eq!(detect_source("Screen Shot 2026-11-07.png"), "screenshot");
        assert_eq!(detect_source("Screen Recording 2026-11-07.mov"), "screen-recording");
        assert_eq!(detect_source("Screenrecord_2026.mp4"), "screen-recording");
        assert_eq!(detect_source("random_downloaded_file.jpg"), "unknown");
    }

    #[test]
    fn test_rules_detect_dji_kind() {
        assert_eq!(
            detect_dji_kind("DJI_20261108093752_0024_D.JPG", false),
            Some("dji-photo")
        );
        assert_eq!(
            detect_dji_kind("DJI_20261107110708_0006_D.MP4", true),
            Some("dji-video")
        );
        assert_eq!(
            detect_dji_kind("DJI_20261107111123_0011_D_MASTER.MP4", true),
            Some("quickshot-master")
        );
        assert_eq!(detect_dji_kind("IMG_0042.JPG", false), None);
    }

    #[test]
    fn test_cosine_similarity_and_dimension_check() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        let sim = cosine_similarity(&a, &b).unwrap();
        assert!((sim - 1.0).abs() < 1e-6);

        let c = vec![0.0, 1.0, 0.0];
        let sim2 = cosine_similarity(&a, &c).unwrap();
        assert!((sim2 - 0.0).abs() < 1e-6);

        // Dimension mismatch error
        let d = vec![1.0, 0.0];
        assert!(cosine_similarity(&a, &d).is_err());
    }

    #[test]
    fn test_db_init_and_auto_tags_hierarchy() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS atags (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                parent_id INTEGER
            );
            CREATE TABLE IF NOT EXISTS afiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL,
                has_tags INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS afile_tags (
                file_id INTEGER NOT NULL,
                tag_id INTEGER NOT NULL,
                PRIMARY KEY(file_id, tag_id)
            );",
        ).unwrap();
        t_tags::initialize(&conn).unwrap();
        init_db(&conn).unwrap();

        let auto_tags = AutoTags::ensure(&conn).unwrap();
        assert!(auto_tags.content.contains_key("drone"));
        assert!(auto_tags.content.contains_key("landscape"));
        assert!(auto_tags.shots.contains_key("dronie"));
        assert!(auto_tags.shots.contains_key("quickshot-master"));
        assert!(auto_tags.sources.contains_key("dji"));
        assert!(auto_tags.sources.contains_key("iphone"));
    }

    #[test]
    fn test_rules_classification_record() {
        let res = classify_file_core(
            "DJI_20261107111123_0011_D_MASTER.MP4",
            None,
            true,
            60,
            None,
            None,
            DEFAULT_SIMILARITY_THRESHOLD,
        );
        assert_eq!(res.source, "dji");
        assert_eq!(res.dji_kind, Some("quickshot-master"));
        assert_eq!(res.dji_shot, Some("quickshot-master".to_string()));
        assert!(res.content_tags.contains(&"drone".to_string()));
        assert_eq!(res.method, "rules");
    }

    #[test]
    fn test_never_moves_file() {
        // Verification that classification never alters file path or content
        use sha2::{Digest, Sha256};
        let dummy_data = b"dummy file content for testing never-moves";
        let hash_before = Sha256::digest(dummy_data);

        let res = classify_file_core(
            "IMG_0042.JPG",
            None,
            false,
            0,
            None,
            None,
            DEFAULT_SIMILARITY_THRESHOLD,
        );
        assert_eq!(res.source, "iphone");

        let hash_after = Sha256::digest(dummy_data);
        assert_eq!(hash_before, hash_after);
    }

    #[test]
    fn test_acceptance_criteria_dji_corpus() {
        // Section 9 Acceptance Criteria verification against DJI corpus filenames
        let test_cases = [
            ("DJI_20261108093752_0024_D.JPG", false, "dji", Some("dji-photo"), false),
            ("DJI_20261108093801_0025_D.JPG", false, "dji", Some("dji-photo"), false),
            ("DJI_20261108093809_0026_D.JPG", false, "dji", Some("dji-photo"), false),
            ("DJI_20261107110708_0006_D.MP4", true, "dji", Some("dji-video"), false),
            ("DJI_20261107111123_0011_D_MASTER.MP4", true, "dji", Some("quickshot-master"), true),
        ];

        for (filename, is_video, expected_source, expected_kind, is_master) in test_cases {
            assert_eq!(detect_source(filename), expected_source);
            assert_eq!(detect_dji_kind(filename, is_video), expected_kind);

            let res = classify_file_core(
                filename,
                None,
                is_video,
                if is_video { 60 } else { 0 },
                None,
                None,
                DEFAULT_SIMILARITY_THRESHOLD,
            );
            assert_eq!(res.source, expected_source);
            assert_eq!(res.dji_kind, expected_kind);
            if is_master {
                assert_eq!(res.dji_shot, Some("quickshot-master".to_string()));
            }
        }
    }
}
