//! AutoShorts 11.0 — Movie Intelligence Isolated Tauri Bridge
//!
//! Exclusively triggers the Movie Intelligence Pipeline (Dual-Stream + Universal Guardian)
//! without mixing or impacting any podcast pipeline subsystems.

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use tauri::Emitter;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MovieAnalysisProgress {
    pub percent: f64,
    pub stage: String,
    pub status_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MovieCandidate {
    pub id: String,
    pub rank: usize,
    pub title: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub duration_sec: f64,
    pub virality_score: f64,
    pub category: String,
    pub hook: String,
    pub rationale: String,
    pub closure_score: f64,
    #[serde(default)]
    pub thumbnail_path: Option<String>,
    #[serde(default)]
    pub storyboard_paths: Option<Vec<String>>,
    #[serde(default)]
    pub characters: Option<Vec<String>>,
    #[serde(default)]
    pub vlm_model: Option<String>,
    #[serde(default)]
    pub vlm_hook_score: Option<f64>,
    #[serde(default)]
    pub vlm_clarity_score: Option<f64>,
    #[serde(default)]
    pub vlm_stakes_score: Option<f64>,
    #[serde(default)]
    pub vlm_payoff_score: Option<f64>,
}

pub fn parse_movie_progress_line(line: &str) -> Option<MovieAnalysisProgress> {
    let trimmed = line.trim();
    if !trimmed.starts_with("MOVIE_PROGRESS|") {
        return None;
    }
    let mut parts = trimmed.splitn(4, '|');
    let _tag = parts.next()?;
    let pct = parts.next()?.trim().parse::<f64>().ok()?.clamp(0.0, 100.0);
    let stage = parts.next()?.trim().to_string();
    let status_text = parts.next().unwrap_or("").trim().to_string();
    Some(MovieAnalysisProgress {
        percent: pct,
        stage,
        status_text,
    })
}

fn resolve_python_and_script() -> Result<(PathBuf, PathBuf), String> {
    // 1. Check fixed project root
    let root = PathBuf::from(r"D:\College\Autoshorts 11.0");
    let python = root.join(".venv").join("Scripts").join("python.exe");
    let script = root.join("movie_intelligence").join("run_movie_pipeline.py");
    if python.exists() && script.exists() {
        return Ok((python, script));
    }

    // 2. Fallback relative to current working directory or executable
    let mut check_dirs = Vec::new();
    if let Ok(cur) = std::env::current_dir() {
        check_dirs.push(cur.clone());
        if let Some(p) = cur.parent() {
            check_dirs.push(p.to_path_buf());
            if let Some(pp) = p.parent() {
                check_dirs.push(pp.to_path_buf());
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            check_dirs.push(p.to_path_buf());
            if let Some(pp) = p.parent() {
                check_dirs.push(pp.to_path_buf());
            }
        }
    }

    for dir in check_dirs {
        let p = dir.join(".venv").join("Scripts").join("python.exe");
        let s = dir.join("movie_intelligence").join("run_movie_pipeline.py");
        if p.exists() && s.exists() {
            return Ok((p, s));
        }
    }

    Err("Could not locate Python virtual environment (.venv) or run_movie_pipeline.py".to_string())
}

/// Invokes the Movie Intelligence Pipeline for a movie file.
/// Streams structured progress events to the UI and prints logs live to the terminal.
#[tauri::command]
pub async fn analyze_movie_pipeline(
    app: tauri::AppHandle,
    movie_path: String,
    top_k: Option<usize>,
    offset: Option<usize>,
    temperature: Option<f64>,
    force_reanalyze: Option<bool>,
) -> Result<Vec<MovieCandidate>, String> {
    let (python, script) = resolve_python_and_script()?;
    let movie_file = PathBuf::from(&movie_path);
    if !movie_file.exists() {
        return Err(format!("Movie file does not exist: {}", movie_path));
    }

    let force = force_reanalyze.unwrap_or(false);
    println!("\n=================================================================");
    println!("   [TAURI BACKEND] EXECUTING MOVIE INTELLIGENCE PIPELINE        ");
    println!("   Target Movie: {}", movie_path);
    println!(
        "   Top-K: {:?}, Offset: {:?}, Temp: {:?}, ForceReanalyze: {}",
        top_k, offset, temperature, force
    );
    println!("=================================================================\n");

    let _ = app.emit(
        "movie-analysis-progress",
        MovieAnalysisProgress {
            percent: 1.0,
            stage: "initializing".to_string(),
            status_text: "Launching Movie Intelligence & NVIDIA VLM Pipeline...".to_string(),
        },
    );

    let temp_json = std::env::temp_dir().join(format!("movie_candidates_{}.json", uuid::Uuid::new_v4()));

    let movie_intel_dir = script.parent().ok_or_else(|| "Could not determine movie_intelligence folder".to_string())?;
    let project_root = movie_intel_dir.parent().unwrap_or(movie_intel_dir).to_path_buf();

    let mut cmd = std::process::Command::new(&python);
    cmd.current_dir(&project_root);
    cmd.env("HF_HUB_DISABLE_SYMLINKS_WARNING", "1");
    cmd.env("PYTHONUNBUFFERED", "1");
    cmd.arg("-u")
        .arg(&script)
        .arg("--movie")
        .arg(&movie_path)
        .arg("--output-json")
        .arg(&temp_json);

    let k = top_k.unwrap_or(0);
    cmd.arg("--top-k").arg(k.to_string());
    cmd.arg("--offset").arg(offset.unwrap_or(0).to_string());
    cmd.arg("--temperature").arg(format!("{:.2}", temperature.unwrap_or(0.0)));
    if force {
        cmd.arg("--force-reanalyze");
    }

    // Pipe stdout to parse real-time MOVIE_PROGRESS events while mirroring logs to terminal
    cmd.stdout(std::process::Stdio::piped());
    cmd.stderr(std::process::Stdio::inherit());

    let app_handle = app.clone();
    let status = tokio::task::spawn_blocking(move || -> Result<std::process::ExitStatus, String> {
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn movie intelligence runner: {}", e))?;

        if let Some(stdout) = child.stdout.take() {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                if let Some(prog) = parse_movie_progress_line(&line) {
                    let _ = app_handle.emit("movie-analysis-progress", &prog);
                } else {
                    println!("{}", line);
                }
            }
        }

        child
            .wait()
            .map_err(|e| format!("Failed while waiting for movie intelligence runner: {}", e))
    })
    .await
    .map_err(|e| format!("Task spawn error: {}", e))??;

    if !status.success() {
        return Err(format!(
            "Movie intelligence runner failed with exit code: {:?}",
            status.code()
        ));
    }

    if !temp_json.exists() {
        return Err("Movie pipeline completed successfully but candidates JSON was not created".to_string());
    }

    let json_content = std::fs::read_to_string(&temp_json)
        .map_err(|e| format!("Failed to read candidates output file: {}", e))?;
    let _ = std::fs::remove_file(&temp_json);

    let candidates: Vec<MovieCandidate> = serde_json::from_str(&json_content)
        .map_err(|e| format!("Failed to parse movie candidates JSON: {}", e))?;

    println!("\n[TAURI BACKEND] Movie Intelligence analysis completed. Discovered {} scenes.", candidates.len());
    Ok(candidates)
}

/// Safely loads a cached candidate preview JPEG thumbnail from disk as a base64 data URL.
#[tauri::command]
pub async fn get_movie_thumbnail_data_url(path: String) -> Result<String, String> {
    tokio::task::spawn_blocking(move || {
        let pb = PathBuf::from(&path);
        if !pb.exists() || !pb.is_file() {
            return Err("Thumbnail file does not exist".to_string());
        }

        let norm = path.replace('\\', "/").to_ascii_lowercase();
        if !norm.contains("/thumbs/") {
            return Err("Access denied: path must reside in movie thumbnail cache".to_string());
        }

        let ext = pb
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let mime = match ext.as_str() {
            "jpg" | "jpeg" => "image/jpeg",
            "png" => "image/png",
            "webp" => "image/webp",
            _ => return Err("Unsupported image extension".to_string()),
        };

        let meta = std::fs::metadata(&pb).map_err(|e| format!("Failed to stat thumbnail: {}", e))?;
        if meta.len() > 2 * 1024 * 1024 {
            return Err("Thumbnail image exceeds 2 MiB limit".to_string());
        }

        let bytes = std::fs::read(&pb).map_err(|e| format!("Failed to read thumbnail: {}", e))?;
        let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
        Ok(format!("data:{};base64,{}", mime, encoded))
    })
    .await
    .map_err(|e| format!("Task join error: {}", e))?
}

/// Cuts a single movie candidate scene into a vertical 9:16 short with blurred wings.
#[tauri::command]
pub async fn cut_movie_candidate(
    movie_path: String,
    start_sec: f64,
    duration_sec: f64,
    rank: usize,
) -> Result<String, String> {
    let (python, script) = resolve_python_and_script()?;
    let movie_file = PathBuf::from(&movie_path);
    if !movie_file.exists() {
        return Err(format!("Movie file does not exist: {}", movie_path));
    }

    let movie_intel_dir = script.parent().ok_or_else(|| "Could not determine movie_intelligence folder".to_string())?;
    let project_root = movie_intel_dir.parent().unwrap_or(movie_intel_dir).to_path_buf();

    let render_script = movie_intel_dir.join("render_movie_candidate.py");
    if !render_script.exists() {
        return Err(format!("render_movie_candidate.py not found at {}", render_script.display()));
    }

    let safe_stem = movie_file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("movie");
    let out_dir = project_root.join("movie_intelligence").join("output");
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("Failed to create output dir: {}", e))?;

    let out_file = out_dir.join(format!("movie_short_rank{}_{}.mp4", rank, safe_stem));

    println!("\n=================================================================");
    println!("   [TAURI BACKEND] CUTTING MOVIE CANDIDATE SHORT                ");
    println!("   Movie: {}", movie_path);
    println!("   Rank #{}, Start: {:.2}s, Duration: {:.2}s", rank, start_sec, duration_sec);
    println!("   Target Output: {}", out_file.display());
    println!("=================================================================\n");

    let mut cmd = std::process::Command::new(&python);
    cmd.current_dir(&project_root);
    cmd.arg("-u")
        .arg(&render_script)
        .arg("--movie")
        .arg(&movie_path)
        .arg("--start")
        .arg(format!("{:.3}", start_sec))
        .arg("--duration")
        .arg(format!("{:.3}", duration_sec))
        .arg("--rank")
        .arg(rank.to_string())
        .arg("--output")
        .arg(&out_file);

    let output = tokio::task::spawn_blocking(move || cmd.output())
        .await
        .map_err(|e| format!("Task spawn error: {}", e))?
        .map_err(|e| format!("Failed to execute clip cutter: {}", e))?;

    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let stderr_str = String::from_utf8_lossy(&output.stderr);
    if !stdout_str.is_empty() {
        println!("{}", stdout_str);
    }
    if !stderr_str.is_empty() {
        eprintln!("{}", stderr_str);
    }

    if !output.status.success() {
        let msg = if !stderr_str.trim().is_empty() {
            stderr_str.trim().to_string()
        } else {
            stdout_str.trim().to_string()
        };
        return Err(format!("Clip cutter failed (exit code {:?}): {}", output.status.code(), msg));
    }

    if !out_file.exists() {
        return Err(format!("Clip rendered but output file not found at {}", out_file.display()));
    }

    println!("\n[TAURI BACKEND] Candidate #{} rendered successfully -> {}\n", rank, out_file.display());
    Ok(out_file.to_string_lossy().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_python_and_script_exists() {
        let (python, script) = resolve_python_and_script().expect("resolve_python_and_script failed");
        assert!(python.exists(), "python must exist at {:?}", python);
        assert!(script.exists(), "run_movie_pipeline.py must exist at {:?}", script);
    }

    #[test]
    fn test_render_movie_candidate_script_exists() {
        let (_python, script) = resolve_python_and_script().expect("resolve_python_and_script failed");
        let movie_intel_dir = script.parent().expect("script must have parent");
        let render_script = movie_intel_dir.join("render_movie_candidate.py");
        assert!(render_script.exists(), "render_movie_candidate.py must exist at {:?}", render_script);
    }

    #[test]
    fn test_parse_movie_progress_line_and_backwards_compat_serde() {
        let prog = parse_movie_progress_line("MOVIE_PROGRESS|74.5|vlm_queue|NVIDIA VLM Wave 2/4: Enriched 15/48 scenes")
            .expect("must parse MOVIE_PROGRESS line");
        assert!((prog.percent - 74.5).abs() < 0.01);
        assert_eq!(prog.stage, "vlm_queue");
        assert_eq!(prog.status_text, "NVIDIA VLM Wave 2/4: Enriched 15/48 scenes");

        assert!(parse_movie_progress_line("[Stage 2] Segmenting Movie...").is_none());

        // Old cached SQLite candidate JSON without VLM/thumbnail fields must deserialize cleanly
        let legacy_json = r#"[{
            "id":"movie-cand-1","rank":1,"title":"Test","startSec":10.0,"endSec":50.0,
            "durationSec":40.0,"viralityScore":88.0,"category":"Visceral Action",
            "hook":"Look out!","rationale":"Desc","closureScore":91.0
        }]"#;
        let parsed: Vec<MovieCandidate> = serde_json::from_str(legacy_json).expect("legacy JSON deserialize");
        assert_eq!(parsed.len(), 1);
        assert!(parsed[0].thumbnail_path.is_none());
        assert!(parsed[0].characters.is_none());
    }
}
