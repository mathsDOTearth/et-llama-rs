//! `et-llama`: demonstration programme for et-llama-rs.
//!
//! At present one command is provided:
//!
//! ```text
//! et-llama info <model.gguf> [--context <tokens>] [--device <index>]
//!                            [--metadata] [--tensors]
//! ```
//!
//! It reads the header of a GGUF model, prints its hyperparameters and weight
//! formats, and assesses the model against the device: whether the weights and
//! key/value cache fit in device DRAM, and the bandwidth-bound ceiling on the
//! generation rate. Without `--device` the nominal figures of the ET-SoC-1 PCIe
//! card are used; with it, the figures are queried from the device.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

use et_llama::device_budget::DeviceBudget;
use et_llama::gguf::{GgmlType, GgufFile};
use et_llama::model::{KV_CACHE_ELEMENT_BYTES, ModelConfig, ModelFootprint, TARGET_ARCHITECTURES};

const USAGE: &str = "\
usage: et-llama info <model.gguf> [options]

Reads a GGUF model and assesses it against the ET-SoC-1.

options:
  --context <tokens>  context length to assess (default: 4096 and the model's own)
  --device <index>    query capacity and bandwidth from /dev/et<index>_ops
                      (default: nominal figures for the ET-SoC-1 PCIe card)
  --metadata          list every metadata key
  --tensors           list every tensor";

/// Context length assessed by default, alongside the model's own.
const DEFAULT_ASSESSED_CONTEXT: u64 = 4096;

struct InfoOptions {
    model_path: PathBuf,
    context_length: Option<u64>,
    device_index: Option<u32>,
    list_metadata: bool,
    list_tensors: bool,
}

fn parse_arguments(arguments: &[String]) -> Result<InfoOptions, String> {
    let mut remaining = arguments.iter();
    match remaining.next().map(String::as_str) {
        Some("info") => {}
        Some(command) => return Err(format!("unknown command {command:?}")),
        None => return Err("no command given".to_owned()),
    }
    let mut model_path = None;
    let mut context_length = None;
    let mut device_index = None;
    let mut list_metadata = false;
    let mut list_tensors = false;
    while let Some(argument) = remaining.next() {
        match argument.as_str() {
            "--context" => {
                let value = remaining.next().ok_or("--context requires a value")?;
                let tokens: u64 = value
                    .parse()
                    .map_err(|_| format!("--context {value:?} is not a number of tokens"))?;
                context_length = Some(tokens);
            }
            "--device" => {
                let value = remaining.next().ok_or("--device requires a value")?;
                let index: u32 = value
                    .parse()
                    .map_err(|_| format!("--device {value:?} is not a device index"))?;
                device_index = Some(index);
            }
            "--metadata" => list_metadata = true,
            "--tensors" => list_tensors = true,
            option if option.starts_with("--") => return Err(format!("unknown option {option}")),
            path if model_path.is_none() => model_path = Some(PathBuf::from(path)),
            extra => return Err(format!("unexpected argument {extra:?}")),
        }
    }
    Ok(InfoOptions {
        model_path: model_path.ok_or("no model file given")?,
        context_length,
        device_index,
        list_metadata,
        list_tensors,
    })
}

/// Formats a byte count in decimal units, matching the units of bandwidth.
fn format_bytes(bytes: u64) -> String {
    let bytes = bytes as f64;
    if bytes >= 1.0e9 {
        format!("{:.2} GB", bytes / 1.0e9)
    } else if bytes >= 1.0e6 {
        format!("{:.2} MB", bytes / 1.0e6)
    } else if bytes >= 1.0e3 {
        format!("{:.2} kB", bytes / 1.0e3)
    } else {
        format!("{bytes} B")
    }
}

fn run(options: &InfoOptions) -> Result<(), String> {
    let file = GgufFile::open(&options.model_path)
        .map_err(|error| format!("{}: {error}", options.model_path.display()))?;

    println!("{}", options.model_path.display());
    println!(
        "  GGUF version {}, {} metadata keys, {} tensors, file {}",
        file.version,
        file.metadata.len(),
        file.tensors.len(),
        format_bytes(file.file_length)
    );
    if let Some(name) = file
        .metadata("general.name")
        .and_then(|value| value.as_str())
    {
        println!("  name: {name}");
    }

    if options.list_metadata {
        println!("\nMetadata");
        for (key, value) in &file.metadata {
            println!("  {key} ({}) = {value}", value.value_type().name());
        }
    }

    let sizes = file.tensor_sizes();
    if options.list_tensors {
        println!("\nTensors");
        for (tensor, size) in file.tensors.iter().zip(&sizes) {
            println!(
                "  {:<40} {:<8} {:<24} {}",
                tensor.name,
                tensor.tensor_type,
                format!("{:?}", tensor.dimensions),
                format_bytes(*size)
            );
        }
    }

    println!("\nWeight formats");
    let mut by_type: BTreeMap<GgmlType, (usize, u64)> = BTreeMap::new();
    for (tensor, size) in file.tensors.iter().zip(&sizes) {
        let entry = by_type.entry(tensor.tensor_type).or_default();
        entry.0 += 1;
        entry.1 += size;
    }
    let total_bytes: u64 = sizes.iter().sum();
    for (tensor_type, (count, bytes)) in &by_type {
        println!(
            "  {:<8} {:>5} tensors  {:>10}  {:5.1}%",
            tensor_type,
            count,
            format_bytes(*bytes),
            100.0 * *bytes as f64 / total_bytes.max(1) as f64
        );
    }
    println!(
        "  total    {:>5} tensors  {:>10}",
        file.tensors.len(),
        format_bytes(total_bytes)
    );

    let config = ModelConfig::from_gguf(&file).map_err(|error| error.to_string())?;
    println!("\nModel");
    println!(
        "  architecture {}{}",
        config.architecture,
        if config.is_target_architecture() {
            String::new()
        } else {
            format!(
                " (outside the first milestone, which targets {})",
                TARGET_ARCHITECTURES.join(" and ")
            )
        }
    );
    println!(
        "  {} layers, width {}, feed-forward {}",
        config.layer_count,
        config.embedding_length,
        config
            .feed_forward_length
            .map_or_else(|| "per layer".to_owned(), |length| length.to_string())
    );
    println!(
        "  {} query heads over {} key/value heads ({} per group), head dimension {}",
        config.head_count,
        config.kv_head_count,
        config.query_heads_per_kv_head(),
        config.key_length
    );
    println!(
        "  context {}, vocabulary {}",
        config.context_length,
        config
            .vocabulary_size
            .map_or_else(|| "unknown".to_owned(), |size| size.to_string())
    );

    let budget = match options.device_index {
        Some(index) => DeviceBudget::query(index)
            .map_err(|error| format!("cannot query device {index}: {error}"))?,
        None => DeviceBudget::nominal(),
    };
    println!("\nDevice");
    match options.device_index {
        Some(index) => println!(
            "  /dev/et{index}_ops: {} shires at {} MHz",
            budget
                .shire_count
                .map_or_else(|| "unknown".to_owned(), |count| count.to_string()),
            budget
                .minion_frequency_mhz
                .map_or_else(|| "unknown".to_owned(), |frequency| frequency.to_string())
        ),
        None => println!("  nominal ET-SoC-1 PCIe card (use --device to query a device)"),
    }
    println!(
        "  DRAM {}, bandwidth {:.0} GB/s",
        format_bytes(budget.dram_bytes),
        budget.bandwidth_bytes_per_second / 1.0e9
    );

    let footprint = ModelFootprint::new(&file, &config);
    println!("\nAssessment (bandwidth-bound upper limits; see ROADMAP.md)");
    println!(
        "  weights read per generated token {}",
        format_bytes(footprint.weight_bytes_per_token)
    );
    println!(
        "  key/value cache {} per token position ({KV_CACHE_ELEMENT_BYTES}-byte f16 elements)",
        format_bytes(footprint.kv_cache_bytes_per_position)
    );
    println!(
        "  generation with an empty cache: at most {:.1} tokens/s",
        footprint.generation_ceiling(budget.bandwidth_bytes_per_second, 0)
    );
    let contexts = match options.context_length {
        Some(context) => vec![context],
        None if config.context_length > DEFAULT_ASSESSED_CONTEXT => {
            vec![DEFAULT_ASSESSED_CONTEXT, config.context_length]
        }
        None => vec![config.context_length],
    };
    for context in contexts {
        let resident = footprint.resident_bytes(context);
        let verdict = if resident <= budget.dram_bytes {
            "fits"
        } else {
            "does not fit"
        };
        println!(
            "  context {:>7}: cache {:>10}, resident {:>10} ({verdict}); \
             with a full cache at most {:.1} tokens/s",
            context,
            format_bytes(footprint.kv_cache_bytes(context)),
            format_bytes(resident),
            footprint.generation_ceiling(budget.bandwidth_bytes_per_second, context)
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments
        .iter()
        .any(|argument| argument == "--help" || argument == "-h")
    {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let options = match parse_arguments(&arguments) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("et-llama: {message}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("et-llama: {message}");
            ExitCode::FAILURE
        }
    }
}
