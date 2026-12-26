//! `et-llama info`: model summary and assessment against the device.
//!
//! The header of a GGUF model is read; its hyperparameters and weight formats
//! are printed, and the model is assessed against the device: whether the
//! weights and key/value cache fit in device DRAM, and the bandwidth-bound
//! ceiling on the generation rate. Without `--device` the nominal figures of
//! the ET-SoC-1 PCIe card are used; with it, the figures are queried from the
//! device.

use std::collections::BTreeMap;
use std::path::PathBuf;

use et_llama::device_budget::DeviceBudget;
use et_llama::gguf::{GgmlType, GgufFile};
use et_llama::model::{
    HOST_ARCHITECTURES, KV_CACHE_ELEMENT_BYTES, LayerPattern, ModelConfig, ModelFootprint,
};

pub const USAGE: &str = "\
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

pub struct InfoOptions {
    model_path: PathBuf,
    context_length: Option<u64>,
    device_index: Option<u32>,
    list_metadata: bool,
    list_tensors: bool,
}

/// Parses the arguments that follow the command name.
pub fn parse_arguments(arguments: &[String]) -> Result<InfoOptions, String> {
    let mut remaining = arguments.iter();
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
pub fn format_bytes(bytes: u64) -> String {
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

pub fn run(options: &InfoOptions) -> Result<(), String> {
    let file = GgufFile::open(&options.model_path)
        .map_err(|error| format!("{}: {error}", options.model_path.display()))?;

    println!("{}", options.model_path.display());
    println!(
        "  GGUF version {}, {} metadata keys, {} tensors, {} {}",
        file.version,
        file.metadata.len(),
        file.tensors.len(),
        match file.parts.len() {
            1 => "file".to_owned(),
            count => format!("{count} files of"),
        },
        format_bytes(file.file_length())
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
        if config.is_device_architecture() {
            String::new()
        } else if config.is_host_architecture() {
            " (evaluated by the host reference only, with generate --cpu)".to_owned()
        } else {
            format!(
                " (not supported; supported: {})",
                HOST_ARCHITECTURES.join(", ")
            )
        }
    );
    println!(
        "  {} layers, width {}, feed-forward {}",
        config.layer_count,
        config.embedding_length,
        match (&config.experts, config.feed_forward_length) {
            (Some(experts), _) => format!(
                "of {} experts of {}, {} evaluated per token, and a shared expert of {}",
                experts.expert_count,
                experts.feed_forward_length,
                experts.used_count,
                experts.shared_feed_forward_length
            ),
            (None, Some(length)) => length.to_string(),
            (None, None) => "per layer".to_owned(),
        }
    );
    println!(
        "  {} query heads over {} key/value heads ({} per group), head dimension {}",
        config.head_count,
        config.kv_head_count,
        config.query_heads_per_kv_head(),
        config.key_length
    );
    if let Some(recurrent) = &config.recurrent {
        let shape = &recurrent.shape;
        println!(
            "  {} recurrent layers (Gated DeltaNet) and {} attention layers{}",
            config.recurrent_layer_count(),
            config.attention_layer_count(),
            match &recurrent.pattern {
                LayerPattern::AttentionInterval(interval) => format!(", every {interval}th"),
                LayerPattern::PerLayer(recurrent) => {
                    let attention_layers: Vec<String> = (0..recurrent.len())
                        .filter(|&layer| !recurrent[layer])
                        .map(|layer| layer.to_string())
                        .collect();
                    format!(" ({})", attention_layers.join(", "))
                }
            }
        );
        println!(
            "  recurrent layers: {} value heads over {} key heads, head dimension {}, \
             convolution over {} tokens",
            shape.value_heads, shape.key_heads, shape.head_length, shape.convolution_length
        );
    }
    if let Some(shape) = &config.hyper_connections {
        println!(
            "  {} residual streams, mixed at rank {}",
            shape.stream_count, shape.rank
        );
    }
    if let Some(shape) = &config.indexer {
        println!(
            "  attention to at most {} blocks of {} tokens, chosen by {} heads of {}",
            shape.block_count, shape.block_length, shape.head_count, shape.key_length
        );
    }
    if let Some(shape) = &config.ngram {
        println!(
            "  n-gram embedding at layer {}: {} rows of {} per token",
            shape.layer,
            shape.heads.len(),
            shape.row_length
        );
    }
    println!(
        "  context {}, vocabulary {}",
        config.context_length,
        config
            .vocabulary_size
            .map_or_else(|| "unknown".to_owned(), |size| size.to_string())
    );

    if config.is_device_architecture() && config.device_context_length() < config.context_length {
        println!(
            "  on the device at most {} tokens (sparse attention over more is not yet evaluated there)",
            config.device_context_length()
        );
    }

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
    if config.recurrent.is_some() {
        println!(
            "  recurrent state {}, read and written with {} of traffic per generated token",
            format_bytes(footprint.recurrent_state_bytes),
            format_bytes(footprint.recurrent_state_traffic_per_token)
        );
    }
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
