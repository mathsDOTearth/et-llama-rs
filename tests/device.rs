//! Tests of evaluation on the device against the host reference, with real
//! model files and an ET-SoC-1.
//!
//! Each test reads its inputs from environment variables and passes without
//! checking anything when a variable is unset:
//!
//! - `ET_LLAMA_QWEN2`: `qwen2.5-0.5b-instruct-q8_0.gguf`, or a Q4_K_M file
//!   such as `qwen2.5-1.5b-instruct-q4_k_m.gguf`, whose Q4_K and Q6_K
//!   products are then checked;
//! - `ET_LLAMA_QWEN35`: `Qwen3.5-0.8B-Q8_0.gguf`, whose Gated DeltaNet and
//!   gated-attention layers are then checked;
//! - `ET_LLAMA_QWEN35_4B`: `Qwen3.5-4B-Q8_0.gguf`, whose value heads share key
//!   heads in pairs;
//! - `ET_LLAMA_QWEN36`: `Qwen3.6-35B-A3B-Q4_K_M.gguf`, whose mixtures of
//!   experts are then checked (20.2 GB of device memory);
//! - `ET_LLAMA_QWEN4`: `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, the first
//!   of three parts, whose residual streams, n-gram embedding and sparse
//!   attention are then checked (20.9 GB of device memory);
//! - `ET_LLAMA_DECODE_KERNEL`: the `decode-rs` image of et-llm-k-rs, built
//!   with `cargo build --release` in `et-llm-k-rs`;
//! - `ET_LLAMA_DEVICE`: the device index (default 0).
//!
//! ```text
//! ET_LLAMA_QWEN2=~/models/qwen2.5-0.5b-instruct-q8_0.gguf \
//! ET_LLAMA_QWEN35=~/models/Qwen3.5-0.8B-Q8_0.gguf \
//! ET_LLAMA_QWEN35_4B=~/models/Qwen3.5-4B-Q8_0.gguf \
//! ET_LLAMA_QWEN36=~/models/Qwen3.6-35B-A3B-Q4_K_M.gguf \
//! ET_LLAMA_QWEN4=~/models/Qwen4-35B-A3B-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
//! ET_LLAMA_DECODE_KERNEL=../et-rs/et-llm-k-rs/target/riscv64imac-unknown-none-elf/release/decode-rs \
//!     cargo test --release --test device -- --nocapture --test-threads 1
//! ```

use std::path::PathBuf;

use et_llama::device::{DeviceCapacity, DeviceModel, MatrixStorage};
use et_llama::reference::{ReferenceModel, WeightRounding, greedy};
use et_llama::tokeniser::{TokenId, Tokeniser};
use et_llama::weights::ModelWeights;
use et_llm::decode::{DecodeOperator, KvCacheFormat};
use et_llm::decoder::DecodeSchedule;
use et_soc1::Device;

/// Value of the environment variable `variable`, if set.
fn variable(variable: &str) -> Option<PathBuf> {
    match std::env::var_os(variable) {
        Some(value) => Some(PathBuf::from(value)),
        None => {
            eprintln!("{variable} is not set; test skipped");
            None
        }
    }
}

fn load(path: &PathBuf, rounding: WeightRounding) -> (ReferenceModel, Tokeniser) {
    let weights = ModelWeights::open(path).expect("model opens");
    let tokeniser = Tokeniser::from_gguf(weights.gguf()).expect("tokeniser loads");
    let model = ReferenceModel::load(weights)
        .expect("model loads")
        .with_weight_rounding(rounding);
    (model, tokeniser)
}

/// The greedy continuation by the host reference with f16 weights is the
/// continuation with exact weights.
#[test]
fn qwen2_reference_with_f16_weights_generates() {
    let Some(path) = variable("ET_LLAMA_QWEN2") else {
        return;
    };
    let (model, tokeniser) = load(&path, WeightRounding::F16);
    let prompt = tokeniser.encode("The capital of France is", true, false);
    let mut session = model.session(prompt.len() + 8);
    let (last, earlier) = prompt.split_last().unwrap();
    for &token in earlier {
        session.evaluate(token).unwrap();
    }
    let mut next = greedy(session.evaluate_with_logits(*last).unwrap());
    let mut generated = Vec::new();
    while generated.len() < 8 && !tokeniser.vocabulary().is_end_of_generation(next) {
        generated.push(next);
        next = greedy(session.evaluate_with_logits(next).unwrap());
    }
    let text = tokeniser.decode(&generated);
    assert!(text.starts_with(" Paris."), "{text:?}");
}

/// Placement of a model on the device, with the schedules under which it is
/// then evaluated.
struct Configuration {
    storage: MatrixStorage,
    cache_format: KvCacheFormat,
    schedules: &'static [DecodeSchedule],
}

/// Tokens of one step of the evaluation in batches.
const PROMPT_BATCH: usize = 32;

const QUANTISED: Configuration = Configuration {
    storage: MatrixStorage::QuantisedWherePossible,
    cache_format: KvCacheFormat::F32,
    schedules: &[DecodeSchedule::Program, DecodeSchedule::Launches],
};

/// Each kind of weight storage and of cache.
const EVERY_CONFIGURATION: &[Configuration] = &[
    QUANTISED,
    Configuration {
        storage: MatrixStorage::F16,
        cache_format: KvCacheFormat::F32,
        schedules: &[DecodeSchedule::Program],
    },
    Configuration {
        storage: MatrixStorage::QuantisedWherePossible,
        cache_format: KvCacheFormat::F16,
        schedules: &[DecodeSchedule::Program],
    },
];

/// A prompt and the beginning of its greedy continuation.
struct Continuation {
    prompt: &'static str,
    text: &'static str,
    /// Greatest number of blocks chosen by the indexer of sparse attention,
    /// in place of that of the model file.
    attended_blocks: Option<u64>,
}

#[test]
fn qwen2_device_agrees_with_reference() {
    device_agrees_with_reference(
        "ET_LLAMA_QWEN2",
        &Continuation {
            prompt: "The capital of France is",
            text: " Paris.",
            attended_blocks: None,
        },
        EVERY_CONFIGURATION,
    );
}

#[test]
fn qwen35_device_agrees_with_reference() {
    device_agrees_with_reference(
        "ET_LLAMA_QWEN35",
        &Continuation {
            prompt: "The Fibonacci sequence begins 0, 1, 1, 2, 3, 5,",
            text: " 8, 13, 21",
            attended_blocks: None,
        },
        EVERY_CONFIGURATION,
    );
}

/// Two value heads share each key head, as in Qwen 4.
#[test]
fn qwen35_4b_device_agrees_with_reference() {
    device_agrees_with_reference(
        "ET_LLAMA_QWEN35_4B",
        &Continuation {
            prompt: "The Fibonacci sequence begins 0, 1, 1, 2, 3, 5,",
            text: " 8, 13, 21",
            attended_blocks: None,
        },
        EVERY_CONFIGURATION,
    );
}

/// The mixture of experts, with the quantised weights and an f32 cache only.
///
/// The allocator of the device does not free, and two copies of the weights
/// exceed its memory, as does one in f16. With an f16 cache the rounding of
/// the cache would moreover decide the choice between experts of nearly equal
/// logit. On this sequence the host reference, its products perturbed so that
/// its logits change as much as those of the device differ, chose another
/// expert in two of three runs with an f16 cache (smallest margin 1.4e-5),
/// which changed a logit by 0.52 but no greedy choice, and in none with an
/// f32 cache (smallest margin 1.1e-4), whose logits changed by 2.4e-5.
#[test]
fn qwen36_device_agrees_with_reference() {
    device_agrees_with_reference(
        "ET_LLAMA_QWEN36",
        &Continuation {
            prompt: "The Fibonacci sequence begins 0, 1, 1, 2, 3, 5,",
            text: " 8, 13, 21",
            attended_blocks: None,
        },
        &[QUANTISED],
    );
}

/// Residual streams, the n-gram embedding and sparse attention within the
/// context in which it reads every earlier token, in the configuration of
/// [`qwen36_device_agrees_with_reference`] and for the same reasons.
#[test]
fn qwen4_device_agrees_with_reference() {
    device_agrees_with_reference(
        "ET_LLAMA_QWEN4",
        &Continuation {
            prompt: "The Fibonacci sequence begins 0, 1, 1, 2, 3, 5,",
            text: " 8, 13, 21",
            attended_blocks: None,
        },
        &[QUANTISED],
    );
}

/// Sparse attention to 4 blocks of 4 positions in place of 512, so that the
/// indexer determines the result from the twentieth token on. The text is
/// that of the host reference under the same limit.
#[test]
fn qwen4_sparse_attention_agrees_with_reference() {
    device_agrees_with_reference(
        "ET_LLAMA_QWEN4",
        &Continuation {
            prompt: "The Fibonacci sequence begins 0, 1, 1, 2, 3, 5,",
            text: " 8, 13, 21, 34, 55, 89",
            attended_blocks: Some(4),
        },
        &[QUANTISED],
    );
}

/// The device and the host reference, with the weights and the key/value
/// cache rounded as the device holds them, evaluate the same tokens in each
/// of `configurations`; their logits must agree closely and their greedy
/// choices must agree wherever the host's choice is not a near tie. A second
/// schedule evaluates a second sequence on the same model, which must not
/// depend on the recurrent state left by the first.
fn device_agrees_with_reference(
    model_variable: &str,
    continuation: &Continuation,
    configurations: &[Configuration],
) {
    let (Some(model_path), Some(kernel_path)) =
        (variable(model_variable), variable("ET_LLAMA_DECODE_KERNEL"))
    else {
        return;
    };
    let device_index = std::env::var("ET_LLAMA_DEVICE").ok().map_or(0, |index| {
        index.parse().expect("ET_LLAMA_DEVICE is an index")
    });
    let device = Device::open(device_index).expect("device opens");
    let kernel = device
        .load_kernel(&std::fs::read(&kernel_path).expect("kernel image reads"))
        .expect("kernel loads");
    let n_shires = device
        .topology()
        .expect("topology")
        .shire_mask
        .trailing_ones()
        .min(63);

    let generate_count = 24;
    for &Configuration {
        storage,
        cache_format,
        schedules,
    } in configurations
    {
        let rounding = match storage {
            MatrixStorage::QuantisedWherePossible => WeightRounding::F16ExceptQuantised,
            MatrixStorage::F16 => WeightRounding::F16,
        };
        let (model, tokeniser) = load(&model_path, rounding);
        let mut model = model.with_cache_format(cache_format);
        if let Some(block_count) = continuation.attended_blocks {
            model = model.with_attended_blocks(block_count);
        }
        let prompt = tokeniser.encode(continuation.prompt, true, false);
        let capacity = prompt.len() + generate_count;
        let mut on_device = DeviceModel::upload(
            &model,
            &device,
            &kernel,
            n_shires,
            DeviceCapacity::new(capacity, PROMPT_BATCH),
            storage,
        )
        .expect("upload");
        eprintln!(
            "{storage:?}, {cache_format:?} cache: {} of {} weight bytes quantised, {} cache bytes, \
             {} recurrent-state bytes",
            on_device.quantised_bytes(),
            on_device.weight_bytes(),
            on_device.cache_bytes(),
            on_device.recurrent_state_bytes()
        );
        assert_eq!(
            on_device.indexer_state_bytes() > 0,
            continuation.attended_blocks.is_some(),
            "the indexers are placed only when they are effective"
        );
        if storage == MatrixStorage::QuantisedWherePossible {
            assert!(
                on_device.quantised_bytes() > 0,
                "the quantised model kept no quantised matrix"
            );
        }
        check_schedules(
            &model,
            &tokeniser,
            &mut on_device,
            &prompt,
            continuation.text,
            generate_count,
            schedules,
        );
        check_saved_state(&mut on_device, &prompt);
        check_batches(&model, &mut on_device, &prompt);
    }
}

/// Evaluates `prompt` on `on_device` in batches: the logits that follow must
/// agree with those of the host reference, and be repeated exactly from a
/// state saved between two batches.
fn check_batches<Tr: et_soc1::transport::Transport>(
    model: &ReferenceModel,
    on_device: &mut DeviceModel<'_, Tr>,
    prompt: &[TokenId],
) {
    let (last, earlier) = prompt.split_last().unwrap();
    let mut on_host = model.session(prompt.len());
    for &token in earlier {
        on_host.evaluate(token).unwrap();
    }
    let host_logits = on_host.evaluate_with_logits(*last).unwrap();

    on_device.set_schedule(DecodeSchedule::Program);
    let mut timed = |batch_length: usize| {
        on_device.reset();
        let start = std::time::Instant::now();
        let mut batches = prompt.chunks(batch_length).peekable();
        while let Some(batch) = batches.next() {
            if batches.peek().is_none() {
                let logits = on_device.evaluate_batch_with_logits(batch).unwrap();
                return (logits.to_vec(), start.elapsed());
            }
            on_device.evaluate_batch(batch).unwrap();
        }
        unreachable!("the prompt is not empty")
    };
    let (_, single_time) = timed(1);
    let (device_logits, batch_time) = timed(PROMPT_BATCH);
    let difference = device_logits
        .iter()
        .zip(host_logits)
        .map(|(device, host)| (device - host).abs())
        .fold(
            0.0_f32,
            |largest, x| if x.is_nan() { x } else { largest.max(x) },
        );
    eprintln!(
        "batches of {PROMPT_BATCH}: {} tokens in {batch_time:?}, one at a time in \
         {single_time:?}; largest logit difference {difference:.4}",
        prompt.len()
    );
    assert_eq!(greedy(&device_logits), greedy(host_logits));
    assert!(difference.is_finite());

    let (beginning, remainder) = prompt.split_at(prompt.len() / 2);
    on_device.reset();
    on_device.evaluate_batch(beginning).unwrap();
    on_device.save().unwrap();
    let first = on_device
        .evaluate_batch_with_logits(remainder)
        .unwrap()
        .to_vec();
    on_device.restore().unwrap();
    let second = on_device.evaluate_batch_with_logits(remainder).unwrap();
    assert!(first == second, "the logits differ after the restoration");
}

/// Evaluates `prompt` on `on_device`, and its latter part again from a state
/// saved within it; the logits must be the same.
fn check_saved_state<Tr: et_soc1::transport::Transport>(
    on_device: &mut DeviceModel<'_, Tr>,
    prompt: &[TokenId],
) {
    // An odd position lies within a block of the indexer.
    let saved_position = (prompt.len() / 2) | 1;
    let (beginning, remainder) = prompt.split_at(saved_position);
    on_device.reset();
    for &token in beginning {
        on_device.evaluate(token).unwrap();
    }
    let start = std::time::Instant::now();
    on_device.save().unwrap();
    let save_time = start.elapsed();
    let evaluate_remainder = |on_device: &mut DeviceModel<'_, Tr>| -> Vec<Vec<f32>> {
        remainder
            .iter()
            .map(|&token| on_device.evaluate_with_logits(token).unwrap().to_vec())
            .collect()
    };
    let first = evaluate_remainder(on_device);
    let start = std::time::Instant::now();
    on_device.restore().unwrap();
    let restore_time = start.elapsed();
    assert_eq!(on_device.position(), saved_position);
    let second = evaluate_remainder(on_device);
    assert!(first == second, "the logits differ after the restoration");
    eprintln!(
        "state saved in {save_time:?} and restored in {restore_time:?} at position \
         {saved_position}; {} evaluations repeated exactly",
        remainder.len()
    );
}

/// Runs [`check_agreement`] under each of `schedules`, and checks the launch
/// counts of each.
fn check_schedules<Tr: et_soc1::transport::Transport>(
    model: &ReferenceModel,
    tokeniser: &Tokeniser,
    on_device: &mut DeviceModel<'_, Tr>,
    prompt: &[TokenId],
    expected_text: &str,
    generate_count: usize,
    schedules: &[DecodeSchedule],
) {
    for &schedule in schedules {
        eprintln!("schedule {schedule:?}");
        on_device.reset();
        on_device.set_schedule(schedule);
        on_device.clear_profile().expect("profile clears");
        check_agreement(
            model,
            tokeniser,
            on_device,
            prompt,
            expected_text,
            generate_count,
        );
        // Under the program schedule each position is one launch.
        let profile = on_device.profile().expect("profile reads");
        let programs = profile.total(DecodeOperator::Program).launches;
        match schedule {
            DecodeSchedule::Program => {
                assert_eq!(profile.launches(), on_device.position() as u64);
                assert_eq!(programs, on_device.position() as u64);
            }
            DecodeSchedule::Launches => {
                assert_eq!(programs, 0);
                assert_eq!(profile.phases(), 0);
            }
        }
    }
}

/// Evaluates `prompt` and `generate_count` greedy tokens on `on_device` and
/// on a new host session, and checks their agreement.
fn check_agreement<Tr: et_soc1::transport::Transport>(
    model: &ReferenceModel,
    tokeniser: &Tokeniser,
    on_device: &mut DeviceModel<'_, Tr>,
    prompt: &[TokenId],
    expected_text: &str,
    generate_count: usize,
) {
    let mut on_host = model.session(prompt.len() + generate_count);

    // The device's choices drive the sequence.
    let (last, earlier) = prompt.split_last().unwrap();
    for &token in earlier {
        on_device.evaluate(token).unwrap();
        on_host.evaluate(token).unwrap();
    }
    let mut token = *last;
    let mut generated: Vec<TokenId> = Vec::new();
    let mut largest_difference = 0.0_f32;
    for step in 0..generate_count {
        let device_logits = on_device.evaluate_with_logits(token).unwrap().to_vec();
        let host_logits = on_host.evaluate_with_logits(token).unwrap();
        assert!(
            device_logits.iter().all(|logit| logit.is_finite()),
            "step {step}: the device produced a logit that is not finite"
        );
        let difference = device_logits
            .iter()
            .zip(host_logits)
            .map(|(device, host)| (device - host).abs())
            .fold(0.0, f32::max);
        largest_difference = largest_difference.max(difference);
        let device_choice = greedy(&device_logits);
        let host_choice = greedy(host_logits);
        if device_choice != host_choice {
            let margin = host_logits[host_choice as usize] - host_logits[device_choice as usize];
            assert!(
                margin < 0.05,
                "step {step}: device chose {device_choice}, host chose {host_choice} with a \
                 margin of {margin}"
            );
            eprintln!(
                "step {step}: near tie (margin {margin}): device {device_choice}, host {host_choice}"
            );
        }
        generated.push(device_choice);
        token = device_choice;
    }
    let text = tokeniser.decode(&generated);
    eprintln!("device continuation: {text:?}");
    eprintln!("largest logit difference: {largest_difference}");
    let routing_margin = on_host.smallest_routing_margin();
    if routing_margin.is_finite() {
        eprintln!("smallest routing margin: {routing_margin}");
    }
    let selection_margin = on_host.smallest_selection_margin();
    if selection_margin.is_finite() {
        eprintln!("smallest selection margin: {selection_margin}");
    }
    let profile = on_device.profile().expect("profile reads");
    eprintln!(
        "device: {} launches, {} cycles, {} program phases over {} positions",
        profile.launches(),
        profile.cycles(),
        profile.phases(),
        on_device.position()
    );
    assert!(text.starts_with(expected_text), "{text:?}");
    // The host and the device compute each key and value in f32 in different
    // orders of accumulation, with relative differences of about 1e-6. With
    // an f16 cache an element within that distance of a rounding boundary is
    // rounded to adjacent f16 values by the two (a relative difference of
    // up to 2^-11), so the logits agree less closely than with an f32 cache,
    // although both apply the same rounding. Qwen2.5 0.5B Q8_0 measured
    // 2.9e-5 with an f32 cache and 1.2e-2 with an f16 cache, Qwen3.5 0.8B
    // Q8_0 1.9e-5 and 1.1e-3.
    let tolerance = match model.cache_format() {
        KvCacheFormat::F32 => 0.01,
        KvCacheFormat::F16 => 0.03,
        other => panic!("no tolerance is established for the cache format {other:?}"),
    };
    assert!(
        largest_difference < tolerance,
        "largest logit difference {largest_difference} (tolerance {tolerance} with an {:?} cache)",
        model.cache_format()
    );
}
