//! `et-llama`: demonstration programme for et-llama-rs.
//!
//! ```text
//! et-llama info <model.gguf> [--context <tokens>] [--device <index>]
//!                            [--metadata] [--tensors]
//! et-llama tokenise <model.gguf> <text> [--no-special] [--parse-special]
//! et-llama generate <model.gguf> [--prompt <text>] [--tokens <count>]
//!                                [--context <tokens>] [--parse-special]
//!                                [--show-tokens]
//!                                [--kernel <path>] [--device <index>]
//!                                [--shires <count>] [--compare]
//!                                [--cpu [--f16-weights]]
//! ```
//!
//! `info` assesses a model against the device; `tokenise` prints the tokens
//! of a text; `generate` continues a prompt by greedy decoding, on the device
//! or, with `--cpu`, on the host.

mod generate;
mod info;
mod tokenise;

use std::process::ExitCode;

const USAGE: &str = "\
usage: et-llama <command> <model.gguf> [arguments]

commands:
  info      summarise a model and assess it against the ET-SoC-1
  tokenise  print the tokens of a text
  generate  continue a prompt by greedy decoding

Run et-llama <command> --help for the options of a command.";

/// Reports a usage error and returns the exit status for one.
fn usage_error(message: &str, usage: &str) -> ExitCode {
    eprintln!("et-llama: {message}\n\n{usage}");
    ExitCode::from(2)
}

/// Converts the result of a command into an exit status.
fn finish(result: Result<(), String>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("et-llama: {message}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let wants_help = arguments
        .iter()
        .any(|argument| argument == "--help" || argument == "-h");
    let Some((command, command_arguments)) = arguments.split_first() else {
        return usage_error("no command given", USAGE);
    };
    match command.as_str() {
        "info" if wants_help => println!("{}", info::USAGE),
        "info" => {
            return match info::parse_arguments(command_arguments) {
                Ok(options) => finish(info::run(&options)),
                Err(message) => usage_error(&message, info::USAGE),
            };
        }
        "tokenise" | "tokenize" if wants_help => println!("{}", tokenise::USAGE),
        "tokenise" | "tokenize" => {
            return match tokenise::parse_arguments(command_arguments) {
                Ok(options) => finish(tokenise::run(&options)),
                Err(message) => usage_error(&message, tokenise::USAGE),
            };
        }
        "generate" if wants_help => println!("{}", generate::USAGE),
        "generate" => {
            return match generate::parse_arguments(command_arguments) {
                Ok(options) => finish(generate::run(&options)),
                Err(message) => usage_error(&message, generate::USAGE),
            };
        }
        "--help" | "-h" | "help" => println!("{USAGE}"),
        other => return usage_error(&format!("unknown command {other:?}"), USAGE),
    }
    ExitCode::SUCCESS
}
