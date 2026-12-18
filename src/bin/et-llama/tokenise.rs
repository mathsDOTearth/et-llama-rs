//! `et-llama tokenise`: prints the tokens of a text.

use std::path::PathBuf;

use et_llama::gguf::GgufFile;
use et_llama::tokeniser::Tokeniser;

pub const USAGE: &str = "\
usage: et-llama tokenise <model.gguf> <text> [options]

Encodes the text with the model's tokeniser and prints each token.

options:
  --no-special     do not add beginning- or end-of-sequence tokens
  --parse-special  recognise control tokens, such as <|im_start|>, in the text";

pub struct TokeniseOptions {
    model_path: PathBuf,
    text: String,
    add_special: bool,
    parse_special: bool,
}

/// Parses the arguments that follow the command name.
pub fn parse_arguments(arguments: &[String]) -> Result<TokeniseOptions, String> {
    let mut model_path = None;
    let mut text = None;
    let mut add_special = true;
    let mut parse_special = false;
    for argument in arguments {
        match argument.as_str() {
            "--no-special" => add_special = false,
            "--parse-special" => parse_special = true,
            option if option.starts_with("--") => return Err(format!("unknown option {option}")),
            path if model_path.is_none() => model_path = Some(PathBuf::from(path)),
            value if text.is_none() => text = Some(value.to_owned()),
            extra => return Err(format!("unexpected argument {extra:?}")),
        }
    }
    Ok(TokeniseOptions {
        model_path: model_path.ok_or("no model file given")?,
        text: text.ok_or("no text given")?,
        add_special,
        parse_special,
    })
}

pub fn run(options: &TokeniseOptions) -> Result<(), String> {
    let file = GgufFile::open(&options.model_path)
        .map_err(|error| format!("{}: {error}", options.model_path.display()))?;
    let tokeniser = Tokeniser::from_gguf(&file).map_err(|error| error.to_string())?;
    let tokens = tokeniser.encode(&options.text, options.add_special, options.parse_special);
    for &token in &tokens {
        let piece = String::from_utf8_lossy(&tokeniser.token_bytes(token, true)).into_owned();
        println!("{token:>8} {piece:?}");
    }
    println!("{} tokens", tokens.len());
    Ok(())
}
