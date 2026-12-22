//! Text front end for voxatelier.
//!
//! Everything that happens to text before it reaches a model: tokenizing,
//! language lookup, voice-design keywords, duration estimates, and splitting
//! long text into chunks.

pub mod chunk;
pub mod duration;
pub mod lang;
mod lang_table;
pub mod prompt;
pub mod tokenizer;
pub mod voice_design;

pub use tokenizer::Tokenizer;
