//! The tools in ADK-Rust's own runs: an `LlmAgent` run by a `Runner`, its tools the four (as one toolset, or each
//! beside the app's own `FunctionTool`), on a scripted model on 127.0.0.1 that calls each tool in one turn and answers
//! in the next, plain and streamed, through ADK-Rust's OpenAI-compatible client (Chat Completions, as its OpenAI,
//! DeepSeek, Groq and OpenRouter ones), and its Ollama client (`tests/gemini.rs` its Gemini one, from ADK-Rust 2.3). What reaches the model is checked: the
//! tools' declarations, each call's answer or the words of its failure, and the `on_tool_error` callback that saw
//! which failed. On a stub of the API; `DATACIRCLE_LIVE=1` runs the agent on the API itself too.

mod common;

use std::sync::{Arc, Mutex};

use adk_rust::StreamingMode;
use adk_rust::model::{OllamaConfig, OllamaModel};
use adk_rust::prelude::*;
use common::agent::*;
use serde_json::Value;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn openai_compatible() {
    let api = stub_api().await;
    for mode in MODES {
        for toolset in [true, false] {
            let requests = Arc::new(Mutex::new(Vec::new()));
            let model = chat_model(Arc::clone(&requests)).await;
            let client = OpenAIClient::new(OpenAIConfig::compatible("scripted", format!("{model}/v1"), "scripted"))
                .expect("a client");
            let seen = Seen::default();
            let events = turn(advisor(Arc::new(client), &api, toolset, &seen), mode).await;
            check_run(&events, &seen);
            check_model(&requests.lock().unwrap(), chat_declarations);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ollama() {
    let api = stub_api().await;
    for mode in MODES {
        for toolset in [true, false] {
            let requests = Arc::new(Mutex::new(Vec::new()));
            let model = ollama_model(Arc::clone(&requests)).await;
            let client = OllamaModel::new(OllamaConfig::with_host(model, "scripted")).expect("a client");
            let seen = Seen::default();
            let events = turn(advisor(Arc::new(client), &api, toolset, &seen), mode).await;
            check_run(&events, &seen);
            check_model(&requests.lock().unwrap(), chat_declarations);
        }
    }
}

/// The scripted model's turn on the API itself: each tool's live answer as the agent gave it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live() {
    if std::env::var("DATACIRCLE_LIVE").as_deref() != Ok("1") {
        return;
    }
    let requests = Arc::new(Mutex::new(Vec::new()));
    let model = chat_model(Arc::clone(&requests)).await;
    let client =
        OpenAIClient::new(OpenAIConfig::compatible("scripted", format!("{model}/v1"), "scripted")).expect("a client");
    let seen = Seen::default();
    let events = turn(
        advisor(Arc::new(client), adk_rust_datacircle::BASE_URL, true, &seen),
        StreamingMode::SSE,
    )
    .await;
    let responses: Vec<(String, Value)> = parts(&events)
        .filter_map(|part| match part {
            Part::FunctionResponse { function_response, .. } => {
                Some((function_response.name.clone(), function_response.response.clone()))
            }
            _ => None,
        })
        .collect();
    let first = |name: &str| {
        responses
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, r)| r.clone())
            .unwrap()
    };
    assert!(first("datacircle_list_apis")["total"].as_u64().unwrap() >= 1);
    let best = first("datacircle_best_plans");
    assert!(best["plans"][0]["perThousand"].is_number(), "{best}");
    assert!(first("datacircle_search_plans")["plans"][0]["provider"] == "Bright Data");
    assert!(
        first("datacircle_provider")["about"]
            .as_str()
            .unwrap()
            .starts_with("Bright Data has plans on")
    );
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1, "only the slug nope fails: {seen:?}");
    println!(
        "live agent: best email finder {} at ${}",
        best["plans"][0]["provider"], best["plans"][0]["perThousand"]
    );
}
