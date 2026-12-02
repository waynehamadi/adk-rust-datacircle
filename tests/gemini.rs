//! The scripted turn of `tests/agent.rs` through ADK-Rust's Gemini client, on its streamGenerateContent (and its
//! generateContent, which ADK-Rust 3 calls when the run's mode is None): the
//! declarations as it writes them (`parametersJsonSchema` or `parameters`), and the tools' answers as `functionResponse`
//! parts. Its base URL takes ADK-Rust 2.3.

mod common;

use std::sync::{Arc, Mutex};

use adk_rust::model::GeminiModel;
use common::agent::*;
use common::{Request, serve};
use serde_json::{Value, json};

/// The same model on Gemini's streamGenerateContent, and its generateContent in one answer.
async fn gemini_model(requests: Arc<Mutex<Vec<Value>>>) -> String {
    serve(move |request: Request| {
        let requests = Arc::clone(&requests);
        async move {
            let path = request.path().to_owned();
            let body = request.json();
            requests.lock().unwrap().push(body.clone());
            let answered = body["contents"]
                .as_array()
                .into_iter()
                .flatten()
                .flat_map(|content| content["parts"].as_array().into_iter().flatten())
                .any(|part| part.get("functionResponse").is_some());
            let streamed = path.ends_with(":streamGenerateContent");
            assert!(streamed || path.ends_with(":generateContent"), "{path}");
            let candidate = |parts: Vec<Value>, last: bool| {
                let mut candidate = json!({"content": {"role": "model", "parts": parts}, "index": 0});
                if last {
                    candidate["finishReason"] = json!("STOP");
                }
                json!({"candidates": [candidate], "modelVersion": "scripted"})
            };
            if !streamed {
                let parts: Vec<Value> = if answered {
                    vec![json!({"text": ANSWER})]
                } else {
                    calls()
                        .into_iter()
                        .map(|(name, args)| json!({"functionCall": {"name": name, "args": args}}))
                        .collect()
                };
                return common::Answer::json(200, candidate(parts, true).to_string());
            }
            let chunks: Vec<Value> = if answered {
                let words: Vec<&str> = ANSWER.split_inclusive(' ').collect();
                words
                    .iter()
                    .enumerate()
                    .map(|(i, word)| candidate(vec![json!({"text": word})], i + 1 == words.len()))
                    .collect()
            } else {
                vec![candidate(
                    calls()
                        .into_iter()
                        .map(|(name, args)| json!({"functionCall": {"name": name, "args": args}}))
                        .collect(),
                    true,
                )]
            };
            sse(chunks, false)
        }
    })
    .await
}

fn gemini_declarations(request: &Value) -> Vec<(String, Value)> {
    request["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .flat_map(|tool| tool["functionDeclarations"].as_array().into_iter().flatten())
        .map(|declaration| {
            let schema = declaration
                .get("parametersJsonSchema")
                .or_else(|| declaration.get("parameters"))
                .cloned()
                .unwrap_or_default();
            (declaration["name"].as_str().unwrap().to_owned(), schema)
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gemini() {
    let api = stub_api().await;
    for mode in MODES {
        for toolset in [true, false] {
            let requests = Arc::new(Mutex::new(Vec::new()));
            let model = gemini_model(Arc::clone(&requests)).await;
            let client = GeminiModel::new_with_base_url("scripted", "gemini-3.7-flash", format!("{model}/v1beta/"))
                .expect("a client");
            let seen = Seen::default();
            let events = turn(advisor(Arc::new(client), &api, toolset, &seen), mode).await;
            check_run(&events, &seen);
            check_model(&requests.lock().unwrap(), gemini_declarations);
        }
    }
}
