//! The four tools in ADK-Rust's `CodeActAgent` on Monty, its Python runtime: a scripted model on Chat Completions
//! writes one Python script that calls each tool by `call_tool("datacircle_...", {...})`, catches the raise of an API's
//! slug no API has and returns a final result. The tools as one toolset and each beside the app's own, the model
//! plain and streamed. On a stub of the API; `DATACIRCLE_LIVE=1` on the API itself too.

#[path = "../../../tests/common/mod.rs"]
mod common;

use std::sync::{Arc, Mutex};

use adk_rust::agent::codeact::CodeActAgent;
use adk_rust::codeact_monty::MontyRuntime;
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_rust::{SessionId, StreamingMode, UserId};
use adk_rust_datacircle::Datacircle;
use common::agent::{MODES, local_time, sse, stub_api};
use common::{Answer, Request, serve};
use serde_json::{Value, json};

/// The script the model writes: each tool once, a failure caught, the answers in its final result.
const SCRIPT: &str = r#"apis = call_tool("datacircle_list_apis", {"query": "email finder", "limit": 3})
slug = apis["apis"][0]["slug"]
best = call_tool("datacircle_best_plans", {"slug": slug, "limit": 2})
cheapest = call_tool("datacircle_search_plans", {"query": "bright data", "sort": "price", "limit": 2})
bright = call_tool("datacircle_provider", {"slug": "Bright Data", "limit": 2})
time = call_tool("local_time", {"city": "Paris"})
try:
    call_tool("datacircle_best_plans", {"slug": "nope"})
    unknown = "answered"
except Exception as error:
    unknown = str(error)
{"type": "final_result", "value": {"slug": slug, "best": best["plans"][0]["provider"], "cheapest": cheapest["plans"][0]["provider"], "about": bright["about"], "plans": bright["apis"][0]["plans"], "time": time["time"], "unknown": unknown}}"#;

/// A scripted model on Chat Completions that answers [`SCRIPT`] in a python block, streamed when asked. Its requests
/// go to `requests`.
async fn script_model(requests: Arc<Mutex<Vec<Value>>>) -> String {
    serve(move |request: Request| {
        let requests = Arc::clone(&requests);
        async move {
            assert_eq!(request.path(), "/v1/chat/completions");
            let body = request.json();
            requests.lock().unwrap().push(body.clone());
            let text = format!("```python\n{SCRIPT}\n```");
            if body["stream"] == true {
                let chunk = |delta: Value, finish: Option<&str>| {
                    json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "scripted", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
                };
                let mut events: Vec<Value> = text
                    .split_inclusive('\n')
                    .map(|line| chunk(json!({"role": "assistant", "content": line}), None))
                    .collect();
                events.push(chunk(json!({}), Some("stop")));
                sse(events, true)
            } else {
                Answer::json(
                    200,
                    json!({"id": "c", "object": "chat.completion", "created": 1, "model": "scripted", "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}).to_string(),
                )
            }
        }
    })
    .await
}

/// A CodeActAgent on Monty whose tools are the four of a [`Datacircle`] on `api` and the app's own: as one toolset, or
/// each.
fn coder(model: Arc<dyn Llm>, api: &str, toolset: bool) -> CodeActAgent {
    let datacircle = Datacircle::builder().base_url(api).build();
    let mut builder = CodeActAgent::builder()
        .name("advisor")
        .model(model)
        .runtime(Arc::new(MontyRuntime::new()))
        .instruction("You help people choose GTM APIs, by writing Python.")
        .tool(local_time())
        .max_iterations(2);
    if toolset {
        builder = builder.toolset(Arc::new(datacircle.toolset()));
    } else {
        for tool in datacircle.tools() {
            builder = builder.tool(tool);
        }
    }
    builder.build().expect("an agent")
}

/// One turn of the user's through a Runner: the final result, as the agent's last text gives it.
async fn turn(agent: CodeActAgent, mode: StreamingMode) -> Value {
    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: "advisor".into(),
            user_id: "user".into(),
            session_id: Some("s1".into()),
            state: Default::default(),
        })
        .await
        .expect("a session");
    let runner = Runner::builder()
        .app_name("advisor")
        .agent(Arc::new(agent))
        .session_service(sessions)
        .run_config(RunConfig::builder().streaming_mode(mode).build())
        .build()
        .expect("a runner");
    let mut stream = runner
        .run(
            UserId::new("user").unwrap(),
            SessionId::new("s1").unwrap(),
            Content::new("user").with_text("Which email finder API is the best?"),
        )
        .await
        .expect("a run");
    let mut last = String::new();
    while let Some(event) = stream.next().await {
        let event = event.expect("an event");
        for part in event
            .llm_response
            .content
            .iter()
            .flat_map(|content| content.parts.iter())
        {
            if let Part::Text { text } = part {
                last = text.clone();
            }
        }
    }
    serde_json::from_str(&last).unwrap_or_else(|_| panic!("a final result in JSON: {last}"))
}

/// The tools' declarations as the model read them, in its prompt: each tool's call_tool line.
fn prompt(request: &Value) -> String {
    request["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|message| message["content"].as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stub() {
    let api = stub_api().await;
    for mode in MODES {
        for toolset in [true, false] {
            let requests = Arc::new(Mutex::new(Vec::new()));
            let model = script_model(Arc::clone(&requests)).await;
            let client = OpenAIClient::new(OpenAIConfig::compatible("scripted", format!("{model}/v1"), "scripted"))
                .expect("a client");
            let result = turn(coder(Arc::new(client), &api, toolset), mode).await;
            let how = format!("{mode:?}, toolset {toolset}");
            assert_eq!(result["slug"], "email-finder", "{how}: {result}");
            assert_eq!(result["best"], "Emelia", "{how}");
            assert_eq!(result["cheapest"], "Bright Data", "{how}");
            assert!(
                result["about"]
                    .as_str()
                    .unwrap()
                    .starts_with("Bright Data has plans on 1 APIs"),
                "{how}: {result}"
            );
            assert_eq!(result["plans"], 1, "{how}");
            assert_eq!(result["time"], "09:00", "{how}");
            // The raise's words: the failure's category and the tool's own words, what to send instead.
            let unknown = result["unknown"].as_str().unwrap();
            assert!(
                unknown.contains("no API has the slug nope. datacircle_list_apis gives every API's slug."),
                "{how}: {unknown}"
            );
            assert!(unknown.contains("not_found"), "{how}: {unknown}");
            let requests = requests.lock().unwrap();
            assert_eq!(requests.len(), 1, "{how}: one script, run whole");
            let prompt = prompt(&requests[0]);
            for name in adk_rust_datacircle::NAMES {
                assert!(
                    prompt.contains(&format!("call_tool(\"{name}\"")),
                    "{how}: {name} in {prompt}"
                );
            }
        }
    }
}

/// The same script on the API itself.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live() {
    if std::env::var("DATACIRCLE_LIVE").as_deref() != Ok("1") {
        return;
    }
    let requests = Arc::new(Mutex::new(Vec::new()));
    let model = script_model(Arc::clone(&requests)).await;
    let client =
        OpenAIClient::new(OpenAIConfig::compatible("scripted", format!("{model}/v1"), "scripted")).expect("a client");
    let result = turn(
        coder(Arc::new(client), adk_rust_datacircle::BASE_URL, true),
        StreamingMode::SSE,
    )
    .await;
    assert!(result["slug"].as_str().is_some_and(|slug| !slug.is_empty()), "{result}");
    assert!(result["best"].is_string(), "{result}");
    assert_eq!(result["cheapest"], "Bright Data", "{result}");
    assert!(
        result["about"]
            .as_str()
            .unwrap()
            .starts_with("Bright Data has plans on"),
        "{result}"
    );
    assert!(result["plans"].as_u64().unwrap_or(0) >= 1, "{result}");
    let unknown = result["unknown"].as_str().unwrap();
    assert!(unknown.contains("no API has the slug nope"), "{unknown}");
    println!("live: {result}");
}
