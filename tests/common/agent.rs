//! The agent tests' scripted turn: the API's stub, the calls the model makes, the agent, its run through a Runner
//! and what it gave, shared by each model client's tests.

use std::sync::{Arc, Mutex};

use super::{Answer, Request, serve};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_rust::{Event, SessionId, StreamingMode, ToolExecutionStrategy, UserId};
use adk_rust_datacircle::{Datacircle, NAMES};
use serde_json::{Value, json};

pub const ANSWER: &str = "Emelia is the best email finder API.";

/// The calls the scripted model makes in its first turn: each tool, one that fails, and the app's own.
pub fn calls() -> Vec<(&'static str, Value)> {
    vec![
        ("datacircle_list_apis", json!({"query": "email"})),
        ("datacircle_best_plans", json!({"slug": "email-finder", "limit": 2})),
        (
            "datacircle_search_plans",
            json!({"query": "bright data", "sort": "price"}),
        ),
        ("datacircle_provider", json!({"slug": "Bright Data"})),
        ("datacircle_best_plans", json!({"slug": "nope"})),
        ("local_time", json!({"city": "Paris"})),
    ]
}

pub async fn stub_api() -> String {
    serve(|request: Request| async move {
        match request.path() {
            "/apis" => Answer::json(
                200,
                r#"[{"api":"Employee email","slug":"email-finder","plans":3,"providers":2,"best":{"provider":"Emelia","score":80}}]"#,
            ),
            "/apis/email-finder/best" => Answer::json(
                200,
                r#"{"api":"Employee email","slug":"email-finder","total":3,"plans":[{"provider":"Emelia","rank":1,"score":80,"perThousand":4.99}]}"#,
            ),
            "/plans" => Answer::json(
                200,
                r#"{"total":1,"offset":0,"plans":[{"provider":"Bright Data","rank":2,"perThousand":1.5}]}"#,
            ),
            "/providers/bright-data" => Answer::json(
                200,
                r#"{"provider":"Bright Data","slug":"bright-data","apis":[{"api":"Employee email","slug":"email-finder","rank":2,"plans":[{"plan":"A","rank":2}]}]}"#,
            ),
            "/providers/nope" => Answer::json(404, r#"{"error":"no provider has the slug nope"}"#),
            _ => Answer::json(404, r#"{"error":"no API has the slug nope"}"#),
        }
    })
    .await
}

pub fn sse(events: Vec<Value>, done: bool) -> Answer {
    let mut body: String = events.iter().map(|event| format!("data: {event}\n\n")).collect();
    if done {
        body += "data: [DONE]\n\n";
    }
    Answer::status(200)
        .header("Content-Type", "text/event-stream")
        .body(body)
}

/// A scripted model on Chat Completions: each tool called in the first turn, [`ANSWER`] once it read their outputs,
/// streamed when the request asks it. Its requests go to `requests`.
pub async fn chat_model(requests: Arc<Mutex<Vec<Value>>>) -> String {
    serve(move |request: Request| {
        let requests = Arc::clone(&requests);
        async move {
            assert_eq!(request.path(), "/v1/chat/completions");
            let body = request.json();
            requests.lock().unwrap().push(body.clone());
            // ADK-Rust 2's LlmAgent streams from its model whatever its run's mode; 3's as the run's mode says.
            let streamed = body["stream"] == true;
            let answered = body["messages"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|message| message["role"] == "tool");
            let tool_calls = || -> Vec<Value> {
                calls()
                    .into_iter()
                    .enumerate()
                    .map(|(i, (name, args))| {
                        json!({"index": i, "id": format!("call_{i}"), "type": "function", "function": {"name": name, "arguments": args.to_string()}})
                    })
                    .collect()
            };
            let chunk = |delta: Value, finish: Option<&str>| {
                json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "scripted", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
            };
            if !streamed {
                        let message = match answered {
                            false => json!({"role": "assistant", "content": null, "tool_calls": tool_calls()
                                .into_iter()
                                .map(|mut call| {
                                    call.as_object_mut().unwrap().remove("index");
                                    call
                                })
                                .collect::<Vec<_>>()}),
                            true => json!({"role": "assistant", "content": ANSWER}),
                        };
                        let finish = if answered { "stop" } else { "tool_calls" };
                        return Answer::json(
                            200,
                            json!({"id": "c", "object": "chat.completion", "created": 1, "model": "scripted", "choices": [{"index": 0, "message": message, "finish_reason": finish}]}).to_string(),
                        );
                    }
            match answered {
                false => {
                    let mut events: Vec<Value> = tool_calls()
                        .into_iter()
                        .map(|call| chunk(json!({"role": "assistant", "tool_calls": [call]}), None))
                        .collect();
                    events.push(chunk(json!({}), Some("tool_calls")));
                    sse(events, true)
                }
                true => {
                    let mut events: Vec<Value> = ANSWER
                        .split_inclusive(' ')
                        .map(|word| chunk(json!({"role": "assistant", "content": word}), None))
                        .collect();
                    events.push(chunk(json!({}), Some("stop")));
                    sse(events, true)
                }
            }
        }
    })
    .await
}

/// The same model on Ollama's /api/chat, its stream one JSON object a line, else one object.
pub async fn ollama_model(requests: Arc<Mutex<Vec<Value>>>) -> String {
    serve(move |request: Request| {
        let requests = Arc::clone(&requests);
        async move {
            assert_eq!(request.path(), "/api/chat");
            let body = request.json();
            requests.lock().unwrap().push(body.clone());
            let streamed = body["stream"] == true;
            let answered = body["messages"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|message| message["role"] == "tool");
            let line = |message: Value, done: bool| {
                let mut line = json!({"model": "scripted", "created_at": "2026-11-29T00:00:00Z", "message": message, "done": done});
                if done {
                    line["done_reason"] = json!("stop");
                }
                line
            };
            let lines: Vec<Value> = if answered {
                let mut lines: Vec<Value> = ANSWER
                    .split_inclusive(' ')
                    .map(|word| line(json!({"role": "assistant", "content": word}), false))
                    .collect();
                lines.push(line(json!({"role": "assistant", "content": ""}), true));
                lines
            } else {
                let tool_calls: Vec<Value> = calls()
                    .into_iter()
                    .map(|(name, args)| json!({"function": {"name": name, "arguments": args}}))
                    .collect();
                vec![
                    line(json!({"role": "assistant", "content": "", "tool_calls": tool_calls}), false),
                    line(json!({"role": "assistant", "content": ""}), true),
                ]
            };
            if !streamed {
                // Its whole message in one object.
                let mut message = lines[0]["message"].clone();
                let text: String = lines
                    .iter()
                    .filter_map(|l| l["message"]["content"].as_str())
                    .collect();
                message["content"] = json!(text);
                return Answer::json(200, line(message, true).to_string());
            }
            let body: String = lines.iter().map(|l| format!("{l}\n")).collect();
            Answer::status(200).header("Content-Type", "application/x-ndjson").body(body)
        }
    })
    .await
}

#[derive(schemars::JsonSchema, serde::Serialize)]
pub struct LocalTimeArgs {
    /// A city
    city: String,
}

/// The app's own tool, made the way ADK-Rust's examples make one.
pub fn local_time() -> Arc<dyn Tool> {
    async fn local_time(_ctx: Arc<dyn ToolContext>, args: Value) -> Result<Value> {
        Ok(json!({"city": args["city"], "time": "09:00"}))
    }
    Arc::new(
        FunctionTool::new("local_time", "Gives the local time in a city", local_time)
            .with_parameters_schema::<LocalTimeArgs>(),
    )
}

/// What each run saw: the tools' failures `on_tool_error` was told of.
pub type Seen = Arc<Mutex<Vec<(String, String)>>>;

/// An advisor whose tools are the four of a [`Datacircle`] on `api` and the app's own: as one toolset, or each.
pub fn advisor(model: Arc<dyn Llm>, api: &str, toolset: bool, seen: &Seen) -> LlmAgent {
    let datacircle = Datacircle::builder().base_url(api).build();
    let seen = Arc::clone(seen);
    let mut builder = LlmAgentBuilder::new("advisor")
        .instruction("You help people choose GTM APIs.")
        .model(model)
        .on_tool_error(Box::new(move |_ctx, tool, _args, error| {
            let seen = Arc::clone(&seen);
            Box::pin(async move {
                seen.lock().unwrap().push((tool.name().to_owned(), error));
                Ok(None)
            })
        }));
    if toolset {
        builder = builder.toolset(Arc::new(datacircle.toolset())).tool(local_time());
    } else {
        for tool in datacircle.tools() {
            builder = builder.tool(tool);
        }
        builder = builder
            .tool(local_time())
            .tool_execution_strategy(ToolExecutionStrategy::Auto);
    }
    builder.build().expect("an agent")
}

/// One turn of the user's through a Runner: every event it gave.
pub async fn turn(agent: LlmAgent, mode: StreamingMode) -> Vec<Event> {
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
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.expect("an event"));
    }
    events
}

pub fn parts(events: &[Event]) -> impl Iterator<Item = &Part> {
    events
        .iter()
        .filter_map(|event| event.llm_response.content.as_ref())
        .flat_map(|content| content.parts.iter())
}

/// What the run gave: each tool's answer, the failure's words, the answer's text, and the failures the callback saw.
pub fn check_run(events: &[Event], seen: &Seen) {
    let responses: Vec<(&str, &Value)> = parts(events)
        .filter_map(|part| match part {
            Part::FunctionResponse { function_response, .. } => {
                Some((function_response.name.as_str(), &function_response.response))
            }
            _ => None,
        })
        .collect();
    let names: Vec<&str> = responses.iter().map(|(name, _)| *name).collect();
    for (name, _) in calls() {
        assert!(names.contains(&name), "{name} answered: {names:?}");
    }
    let of = |name: &str| -> Vec<&Value> {
        responses
            .iter()
            .filter(|(n, _)| *n == name)
            .map(|(_, response)| *response)
            .collect()
    };
    assert_eq!(of("datacircle_list_apis")[0]["apis"][0]["slug"], "email-finder");
    assert_eq!(of("datacircle_search_plans")[0]["plans"][0]["provider"], "Bright Data");
    assert!(
        of("datacircle_provider")[0]["about"]
            .as_str()
            .unwrap()
            .starts_with("Bright Data has plans on 1 APIs")
    );
    assert_eq!(of("local_time")[0]["time"], "09:00");
    let best = of("datacircle_best_plans");
    assert!(
        best.iter().any(|response| response["plans"][0]["provider"] == "Emelia"),
        "{best:?}"
    );
    let failed = best
        .iter()
        .find_map(|response| response["error"].as_str())
        .expect("the failure's words");
    // ADK-Rust 2 gives the model "tool.not_found: <words>", 3 "tool '<name>' failed: tool.not_found
    // (datacircle.not_found): <words>", a not-found's words whole (its rejections' alone, the rest redacted).
    let words = "no API has the slug nope. datacircle_list_apis gives every API's slug.";
    assert!(
        failed.starts_with(&format!("tool.not_found: {words}"))
            || failed.starts_with(&format!(
                "tool 'datacircle_best_plans' failed: tool.not_found (datacircle.not_found): {words}"
            )),
        "{failed}"
    );
    let text: String = parts(events)
        .filter_map(|part| match part {
            Part::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert!(text.contains(ANSWER), "{text}");
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1, "{seen:?}");
    assert_eq!(seen[0].0, "datacircle_best_plans");
    assert!(seen[0].1.contains("no API has the slug nope"), "{}", seen[0].1);
}

/// The tool results as the model read them in its second request, each one's text.
pub fn tool_results(second: &Value) -> Vec<String> {
    if let Some(messages) = second["messages"].as_array() {
        return messages
            .iter()
            .filter(|message| message["role"] == "tool")
            .map(|message| match &message["content"] {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            })
            .collect();
    }
    second["contents"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|content| content["parts"].as_array().into_iter().flatten())
        .filter_map(|part| part.get("functionResponse"))
        .map(|response| response["response"].to_string())
        .collect()
}

pub fn check_model(requests: &[Value], declarations: impl Fn(&Value) -> Vec<(String, Value)>) {
    assert_eq!(requests.len(), 2, "two turns");
    let tools = declarations(&requests[0]);
    let mut names: Vec<&str> = tools.iter().map(|(name, _)| name.as_str()).collect();
    names.sort_unstable();
    let mut wanted = [&NAMES[..], &["local_time"]].concat();
    wanted.sort_unstable();
    assert_eq!(names, wanted);
    for ours in Datacircle::new().tools() {
        let (_, schema) = tools.iter().find(|(name, _)| name == ours.name()).unwrap();
        let mut keys: Vec<&String> = schema["properties"]
            .as_object()
            .expect("its properties")
            .keys()
            .collect();
        let theirs = ours.parameters_schema().unwrap();
        let mut wanted: Vec<&String> = theirs["properties"].as_object().unwrap().keys().collect();
        keys.sort_unstable();
        wanted.sort_unstable();
        assert_eq!(keys, wanted, "{}", ours.name());
    }
    let results = tool_results(&requests[1]);
    assert_eq!(results.len(), calls().len(), "{results:?}");
    assert!(results.iter().any(|result| result.contains("Emelia")), "{results:?}");
    assert!(
        results.iter().any(|result| result.contains("no API has the slug nope")),
        "{results:?}"
    );
}

pub fn chat_declarations(request: &Value) -> Vec<(String, Value)> {
    request["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .map(|tool| {
            (
                tool["function"]["name"].as_str().unwrap().to_owned(),
                tool["function"]["parameters"].clone(),
            )
        })
        .collect()
}

pub const MODES: [StreamingMode; 2] = [StreamingMode::None, StreamingMode::SSE];
