//! The four tools as ADK-Rust takes them: their declarations as its model adapters read them, the toolset an
//! `LlmAgent` resolves, and each one's run, its arguments as a model sent them (a JSON object, text, null). On a stub of
//! the API on 127.0.0.1: its answers, its failures (404, 400, 429, 502, HTML, down, a timeout) and the words the model
//! reads of each. `DATACIRCLE_LIVE=1` calls the API itself too.

mod common;

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use adk_rust::prelude::*;
use adk_rust::tool::{FilteredToolset, SimpleToolContext};
use adk_rust::{ErrorCategory, ErrorComponent, ReadonlyContext};
use adk_rust_datacircle::{BestPlansArgs, Datacircle, NAMES, ProviderArgs};
use common::{Answer, Request, closed_address, serve};
use serde_json::{Value, json};

async fn stub(paths: Arc<Mutex<Vec<String>>>) -> String {
    let tries = Arc::new(AtomicUsize::new(0));
    serve(move |request: Request| {
        let (paths, tries) = (Arc::clone(&paths), Arc::clone(&tries));
        async move {
            paths.lock().unwrap().push(request.target.clone());
            let api = request.query("api").unwrap_or_default();
            let query = request.query("query").unwrap_or_default();
            match request.path() {
                "/apis" => Answer::json(
                    200,
                    r#"[{"api":"Employee profile","slug":"linkedin-profile","plans":4,"sheetPage":"s","best":null},{"api":"Employee email","slug":"email-finder","plans":3,"providers":2,"best":{"provider":"A","plan":"P","score":70.5,"perThousand":1.5}}]"#,
                ),
                "/apis/email-finder/best" => Answer::json(
                    200,
                    r#"{"api":"Employee email","slug":"email-finder","sheetPage":"s","bestPage":null,"total":3,"plans":[{"provider":"A","rank":1,"score":70.5,"perThousand":1.5,"terms":"long","website":null}]}"#,
                ),
                "/plans" if ["Bright Data", "bright-data"].contains(&api.as_str()) => {
                    Answer::json(400, r#"{"error":"api must be one of: Employee email"}"#)
                }
                "/plans" if query.contains('-') => Answer::json(200, r#"{"total":0,"offset":0,"plans":[]}"#),
                "/plans" => Answer::json(
                    200,
                    r#"{"total":1,"offset":0,"plans":[{"provider":"Bright Data","rank":2,"pay":49.99,"page":"p"}]}"#,
                ),
                // As the API answers plans=best: each API's best plan alone, and how many it has there.
                "/providers/bright-data" if request.query("plans").as_deref() == Some("best") => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","slug":"bright-data","website":null,"apis":[{"api":"Employee profile","slug":"linkedin-profile","rank":null,"planCount":1,"plans":[{"plan":"C"}]},{"api":"Employee email","slug":"email-finder","rank":4,"planCount":2,"plans":[{"plan":"A","rank":4,"score":60}]}]}"#,
                ),
                "/providers/bright-data" if request.query("plans").as_deref() == Some("none") => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","slug":"bright-data","apis":[{"api":"Employee email","rank":4,"planCount":2}]}"#,
                ),
                // An API's entry with no plans key, as plans=none gives it.
                "/providers/bare" => Answer::json(
                    200,
                    r#"{"provider":"Bare","apis":[{"api":"Employee email","rank":2,"planCount":5}]}"#,
                ),
                "/providers/bright-data" => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","slug":"bright-data","website":null,"apis":[{"api":"Employee profile","slug":"linkedin-profile","rank":null,"plans":[{"plan":"C"}]},{"api":"Employee email","slug":"email-finder","rank":4,"plans":[{"plan":"B","rank":9},{"plan":"A","rank":4,"score":60}]}]}"#,
                ),
                "/providers/down" => Answer::status(502),
                "/providers/html" => Answer::status(200).header("Content-Type", "text/html"),
                "/providers/slow" => Answer::json(200, "{}").after(Duration::from_secs(5)),
                "/providers/busy" => {
                    if tries.fetch_add(1, Ordering::SeqCst) % 2 == 0 {
                        Answer::json(429, r#"{"error":"too many calls"}"#).header("Retry-After", "1")
                    } else {
                        Answer::json(200, r#"{"provider":"Busy","apis":[]}"#)
                    }
                }
                "/providers/full" => Answer::json(429, r#"{"error":"60 calls a minute at most"}"#).header("Retry-After", "1"),
                path if path.starts_with("/apis/") => Answer::json(404, r#"{"error":"no API has the slug nope"}"#),
                _ => Answer::json(404, r#"{"error":"no provider has the slug nope"}"#),
            }
        }
    })
    .await
}

fn datacircle(base: &str) -> Datacircle {
    Datacircle::builder()
        .base_url(base)
        .timeout(Duration::from_secs(2))
        .build()
}

fn context() -> Arc<dyn ToolContext> {
    Arc::new(SimpleToolContext::new("tests"))
}

/// A tool's run by its name, as an `LlmAgent` runs it: found in the toolset, its `execute` with the model's arguments.
async fn run(datacircle: &Datacircle, name: &str, arguments: Value) -> std::result::Result<Value, AdkError> {
    let readonly: Arc<dyn ReadonlyContext> = Arc::new(SimpleToolContext::new("tests"));
    let tools = datacircle.toolset().tools(readonly).await.expect("the four");
    let tool = tools.iter().find(|tool| tool.name() == name).expect("one of the four");
    tool.execute(context(), arguments).await
}

async fn call(datacircle: &Datacircle, name: &str, arguments: Value) -> Value {
    match run(datacircle, name, arguments).await {
        Ok(answer) => answer,
        Err(error) => panic!("{name}: {error}"),
    }
}

/// The words of a call that gave no data, as the model reads them in an `LlmAgent`'s `{"error": "tool.<category>:
/// <words>"}`, its category checked against them.
async fn failure(datacircle: &Datacircle, name: &str, arguments: Value) -> String {
    match run(datacircle, name, arguments).await {
        Ok(answer) => panic!("{name}: a failure, not {answer}"),
        Err(error) => {
            assert_eq!(error.component, ErrorComponent::Tool);
            assert_eq!(error.to_string(), format!("tool.{}: {}", error.category, error.message));
            error.message
        }
    }
}

#[tokio::test]
async fn declarations() {
    let datacircle = Datacircle::new();
    let tools = datacircle.tools();
    assert_eq!(tools.len(), 4);
    for (tool, name) in tools.iter().zip(NAMES) {
        assert_eq!(tool.name(), name);
        assert!(tool.description().contains("https://datacircle.dev"), "{name}");
        assert!(
            tool.is_read_only() && tool.is_concurrency_safe(),
            "{name}: run at once by Auto"
        );
        assert!(!tool.is_long_running() && !tool.is_builtin());
        let schema = tool.parameters_schema().expect("a schema");
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"].is_object());
        // As ADK-Rust hands it to a model's adapter.
        let declaration = tool.declaration();
        assert_eq!(declaration["name"], name);
        assert_eq!(declaration["parameters"], schema);
        assert!(declaration.get("response").is_none());
    }
    let required = |i: usize| tools[i].parameters_schema().unwrap().get("required").cloned();
    assert_eq!(required(0), None);
    assert_eq!(required(1), Some(json!(["slug"])));
    assert_eq!(required(2), None);
    assert_eq!(required(3), Some(json!(["slug"])));
    assert!(datacircle.tool("get_weather").is_none());

    // The toolset an LlmAgent resolves on each turn: the same four, and as ADK-Rust's own toolsets filter it.
    let toolset = datacircle.toolset();
    assert_eq!(toolset.name(), "datacircle");
    let readonly: Arc<dyn ReadonlyContext> = Arc::new(SimpleToolContext::new("tests"));
    let resolved = toolset.tools(Arc::clone(&readonly)).await.unwrap();
    assert_eq!(resolved.iter().map(|tool| tool.name()).collect::<Vec<_>>(), NAMES);
    let filtered = FilteredToolset::new(
        Arc::new(toolset),
        Box::new(|tool: &dyn Tool| tool.name() != "datacircle_provider"),
    );
    assert_eq!(filtered.tools(readonly).await.unwrap().len(), 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn calls() {
    let paths = Arc::new(Mutex::new(Vec::new()));
    let base = stub(Arc::clone(&paths)).await;
    let datacircle = datacircle(&base);

    let apis = call(&datacircle, "datacircle_list_apis", json!({"query": "email"})).await;
    assert_eq!(apis["total"], 1);
    assert_eq!(apis["apis"][0]["slug"], "email-finder");
    let all = call(&datacircle, "datacircle_list_apis", json!({})).await;
    assert_eq!(all["total"], 2);
    assert!(all["apis"][0].get("best").is_none(), "a best of null left out");
    assert_eq!(
        call(&datacircle, "datacircle_list_apis", Value::Null).await,
        all,
        "null, as some models send"
    );
    let none = call(&datacircle, "datacircle_list_apis", json!({"query": "Bright Data"})).await;
    assert!(none["note"].as_str().unwrap().contains("datacircle_search_plans"));

    let best = call(
        &datacircle,
        "datacircle_best_plans",
        json!({"slug": "Email Finder", "limit": "2"}),
    )
    .await;
    assert_eq!(best["plans"][0]["provider"], "A");
    assert!(
        best["plans"][0].get("terms").is_none(),
        "only the keys that choose a plan"
    );
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/apis/email-finder/best?limit=2")
    );

    let named = call(&datacircle, "datacircle_search_plans", json!({"api": "Bright Data"})).await;
    assert!(named["note"].as_str().unwrap().contains("No API is named"));
    // An API's name in another case, sent as it is: the API takes it.
    let cased = call(
        &datacircle,
        "datacircle_search_plans",
        json!({"api": "Email-finder", "sort": "price"}),
    )
    .await;
    assert_eq!(cased["total"], 1);
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/plans?api=Email-finder&sort=price")
    );
    let slug = call(
        &datacircle,
        "datacircle_search_plans",
        json!({"query": "bright-data", "limit": null}),
    )
    .await;
    assert_eq!(slug["plans"][0]["provider"], "Bright Data");
    assert!(
        slug["note"]
            .as_str()
            .unwrap()
            .contains(r#"whose name holds "bright data""#)
    );
    assert_eq!(
        failure(
            &datacircle,
            "datacircle_search_plans",
            json!({"api": "Bright Data", "query": "growth"})
        )
        .await,
        r#"No API is named "Bright Data". datacircle_list_apis gives every API's name and slug."#
    );

    let provider = call(&datacircle, "datacircle_provider", json!({"slug": "Bright Data"})).await;
    assert_eq!(provider["apis"][0]["api"], "Employee email", "its best rank first");
    assert_eq!(provider["apis"][0]["best"]["plan"], "A");
    assert_eq!(provider["apis"][0]["plans"], 2, "its count from planCount");
    assert_eq!(provider["ranked"], 1);
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/providers/bright-data?plans=best"),
        "its best plans alone"
    );
    let bare = call(&datacircle, "datacircle_provider", json!({"slug": "bare"})).await;
    assert_eq!(bare["apis"][0]["plans"], 5);
    assert!(bare["apis"][0].get("best").is_none(), "no plans key, no best");
    assert!(
        provider["about"]
            .as_str()
            .unwrap()
            .starts_with("Bright Data has plans on 2 APIs")
    );

    // Text for arguments, as small models send them: a JSON object in text, else the tool's main argument.
    assert_eq!(
        call(&datacircle, "datacircle_best_plans", json!("email-finder")).await["plans"][0]["provider"],
        "A"
    );
    assert_eq!(
        call(
            &datacircle,
            "datacircle_best_plans",
            json!(r#"{"slug": "Email Finder"}"#)
        )
        .await["slug"],
        "email-finder"
    );
    assert_eq!(
        call(&datacircle, "datacircle_provider", json!("Bright Data")).await,
        provider
    );
    assert_eq!(
        call(&datacircle, "datacircle_list_apis", json!("email")).await["apis"][0]["slug"],
        "email-finder"
    );
    let words = call(&datacircle, "datacircle_search_plans", json!("'bright data'")).await;
    assert_eq!(words["plans"][0]["provider"], "Bright Data");
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/plans?query=bright+data")
    );

    // By name, typed, and each of tools(): the same.
    assert_eq!(
        datacircle
            .call("datacircle_provider", json!({"slug": "Bright Data"}))
            .await
            .unwrap(),
        provider
    );
    let typed = datacircle
        .provider(ProviderArgs {
            slug: Some("bright-data".into()),
            limit: None,
        })
        .await
        .unwrap();
    assert_eq!(typed, provider);
    assert_eq!(
        datacircle.tools()[3]
            .execute(context(), json!({"slug": "bright-data"}))
            .await
            .unwrap(),
        provider
    );

    // Failures, as the model reads them, each of its category.
    let error = run(&datacircle, "datacircle_provider", json!({"slug": "nope"}))
        .await
        .unwrap_err();
    assert_eq!(error.category, ErrorCategory::NotFound);
    assert_eq!(error.code, "datacircle.not_found");
    assert_eq!(error.details.upstream_status_code, Some(404));
    assert!(!error.is_retryable());
    assert!(
        error
            .to_string()
            .starts_with("tool.not_found: no provider has the slug nope."),
        "{error}"
    );
    let unknown = failure(&datacircle, "datacircle_best_plans", json!({"slug": "nope"})).await;
    assert!(
        unknown.starts_with("no API has the slug nope. datacircle_list_apis gives every API's slug."),
        "{unknown}"
    );
    paths.lock().unwrap().clear();
    assert_eq!(
        failure(&datacircle, "datacircle_best_plans", json!({"slug": "Bright Data"})).await,
        "Bright Data is a provider, not an API: datacircle_provider with slug bright-data gives its rank and best plan \
         on each API. datacircle_list_apis gives every API's slug."
    );
    assert_eq!(
        *paths.lock().unwrap(),
        ["/apis/bright-data/best", "/providers/bright-data?plans=none"],
        "the provider asked for no plans"
    );
    let empty = run(&datacircle, "datacircle_best_plans", json!({})).await.unwrap_err();
    assert_eq!(empty.category, ErrorCategory::InvalidInput);
    assert!(empty.message.starts_with("Give an API's slug"));
    assert!(
        failure(&datacircle, "datacircle_provider", json!({"slug": "  "}))
            .await
            .starts_with("Give a provider's slug")
    );
    let unknown = failure(&datacircle, "datacircle_provider", json!({"slug": "nope"})).await;
    assert!(unknown.ends_with("datacircle_search_plans with words of its name as query gives each plan's provider."));
    assert_eq!(
        failure(&datacircle, "datacircle_search_plans", json!({"limit": [1]})).await,
        "datacircle_search_plans: a whole number"
    );
    for bad in [json!([1]), json!(true), json!(r#"{"query": "email""#)] {
        assert_eq!(
            failure(&datacircle, "datacircle_list_apis", bad.clone()).await,
            r#"datacircle_list_apis takes its arguments as a JSON object, like {"limit": 3}"#,
            "{bad}"
        );
    }
    assert!(
        datacircle
            .call("get_weather", json!({}))
            .await
            .unwrap_err()
            .to_string()
            .starts_with(r#"No Datacircle tool is named "get_weather""#)
    );
    let down = run(&datacircle, "datacircle_provider", json!({"slug": "down"}))
        .await
        .unwrap_err();
    assert_eq!(down.message, "Datacircle's API answered 502: try again later");
    assert_eq!(down.category, ErrorCategory::Unavailable);
    assert_eq!(down.details.upstream_status_code, Some(502));
    assert!(down.is_retryable());
    let html = run(&datacircle, "datacircle_provider", json!({"slug": "html"}))
        .await
        .unwrap_err();
    assert!(html.message.starts_with("Datacircle's API answered no JSON"));
    assert_eq!(html.category, ErrorCategory::Internal);
    let started = Instant::now();
    let slow = run(&datacircle, "datacircle_provider", json!({"slug": "slow"}))
        .await
        .unwrap_err();
    assert_eq!(slow.message, "Datacircle's API did not answer in time: try again later");
    assert_eq!(slow.category, ErrorCategory::Timeout);
    assert!(started.elapsed() < Duration::from_secs(4));
    // One 429 waited for, as its Retry-After says; a second one given to the model, marked retryable.
    let started = Instant::now();
    assert_eq!(
        call(&datacircle, "datacircle_provider", json!({"slug": "busy"})).await["provider"],
        "Busy"
    );
    assert!(started.elapsed() >= Duration::from_secs(1));
    let full = run(&datacircle, "datacircle_provider", json!({"slug": "full"}))
        .await
        .unwrap_err();
    assert_eq!(full.message, "60 calls a minute at most");
    assert_eq!(full.category, ErrorCategory::RateLimited);
    assert_eq!(full.details.upstream_status_code, Some(429));
    assert!(full.is_retryable());
    let error = datacircle
        .provider(ProviderArgs {
            slug: Some("full".into()),
            limit: None,
        })
        .await
        .unwrap_err();
    assert_eq!(error.status(), Some(429));
    assert!(error.is_retryable());

    let down = Datacircle::builder().base_url(closed_address().await).build();
    let error = run(&down, "datacircle_list_apis", json!({})).await.unwrap_err();
    assert!(error.message.starts_with("Datacircle's API could not be reached"));
    assert_eq!(error.category, ErrorCategory::Unavailable);
}

/// Every call asks for a packed answer and reads it unpacked, by each way a tool runs: some of the API's answers pass
/// 10 MB whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gzip() {
    let asked = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&asked);
    let base = serve(move |request: Request| {
        let seen = Arc::clone(&seen);
        async move {
            seen.lock().unwrap().push((request.target.clone(), request.gzip()));
            // 2,000 APIs: about 200 kB whole, a few kB packed.
            let many: Vec<String> = (0..2000)
                .map(|n| format!(r#"{{"api":"API {n}","slug":"api-{n}","plans":3,"sheetPage":"https://datacircle.dev/{n}"}}"#))
                .collect();
            match request.path() {
                "/apis" => Answer::json(200, format!("[{}]", many.join(","))),
                "/apis/email-finder/best" => {
                    Answer::json(200, r#"{"api":"Employee email","plans":[{"provider":"A","rank":1}]}"#)
                }
                "/plans" => Answer::json(200, r#"{"total":1,"plans":[{"provider":"Bright Data","rank":2}]}"#),
                _ => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","apis":[{"api":"Employee email","rank":4,"planCount":2,"plans":[{"plan":"A","rank":4}]}]}"#,
                ),
            }
        }
    })
    .await;
    let datacircle = datacircle(&base);
    let tool = datacircle.tool("datacircle_list_apis").expect("a tool");
    for way in ["toolset", "tools", "call"] {
        asked.lock().unwrap().clear();
        let run = |name: &'static str, arguments: Value| {
            let datacircle = datacircle.clone();
            async move {
                match way {
                    "toolset" => call(&datacircle, name, arguments).await,
                    "tools" => datacircle
                        .tools()
                        .into_iter()
                        .find(|tool| tool.name() == name)
                        .expect("one of the four")
                        .execute(context(), arguments)
                        .await
                        .expect("its answer"),
                    _ => datacircle.call(name, arguments).await.expect("its answer"),
                }
            }
        };
        assert_eq!(run("datacircle_list_apis", json!({})).await["total"], 2000, "{way}");
        assert_eq!(
            run("datacircle_best_plans", json!({"slug": "email-finder"})).await["plans"][0]["provider"],
            "A",
            "{way}"
        );
        assert_eq!(
            run("datacircle_search_plans", json!({"query": "bright"})).await["plans"][0]["provider"],
            "Bright Data",
            "{way}"
        );
        assert_eq!(
            run("datacircle_provider", json!({"slug": "bright-data"})).await["apis"][0]["plans"],
            2,
            "{way}"
        );
        let asked = asked.lock().unwrap().clone();
        assert_eq!(asked.len(), 4, "{way}: {asked:?}");
        assert!(
            asked.iter().all(|(_, gzip)| *gzip),
            "{way}: a call asked no gzip: {asked:?}"
        );
    }
    assert_eq!(
        tool.execute(context(), json!({"limit": 1})).await.expect("its answer")["total"],
        2000
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live() {
    if std::env::var("DATACIRCLE_LIVE").as_deref() != Ok("1") {
        return;
    }
    let datacircle = Datacircle::new();
    let apis = call(
        &datacircle,
        "datacircle_list_apis",
        json!({"query": "email finder", "limit": 3}),
    )
    .await;
    assert!(apis["total"].as_u64().unwrap() >= 1, "{apis}");
    let slug = apis["apis"][0]["slug"].as_str().unwrap().to_owned();
    let best = datacircle
        .best_plans(BestPlansArgs {
            slug: Some(slug.clone()),
            limit: Some(3),
        })
        .await
        .unwrap();
    assert_eq!(best["slug"], slug.as_str());
    assert!(best["plans"][0]["perThousand"].is_number(), "{best}");
    let plans = call(
        &datacircle,
        "datacircle_search_plans",
        json!({"query": "bright data", "sort": "price", "limit": 3}),
    )
    .await;
    assert!(
        plans["plans"]
            .as_array()
            .unwrap()
            .iter()
            .all(|plan| plan["provider"] == "Bright Data"),
        "{plans}"
    );
    let cased = call(
        &datacircle,
        "datacircle_search_plans",
        json!({"api": "Email-Finder", "sort": "price", "limit": 2}),
    )
    .await;
    assert!(cased["total"].as_u64().unwrap() >= 1, "{cased}");
    let provider = call(
        &datacircle,
        "datacircle_provider",
        json!({"slug": "Bright Data", "limit": 3}),
    )
    .await;
    assert!(
        provider["about"]
            .as_str()
            .unwrap()
            .starts_with("Bright Data has plans on"),
        "{provider}"
    );
    // Its best plan alone on each API, and how many it has there.
    let bright = call(
        &datacircle,
        "datacircle_provider",
        json!({"slug": "Bright Data", "limit": 2}),
    )
    .await;
    assert!(bright["total"].as_u64().unwrap_or(0) > 2, "{bright}");
    assert!(bright["apis"][0]["plans"].as_u64().unwrap_or(0) >= 1, "{bright}");
    assert!(bright["apis"][0]["best"]["plan"].is_string(), "{bright}");
    let wrong = failure(&datacircle, "datacircle_best_plans", json!({"slug": "bright data"})).await;
    assert!(wrong.starts_with("Bright Data is a provider, not an API"), "{wrong}");
    let unknown = failure(&datacircle, "datacircle_best_plans", json!({"slug": "no-such-api"})).await;
    assert!(unknown.starts_with("no API has the slug no-such-api"), "{unknown}");
    println!(
        "live: {slug} best {} at ${}",
        best["plans"][0]["provider"], best["plans"][0]["perThousand"]
    );
}
